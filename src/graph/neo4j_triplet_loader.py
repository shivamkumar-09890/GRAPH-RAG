"""Load locally extracted SPO triplets into Neo4j.
file:///home/shivamkumar/Projects/Graph%20RAG/output/graph_visualization.html
Expected input: data/cleaned_triplets/*.json. Each JSON file may contain one
triplet, a list of triplets, or an object with a ``triplets`` list.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from neo4j import GraphDatabase


LOGGER = logging.getLogger("neo4j_triplet_loader")
TOKEN_RE = re.compile(r"[^A-Z0-9_]+")


def normalized_name(value: str) -> str:
    value = unicodedata.normalize("NFKC", value or "")
    return " ".join(value.casefold().split())


def cypher_token(value: str, fallback: str) -> str:
    """Return a strictly allow-listed Cypher label/relationship token."""
    token = TOKEN_RE.sub("_", (value or "").strip().upper()).strip("_")
    if not token:
        token = fallback
    if token[0].isdigit():
        token = f"_{token}"
    return token[:100]


def entity_id(entity: dict[str, Any]) -> str:
    """Choose the strongest identifier available, otherwise hash name + type."""
    kb_id = str(entity.get("kb_id") or "").strip()
    wiki_url = str(entity.get("wiki_url") or "").strip()
    canonical = str(entity.get("canonical_name") or entity.get("text") or "").strip()
    entity_type = str(
        entity.get("entity_type")
        or entity.get("fine_type")
        or entity.get("ner_type")
        or "ENTITY"
    ).strip()

    if kb_id:
        raw = f"kb:{kb_id}"
    elif wiki_url:
        raw = f"wiki:{wiki_url.rstrip('/').casefold()}"
    else:
        raw = f"name:{normalized_name(canonical)}|type:{entity_type.casefold()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def node_record(entity: dict[str, Any]) -> dict[str, Any]:
    name = str(entity.get("canonical_name") or entity.get("text") or "").strip()
    if not name:
        raise ValueError("Entity has no text or canonical_name")

    entity_type = str(
        entity.get("entity_type")
        or entity.get("fine_type")
        or entity.get("ner_type")
        or "ENTITY"
    ).strip()
    return {
        "id": entity_id(entity),
        "name": name,
        "normalized_name": normalized_name(name),
        "entity_type": entity_type,
        "ner_type": entity.get("ner_type"),
        "fine_type": entity.get("fine_type"),
        "canonical_name": entity.get("canonical_name"),
        "kb_id": entity.get("kb_id"),
        "wiki_url": entity.get("wiki_url"),
        "confidence": float(entity.get("confidence", 1.0)),
        "linking_score": float(entity.get("linking_score", 0.0)),
        "label": cypher_token(entity_type, "ENTITY"),
    }


def load_json_triplets(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("triplets"), list):
        return payload["triplets"]
    if isinstance(payload, dict) and {"subject", "predicate", "object"} <= payload.keys():
        return [payload]
    raise ValueError("Expected a triplet, a triplet list, or {'triplets': [...]}")


def iter_records(input_dir: Path, evidence_limit: int) -> Iterable[dict[str, Any]]:
    for path in sorted(input_dir.glob("*.json")):
        try:
            triplets = load_json_triplets(path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            LOGGER.error("Skipping %s: %s", path, exc)
            continue

        for index, triplet in enumerate(triplets):
            try:
                subject = node_record(triplet["subject"])
                object_ = node_record(triplet["object"])
                predicate = cypher_token(str(triplet["predicate"]), "RELATED_TO")
                document_id = str(triplet.get("document_id") or path.stem)
                sentence = str(triplet.get("sentence") or "")
                occurrence = json.dumps(
                    [subject["id"], predicate, object_["id"], document_id, sentence],
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                yield {
                    "subject": subject,
                    "object": object_,
                    "predicate": predicate,
                    "assertion_id": hashlib.sha256(occurrence.encode("utf-8")).hexdigest(),
                    "document_id": document_id,
                    "evidence": sentence[:evidence_limit],
                    "confidence": float(triplet.get("confidence", 1.0)),
                    "extractor": triplet.get("extractor"),
                    "validated": bool(triplet.get("validated", False)),
                    "source_file": path.name,
                    "source_index": index,
                }
            except (KeyError, TypeError, ValueError) as exc:
                LOGGER.error("Skipping %s triplet %d: %s", path.name, index, exc)


class Neo4jTripletLoader:
    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j"):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database = database

    def close(self) -> None:
        self.driver.close()

    def verify(self) -> None:
        self.driver.verify_connectivity()

    def create_schema(self) -> None:
        queries = (
            "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE e.id IS UNIQUE",
            "CREATE INDEX entity_name IF NOT EXISTS "
            "FOR (e:Entity) ON (e.normalized_name)",
        )
        with self.driver.session(database=self.database) as session:
            for query in queries:
                session.run(query).consume()

    @staticmethod
    def _write_batch(tx: Any, rows: list[dict[str, Any]], s_label: str,
                     predicate: str, o_label: str) -> None:
        # Tokens are safe because cypher_token() only permits [A-Z0-9_].
        query = f"""
        UNWIND $rows AS row
        MERGE (s:Entity {{id: row.subject.id}})
        SET s:`{s_label}`,
            s.name = row.subject.name,
            s.normalized_name = row.subject.normalized_name,
            s.entity_type = row.subject.entity_type,
            s.ner_type = row.subject.ner_type,
            s.fine_type = row.subject.fine_type,
            s.canonical_name = row.subject.canonical_name,
            s.kb_id = row.subject.kb_id,
            s.wiki_url = row.subject.wiki_url,
            s.confidence = row.subject.confidence,
            s.linking_score = row.subject.linking_score
        MERGE (o:Entity {{id: row.object.id}})
        SET o:`{o_label}`,
            o.name = row.object.name,
            o.normalized_name = row.object.normalized_name,
            o.entity_type = row.object.entity_type,
            o.ner_type = row.object.ner_type,
            o.fine_type = row.object.fine_type,
            o.canonical_name = row.object.canonical_name,
            o.kb_id = row.object.kb_id,
            o.wiki_url = row.object.wiki_url,
            o.confidence = row.object.confidence,
            o.linking_score = row.object.linking_score
        MERGE (s)-[r:`{predicate}` {{assertion_id: row.assertion_id}}]->(o)
        ON CREATE SET r.created_at = datetime()
        SET r.document_id = row.document_id,
            r.evidence = row.evidence,
            r.confidence = row.confidence,
            r.extractor = row.extractor,
            r.validated = row.validated,
            r.source_file = row.source_file,
            r.source_index = row.source_index,
            r.updated_at = datetime()
        """
        tx.run(query, rows=rows).consume()

    def ingest(self, records: Iterable[dict[str, Any]], batch_size: int = 500) -> int:
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        count = 0
        with self.driver.session(database=self.database) as session:
            for record in records:
                key = (
                    record["subject"].pop("label"),
                    record["predicate"],
                    record["object"].pop("label"),
                )
                groups[key].append(record)
                count += 1
                if len(groups[key]) >= batch_size:
                    session.execute_write(self._write_batch, groups[key], *key)
                    groups[key] = []

            for key, rows in groups.items():
                if rows:
                    session.execute_write(self._write_batch, rows, *key)
        return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("output/cleaned_triplets"))
    parser.add_argument("--uri", default=os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    parser.add_argument("--user", default=os.getenv("NEO4J_USER", "neo4j"))
    parser.add_argument("--password", default=os.getenv("NEO4J_PASSWORD"))
    parser.add_argument("--database", default=os.getenv("NEO4J_DATABASE", "neo4j"))
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--evidence-limit", type=int, default=2000)
    return parser.parse_args()


def run_neo4j_triplet_pipeline() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not args.password:
        raise SystemExit("Set NEO4J_PASSWORD or pass --password")
    if not args.input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {args.input_dir}")

    loader = Neo4jTripletLoader(args.uri, args.user, args.password, args.database)
    try:
        loader.verify()
        loader.create_schema()
        count = loader.ingest(
            iter_records(args.input_dir, args.evidence_limit),
            batch_size=args.batch_size,
        )
        LOGGER.info("Ingested %d valid triplet occurrences", count)
    finally:
        loader.close()


# if __name__ == "__main__":
#     main()

# src.graph.neo4j_triplet_loader