"""Semantic schema alignment and dataset projection for a Neo4j knowledge graph.

Pipeline:
1. Profile relationship types and example triples from Neo4j.
2. Apply subject/object type and direction constraints.
3. Rank compatible relationship profiles using Sentence Transformers.
4. Validate shortlisted mappings through Ollama in batches.
5. Save an auditable mapping manifest.
6. Export a schema-aligned CSV/JSON dataset and optionally materialize the
   canonical relationship in Neo4j.

The built-in schema is:
    {person_name, company_they_are_associated_with}
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer


# LOGGER = logging.getLogger("semantic_schema_projector")
logger = logging.getLogger(__name__)
TOKEN_RE = re.compile(r"[^A-Z0-9_]+")
WORD_RE = re.compile(r"[a-z0-9]+")


DEFAULT_SCHEMA = {
    "name": "person_company_associations",
    "subject_field": "person_name",
    "subject_types": ["PERSON"],
    "object_field": "company_they_are_associated_with",
    "object_types": ["ORG", "ORGANIZATION", "COMPANY", "CORPORATION", "BUSINESS"],
    "relationship_description": (
        "A company connected to a person through employment, executive or "
        "leadership responsibility, founding, ownership, board membership, "
        "management, or another substantial professional role. Exclude weak "
        "connections such as merely receiving an award from a company, being "
        "mentioned by it, or attending an educational institution."
    ),
    "canonical_relationship": "ASSOCIATED_WITH",
}


@dataclass(frozen=True)
class TargetSchema:
    name: str
    subject_field: str
    subject_types: tuple[str, ...]
    object_field: str
    object_types: tuple[str, ...]
    relationship_description: str
    canonical_relationship: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TargetSchema":
        required = {
            "name",
            "subject_field",
            "subject_types",
            "object_field",
            "object_types",
            "relationship_description",
            "canonical_relationship",
        }
        missing = required - value.keys()
        if missing:
            raise ValueError(f"Schema is missing fields: {sorted(missing)}")
        return cls(
            name=str(value["name"]),
            subject_field=str(value["subject_field"]),
            subject_types=tuple(normalize_type(v) for v in value["subject_types"]),
            object_field=str(value["object_field"]),
            object_types=tuple(normalize_type(v) for v in value["object_types"]),
            relationship_description=str(value["relationship_description"]),
            canonical_relationship=cypher_token(str(value["canonical_relationship"])),
        )


@dataclass
class RelationProfile:
    candidate_id: str
    predicate: str
    source_type: str
    target_type: str
    direction: str
    examples: list[str] = field(default_factory=list)
    occurrence_count: int = 0
    semantic_score: float = 0.0
    lexical_score: float = 0.0
    combined_score: float = 0.0

    def semantic_text(self) -> str:
        predicate_words = self.predicate.replace("_", " ").lower()
        examples = "; ".join(self.examples)
        return (
            f"Relationship: {predicate_words}. Predicate: {self.predicate}. "
            f"Graph direction: {self.source_type} to {self.target_type}. "
            f"Normalized target direction: {self.direction}. "
            f"Observed examples: {examples}"
        )


@dataclass
class MappingDecision:
    candidate_id: str
    predicate: str
    direction: str
    source_type: str
    target_type: str
    role: str
    compatible: bool
    llm_confidence: float
    reason: str
    semantic_score: float
    lexical_score: float
    combined_score: float
    examples: list[str]


def normalize_type(value: Any) -> str:
    return cypher_token(str(value or "ENTITY"))


def cypher_token(value: str) -> str:
    token = TOKEN_RE.sub("_", value.strip().upper()).strip("_") or "RELATED_TO"
    if token[0].isdigit():
        token = "_" + token
    return token[:100]


def normalized_words(value: str) -> set[str]:
    return set(WORD_RE.findall(value.replace("_", " ").casefold()))


def lexical_similarity(left: str, right: str) -> float:
    a, b = normalized_words(left), normalized_words(right)
    return len(a & b) / len(a | b) if a and b else 0.0


def chunks(values: list[Any], size: int) -> Iterator[list[Any]]:
    for start in range(0, len(values), size):
        yield values[start:start + size]


def infer_entity_type(properties: dict[str, Any], labels: list[str]) -> str:
    explicit = properties.get("entity_type") or properties.get("fine_type")
    explicit = explicit or properties.get("ner_type")
    if explicit:
        return normalize_type(explicit)
    usable_labels = [normalize_type(label) for label in labels if label.upper() != "ENTITY"]
    return usable_labels[0] if usable_labels else "ENTITY"


def type_matches(actual: str, expected: tuple[str, ...]) -> bool:
    return normalize_type(actual) in expected


def load_schema(path: Path | None) -> TargetSchema:
    if path is None:
        return TargetSchema.from_dict(DEFAULT_SCHEMA)
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError("Schema file must contain one JSON object")
    return TargetSchema.from_dict(payload)


def target_semantic_text(schema: TargetSchema) -> str:
    return (
        f"Dataset field: {schema.object_field}. "
        f"Subject field: {schema.subject_field}. "
        f"Required direction: {', '.join(schema.subject_types)} to "
        f"{', '.join(schema.object_types)}. "
        f"Meaning: {schema.relationship_description}"
    )


PROFILE_QUERY = """
MATCH (source:Entity)-[relationship]->(target:Entity)
WHERE type(relationship) <> $canonical_relationship
RETURN type(relationship) AS predicate,
       labels(source) AS source_labels,
       properties(source) AS source_properties,
       labels(target) AS target_labels,
       properties(target) AS target_properties
LIMIT $fact_limit
"""


FACT_QUERY = """
MATCH (source:Entity)-[relationship]->(target:Entity)
WHERE type(relationship) IN $predicates
RETURN source.id AS source_id,
       source.name AS source_name,
       labels(source) AS source_labels,
       properties(source) AS source_properties,
       target.id AS target_id,
       target.name AS target_name,
       labels(target) AS target_labels,
       properties(target) AS target_properties,
       type(relationship) AS predicate,
       coalesce(relationship.assertion_id, elementId(relationship)) AS assertion_id,
       elementId(relationship) AS relationship_id,
       relationship.document_id AS document_id,
       relationship.evidence AS evidence,
       coalesce(relationship.confidence, 1.0) AS confidence,
       coalesce(relationship.validated, false) AS validated
"""


def profile_relationships(
    driver: Any,
    database: str,
    schema: TargetSchema,
    fact_limit: int,
    examples_per_profile: int,
) -> list[RelationProfile]:
    grouped: dict[tuple[str, str, str, str], RelationProfile] = {}
    with driver.session(database=database) as session:
        records = session.run(
            PROFILE_QUERY,
            canonical_relationship=schema.canonical_relationship,
            fact_limit=fact_limit,
        )
        for record in records:
            source_properties = dict(record["source_properties"])
            target_properties = dict(record["target_properties"])
            source_type = infer_entity_type(source_properties, list(record["source_labels"]))
            target_type = infer_entity_type(target_properties, list(record["target_labels"]))

            if type_matches(source_type, schema.subject_types) and type_matches(
                target_type, schema.object_types
            ):
                direction = "forward"
            elif type_matches(source_type, schema.object_types) and type_matches(
                target_type, schema.subject_types
            ):
                direction = "reverse"
            else:
                continue

            predicate = cypher_token(record["predicate"])
            key = (predicate, source_type, target_type, direction)
            if key not in grouped:
                candidate_id = "|".join(key)
                grouped[key] = RelationProfile(
                    candidate_id=candidate_id,
                    predicate=predicate,
                    source_type=source_type,
                    target_type=target_type,
                    direction=direction,
                )
            profile = grouped[key]
            profile.occurrence_count += 1
            if len(profile.examples) < examples_per_profile:
                source_name = source_properties.get("name") or "unknown source"
                target_name = target_properties.get("name") or "unknown target"
                profile.examples.append(f"{source_name} --{predicate}--> {target_name}")
    return list(grouped.values())


def rank_profiles(
    profiles: list[RelationProfile],
    schema: TargetSchema,
    embedding_model: str,
    embedding_batch_size: int,
    top_k: int,
    minimum_similarity: float,
) -> list[RelationProfile]:
    if not profiles:
        return []
    model = SentenceTransformer(embedding_model)
    target_text = target_semantic_text(schema)
    texts = [target_text] + [profile.semantic_text() for profile in profiles]
    vectors = model.encode(
        texts,
        batch_size=embedding_batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    target_vector = vectors[0]
    for profile, vector in zip(profiles, vectors[1:]):
        profile.semantic_score = float(target_vector @ vector)
        profile.lexical_score = lexical_similarity(
            schema.object_field + " " + schema.relationship_description,
            profile.predicate.replace("_", " "),
        )
        profile.combined_score = 0.85 * profile.semantic_score + 0.15 * profile.lexical_score

    eligible = [p for p in profiles if p.combined_score >= minimum_similarity]
    return sorted(eligible, key=lambda p: p.combined_score, reverse=True)[:top_k]


def extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("LLM response did not contain a JSON object")
        value = json.loads(text[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("LLM response root must be a JSON object")
    return value


class OllamaBatchValidator:
    def __init__(
        self,
        base_url: str,
        model: str,
        batch_size: int,
        timeout: int,
        retries: int,
    ) -> None:
        self.url = base_url.rstrip("/") + "/api/chat"
        self.model = model
        self.batch_size = batch_size
        self.timeout = timeout
        self.retries = retries

    def _prompt(self, schema: TargetSchema, profiles: list[RelationProfile]) -> str:
        candidates = [
            {
                "candidate_id": p.candidate_id,
                "predicate": p.predicate,
                "observed_direction": f"{p.source_type} -> {p.target_type}",
                "proposed_normalization_direction": p.direction,
                "embedding_score": round(p.combined_score, 4),
                "examples": p.examples,
            }
            for p in profiles
        ]
        return f"""
You are validating relationship mappings from a source knowledge graph to a
target dataset schema. Validate EVERY candidate in the input array together.

Target schema:
{json.dumps(asdict(schema), ensure_ascii=False, indent=2)}

Rules:
1. compatible=true only when the relationship actually provides the requested
   subject-object association, not merely because both endpoint types match.
2. Respect meaning and direction. "forward" means schema subject -> object;
   "reverse" means the observed source edge must be reversed.
3. role must be a short normalized description such as CEO, founder, employee,
   chair, director, owner, or manager. Do not copy an irrelevant predicate.
4. Reject weak/incidental relations and uncertain mappings.
5. Return exactly one decision for every candidate_id. Do not omit candidates.

Candidates:
{json.dumps(candidates, ensure_ascii=False, indent=2)}

Return only this JSON structure:
{{
  "decisions": [
    {{
      "candidate_id": "exact input id",
      "compatible": true,
      "direction": "forward or reverse",
      "role": "short role",
      "confidence": 0.0,
      "reason": "brief reason"
    }}
  ]
}}
""".strip()

    def _call(self, prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a precise knowledge-graph schema alignment "
                        "validator. Respond with valid JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "options": {"temperature": 0},
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    envelope = json.loads(response.read().decode("utf-8"))
                return extract_json_object(envelope["message"]["content"])
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError,
                    json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < self.retries:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"Ollama batch validation failed: {last_error}")

    def validate(
        self, schema: TargetSchema, profiles: list[RelationProfile]
    ) -> list[MappingDecision]:
        decisions: list[MappingDecision] = []
        for batch_number, batch in enumerate(chunks(profiles, self.batch_size), start=1):
            logger.info(
                "Validating mapping batch %d containing %d candidates",
                batch_number,
                len(batch),
            )
            response = self._call(self._prompt(schema, batch))
            raw_decisions = response.get("decisions")
            if not isinstance(raw_decisions, list):
                raise ValueError("Ollama response has no decisions array")
            by_id = {
                item.get("candidate_id"): item
                for item in raw_decisions
                if isinstance(item, dict) and item.get("candidate_id")
            }
            for profile in batch:
                item = by_id.get(profile.candidate_id)
                if item is None:
                    decisions.append(decision_from_profile(
                        profile, False, "", 0.0, "LLM omitted this candidate"
                    ))
                    continue
                direction = str(item.get("direction") or profile.direction).lower()
                direction_valid = direction == profile.direction
                compatible = bool(item.get("compatible", False)) and direction_valid
                decisions.append(decision_from_profile(
                    profile=profile,
                    compatible=compatible,
                    role=str(item.get("role") or "").strip(),
                    confidence=float(item.get("confidence") or 0.0),
                    reason=str(item.get("reason") or ""),
                ))
        return decisions


def decision_from_profile(
    profile: RelationProfile,
    compatible: bool,
    role: str,
    confidence: float,
    reason: str,
) -> MappingDecision:
    return MappingDecision(
        candidate_id=profile.candidate_id,
        predicate=profile.predicate,
        direction=profile.direction,
        source_type=profile.source_type,
        target_type=profile.target_type,
        role=role or profile.predicate.replace("_", " ").lower(),
        compatible=compatible,
        llm_confidence=max(0.0, min(1.0, confidence)),
        reason=reason,
        semantic_score=profile.semantic_score,
        lexical_score=profile.lexical_score,
        combined_score=profile.combined_score,
        examples=profile.examples,
    )


def embedding_only_decisions(
    profiles: list[RelationProfile], acceptance_threshold: float
) -> list[MappingDecision]:
    return [
        decision_from_profile(
            profile,
            profile.combined_score >= acceptance_threshold,
            "",
            profile.combined_score,
            "Embedding-only decision; LLM validation disabled",
        )
        for profile in profiles
    ]


def accepted_decisions(
    decisions: list[MappingDecision], minimum_llm_confidence: float
) -> list[MappingDecision]:
    return [
        decision for decision in decisions
        if decision.compatible and decision.llm_confidence >= minimum_llm_confidence
    ]


def fetch_projected_facts(
    driver: Any,
    database: str,
    accepted: list[MappingDecision],
    minimum_fact_confidence: float,
    validated_only: bool,
) -> list[dict[str, Any]]:
    if not accepted:
        return []
    predicates = sorted({decision.predicate for decision in accepted})
    decision_index = {
        (
            decision.predicate,
            decision.source_type,
            decision.target_type,
            decision.direction,
        ): decision
        for decision in accepted
    }
    output: list[dict[str, Any]] = []
    with driver.session(database=database) as session:
        for record in session.run(FACT_QUERY, predicates=predicates):
            row = record.data()
            confidence = float(row["confidence"])
            if confidence < minimum_fact_confidence:
                continue
            if validated_only and not bool(row["validated"]):
                continue
            source_type = infer_entity_type(
                dict(row["source_properties"]), list(row["source_labels"])
            )
            target_type = infer_entity_type(
                dict(row["target_properties"]), list(row["target_labels"])
            )
            for direction in ("forward", "reverse"):
                key = (row["predicate"], source_type, target_type, direction)
                decision = decision_index.get(key)
                if decision is None:
                    continue
                if direction == "forward":
                    subject_id, subject_name = row["source_id"], row["source_name"]
                    object_id, object_name = row["target_id"], row["target_name"]
                else:
                    subject_id, subject_name = row["target_id"], row["target_name"]
                    object_id, object_name = row["source_id"], row["source_name"]
                if not subject_id or not object_id or not subject_name or not object_name:
                    continue
                output.append({
                    "subject_id": subject_id,
                    "subject_name": subject_name,
                    "object_id": object_id,
                    "object_name": object_name,
                    "role": decision.role,
                    "source_predicate": row["predicate"],
                    "source_assertion_id": row["assertion_id"],
                    "source_relationship_id": row["relationship_id"],
                    "document_id": row["document_id"],
                    "evidence": row["evidence"],
                    "confidence": confidence,
                    "validated": bool(row["validated"]),
                    "mapping_score": decision.combined_score,
                    "mapping_llm_confidence": decision.llm_confidence,
                })
                break
    return output


def unique(values: Iterable[Any]) -> list[Any]:
    result: list[Any] = []
    seen: set[Any] = set()
    for value in values:
        if value is None or value == "" or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def aggregate_dataset(
    facts: list[dict[str, Any]], schema: TargetSchema
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for fact in facts:
        groups[(fact["subject_id"], fact["object_id"])].append(fact)
    dataset: list[dict[str, Any]] = []
    for group in groups.values():
        first = group[0]
        dataset.append({
            schema.subject_field: first["subject_name"],
            schema.object_field: first["object_name"],
            "association_roles": unique(row["role"] for row in group),
            "source_predicates": unique(row["source_predicate"] for row in group),
            "document_ids": unique(row["document_id"] for row in group),
            "confidence": max(row["confidence"] for row in group),
            "validated": any(row["validated"] for row in group),
            "mapping_confidence": max(row["mapping_llm_confidence"] for row in group),
            "support_count": len(group),
            "evidence": unique(row["evidence"] for row in group),
            "subject_id": first["subject_id"],
            "object_id": first["object_id"],
        })
    return sorted(
        dataset,
        key=lambda row: (
            str(row[schema.subject_field]).casefold(),
            str(row[schema.object_field]).casefold(),
        ),
    )


def materialize_facts(
    driver: Any,
    database: str,
    schema: TargetSchema,
    facts: list[dict[str, Any]],
    batch_size: int,
) -> None:
    relationship_type = cypher_token(schema.canonical_relationship)
    query = f"""
    UNWIND $rows AS row
    MATCH (subject:Entity {{id: row.subject_id}})
    MATCH (object:Entity {{id: row.object_id}})
    MERGE (subject)-[projection:`{relationship_type}` {{
        projection_name: $projection_name,
        source_assertion_id: row.source_assertion_id
    }}]->(object)
    ON CREATE SET projection.created_at = datetime()
    SET projection.schema_field = $schema_field,
        projection.role = row.role,
        projection.source_predicate = row.source_predicate,
        projection.source_relationship_id = row.source_relationship_id,
        projection.document_id = row.document_id,
        projection.evidence = row.evidence,
        projection.confidence = row.confidence,
        projection.validated = row.validated,
        projection.mapping_score = row.mapping_score,
        projection.mapping_llm_confidence = row.mapping_llm_confidence,
        projection.updated_at = datetime()
    """
    with driver.session(database=database) as session:
        for batch in chunks(facts, batch_size):
            session.execute_write(
                lambda tx, rows: tx.run(
                    query,
                    rows=rows,
                    projection_name=schema.name,
                    schema_field=schema.object_field,
                ).consume(),
                batch,
            )


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)


def save_csv(path: Path, rows: list[dict[str, Any]], schema: TargetSchema) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        schema.subject_field,
        schema.object_field,
        "association_roles",
        "source_predicates",
        "document_ids",
        "confidence",
        "validated",
        "mapping_confidence",
        "support_count",
        "evidence",
        "subject_id",
        "object_id",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            item = dict(row)
            for field_name in (
                "association_roles", "source_predicates", "document_ids", "evidence"
            ):
                item[field_name] = " | ".join(str(v) for v in item[field_name])
            writer.writerow(item)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", type=Path, help="Optional target schema JSON")
    parser.add_argument("--uri", default=os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    parser.add_argument("--user", default=os.getenv("NEO4J_USER", "neo4j"))
    parser.add_argument("--password", default=os.getenv("NEO4J_PASSWORD"))
    parser.add_argument("--database", default=os.getenv("NEO4J_DATABASE", "neo4j"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/schema_projection"))
    parser.add_argument(
        "--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2"
    )
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--profile-fact-limit", type=int, default=10000)
    parser.add_argument("--examples-per-profile", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--minimum-similarity", type=float, default=0.20)
    parser.add_argument("--embedding-only-threshold", type=float, default=0.65)
    parser.add_argument("--minimum-llm-confidence", type=float, default=0.65)
    parser.add_argument("--minimum-fact-confidence", type=float, default=0.0)
    parser.add_argument("--validated-only", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--ollama-url", default=os.getenv("OLLAMA_URL", "http://127.0.0.1:11434"))
    parser.add_argument("--ollama-model", default=os.getenv("OLLAMA_MODEL", "qwen3:8b"))
    parser.add_argument(
        "--llm-batch-size", type=int, default=20,
        help="Number of mapping candidates validated in each Ollama request",
    )
    parser.add_argument("--llm-timeout", type=int, default=180)
    parser.add_argument("--llm-retries", type=int, default=2)
    parser.add_argument("--materialize", action="store_true")
    parser.add_argument("--write-batch-size", type=int, default=500)
    return parser.parse_args()


def run_schema_alignment() -> None:
    args = parse_args()
    # logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not args.password:
        raise SystemExit("Set NEO4J_PASSWORD or pass --password")
    for name in ("llm_batch_size", "top_k", "profile_fact_limit", "write_batch_size"):
        if getattr(args, name) < 1:
            raise SystemExit(f"--{name.replace('_', '-')} must be at least 1")

    schema = load_schema(args.schema)
    run_dir = args.output_dir / schema.name
    driver = GraphDatabase.driver(args.uri, auth=(args.user, args.password))
    try:
        driver.verify_connectivity()
        profiles = profile_relationships(
            driver, args.database, schema, args.profile_fact_limit,
            args.examples_per_profile,
        )
        logger.info("Found %d structurally compatible relationship profiles", len(profiles))
        shortlisted = rank_profiles(
            profiles, schema, args.embedding_model, args.embedding_batch_size,
            args.top_k, args.minimum_similarity,
        )
        logger.info("Shortlisted %d profiles for validation", len(shortlisted))

        if args.no_llm:
            decisions = embedding_only_decisions(
                shortlisted, args.embedding_only_threshold
            )
        else:
            validator = OllamaBatchValidator(
                args.ollama_url,
                args.ollama_model,
                args.llm_batch_size,
                args.llm_timeout,
                args.llm_retries,
            )
            decisions = validator.validate(schema, shortlisted)

        accepted = accepted_decisions(decisions, args.minimum_llm_confidence)
        logger.info("Accepted %d of %d candidate mappings", len(accepted), len(decisions))
        facts = fetch_projected_facts(
            driver, args.database, accepted, args.minimum_fact_confidence,
            args.validated_only,
        )
        if args.materialize and facts:
            materialize_facts(
                driver, args.database, schema, facts, args.write_batch_size
            )
            logger.info("Materialized %d schema-aligned assertions", len(facts))
    finally:
        driver.close()

    manifest = {
        "schema": asdict(schema),
        "embedding_model": args.embedding_model,
        "ollama_model": None if args.no_llm else args.ollama_model,
        "llm_batch_size": None if args.no_llm else args.llm_batch_size,
        "accepted_count": len(accepted),
        "decisions": [asdict(decision) for decision in decisions],
    }
    dataset = aggregate_dataset(facts, schema)
    manifest_path = run_dir / "mapping_manifest.json"
    json_path = run_dir / "dataset.json"
    csv_path = run_dir / "dataset.csv"
    save_json(manifest_path, manifest)
    save_json(json_path, dataset)
    save_csv(csv_path, dataset, schema)
    logger.info("Exported %d rows", len(dataset))
    logger.info("Mapping manifest: %s", manifest_path.resolve())
    logger.info("Dataset: %s and %s", csv_path.resolve(), json_path.resolve())


# if __name__ == "__main__":
#     main()