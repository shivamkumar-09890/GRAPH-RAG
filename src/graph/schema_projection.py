"""Build and export a schema-aligned Person -> Company projection from Neo4j.

Target dataset schema:
    {"person_name", "company_they_are_associated_with"}

The source graph remains authoritative. Heterogeneous predicates such as
CEO_OF, FOUNDED, and WORKS_FOR are mapped to ASSOCIATED_WITH while their
original predicate and provenance are retained.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from neo4j import GraphDatabase


LOGGER = logging.getLogger("schema_projection")

# Person -[predicate]-> Company
FORWARD_PREDICATES: dict[str, str] = {
    "CEO_OF": "CEO",
    "CHIEF_EXECUTIVE_OF": "CEO",
    "FOUNDED": "founder",
    "FOUNDER_OF": "founder",
    "CO_FOUNDED": "co-founder",
    "CO_FOUNDER_OF": "co-founder",
    "WORKS_FOR": "employee",
    "WORKED_FOR": "former employee",
    "EMPLOYED_BY": "employee",
    "CHAIR_OF": "chair",
    "CHAIRPERSON_OF": "chair",
    "PRESIDENT_OF": "president",
    "DIRECTOR_OF": "director",
    "BOARD_MEMBER_OF": "board member",
    "EXECUTIVE_OF": "executive",
    "LEADS": "leader",
    "MANAGES": "manager",
    "OWNS": "owner",
    "MEMBER_OF": "member",
    "JOINED": "member or employee",
}

# Company -[predicate]-> Person; direction must be reversed in the projection.
REVERSE_PREDICATES: dict[str, str] = {
    "HAS_CEO": "CEO",
    "LED_BY": "leader",
    "FOUNDED_BY": "founder",
    "CO_FOUNDED_BY": "co-founder",
    "EMPLOYS": "employee",
    "HAS_EMPLOYEE": "employee",
    "MANAGED_BY": "manager",
    "OWNED_BY": "owner",
    "HAS_DIRECTOR": "director",
    "HAS_BOARD_MEMBER": "board member",
}

PERSON_TYPES = ["PERSON"]
COMPANY_TYPES = ["ORG", "ORGANIZATION", "COMPANY", "CORPORATION", "BUSINESS"]


SOURCE_QUERY = """
MATCH (person:Entity)-[relation]->(company:Entity)
WHERE type(relation) IN $forward_predicates
  AND ($validated_only = false OR relation.validated = true)
  AND coalesce(relation.confidence, 1.0) >= $minimum_confidence
  AND (
      person:PERSON OR
      toUpper(coalesce(person.entity_type, person.ner_type, '')) IN $person_types
  )
  AND (
      company:ORG OR company:ORGANIZATION OR company:COMPANY OR
      toUpper(coalesce(company.entity_type, company.ner_type, '')) IN $company_types
  )
RETURN person.id AS person_id,
       person.name AS person_name,
       company.id AS company_id,
       company.name AS company_name,
       type(relation) AS source_predicate,
       coalesce(relation.assertion_id, elementId(relation)) AS source_assertion_id,
       relation.document_id AS document_id,
       relation.evidence AS evidence,
       coalesce(relation.confidence, 1.0) AS confidence,
       coalesce(relation.validated, false) AS validated,
       elementId(relation) AS source_relationship_id
UNION ALL
MATCH (company:Entity)-[relation]->(person:Entity)
WHERE type(relation) IN $reverse_predicates
  AND ($validated_only = false OR relation.validated = true)
  AND coalesce(relation.confidence, 1.0) >= $minimum_confidence
  AND (
      person:PERSON OR
      toUpper(coalesce(person.entity_type, person.ner_type, '')) IN $person_types
  )
  AND (
      company:ORG OR company:ORGANIZATION OR company:COMPANY OR
      toUpper(coalesce(company.entity_type, company.ner_type, '')) IN $company_types
  )
RETURN person.id AS person_id,
       person.name AS person_name,
       company.id AS company_id,
       company.name AS company_name,
       type(relation) AS source_predicate,
       coalesce(relation.assertion_id, elementId(relation)) AS source_assertion_id,
       relation.document_id AS document_id,
       relation.evidence AS evidence,
       coalesce(relation.confidence, 1.0) AS confidence,
       coalesce(relation.validated, false) AS validated,
       elementId(relation) AS source_relationship_id
"""


MATERIALIZE_QUERY = """
UNWIND $rows AS row
MATCH (person:Entity {id: row.person_id})
MATCH (company:Entity {id: row.company_id})
MERGE (person)-[association:ASSOCIATED_WITH {
    projection: 'person_company_associations',
    source_assertion_id: row.source_assertion_id
}]->(company)
ON CREATE SET association.created_at = datetime()
SET association.schema_field = 'company_they_are_associated_with',
    association.role = row.role,
    association.source_predicate = row.source_predicate,
    association.source_relationship_id = row.source_relationship_id,
    association.document_id = row.document_id,
    association.evidence = row.evidence,
    association.confidence = row.confidence,
    association.validated = row.validated,
    association.updated_at = datetime()
"""


def unique_nonempty(values: Iterable[Any]) -> list[Any]:
    result: list[Any] = []
    seen: set[Any] = set()
    for value in values:
        if value is None or value == "" or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def fetch_associations(
    driver: Any,
    database: str,
    minimum_confidence: float,
    validated_only: bool,
) -> list[dict[str, Any]]:
    parameters = {
        "forward_predicates": list(FORWARD_PREDICATES),
        "reverse_predicates": list(REVERSE_PREDICATES),
        "person_types": PERSON_TYPES,
        "company_types": COMPANY_TYPES,
        "minimum_confidence": minimum_confidence,
        "validated_only": validated_only,
    }
    with driver.session(database=database) as session:
        records = session.run(SOURCE_QUERY, parameters)
        rows = [record.data() for record in records]

    for row in rows:
        predicate = row["source_predicate"]
        row["role"] = FORWARD_PREDICATES.get(predicate) or REVERSE_PREDICATES[predicate]
    return rows


def materialize_projection(
    driver: Any,
    database: str,
    rows: list[dict[str, Any]],
    batch_size: int,
) -> None:
    with driver.session(database=database) as session:
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            session.execute_write(
                lambda tx, values: tx.run(MATERIALIZE_QUERY, rows=values).consume(),
                batch,
            )


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["person_id"], row["company_id"])].append(row)

    output: list[dict[str, Any]] = []
    for group in groups.values():
        first = group[0]
        output.append({
            "person_name": first["person_name"],
            "company_they_are_associated_with": first["company_name"],
            "association_roles": unique_nonempty(row["role"] for row in group),
            "source_predicates": unique_nonempty(
                row["source_predicate"] for row in group
            ),
            "document_ids": unique_nonempty(row["document_id"] for row in group),
            "confidence": max(float(row["confidence"]) for row in group),
            "validated": any(bool(row["validated"]) for row in group),
            "evidence": unique_nonempty(row["evidence"] for row in group),
            "support_count": len(group),
            "person_id": first["person_id"],
            "company_id": first["company_id"],
        })
    return sorted(
        output,
        key=lambda row: (
            str(row["person_name"]).casefold(),
            str(row["company_they_are_associated_with"]).casefold(),
        ),
    )


def write_json(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(rows, stream, indent=2, ensure_ascii=False)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "person_name",
        "company_they_are_associated_with",
        "association_roles",
        "source_predicates",
        "document_ids",
        "confidence",
        "validated",
        "support_count",
        "evidence",
        "person_id",
        "company_id",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            for field in ("association_roles", "source_predicates", "document_ids"):
                csv_row[field] = " | ".join(str(value) for value in row[field])
            csv_row["evidence"] = " || ".join(str(value) for value in row["evidence"])
            writer.writerow(csv_row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default=os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    parser.add_argument("--user", default=os.getenv("NEO4J_USER", "neo4j"))
    parser.add_argument("--password", default=os.getenv("NEO4J_PASSWORD"))
    parser.add_argument("--database", default=os.getenv("NEO4J_DATABASE", "neo4j"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("output/schema_datasets")
    )
    parser.add_argument("--minimum-confidence", type=float, default=0.0)
    parser.add_argument("--validated-only", action="store_true")
    parser.add_argument(
        "--materialize",
        action="store_true",
        help="Create provenance-preserving ASSOCIATED_WITH relationships in Neo4j",
    )
    parser.add_argument("--batch-size", type=int, default=500)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not args.password:
        raise SystemExit("Set NEO4J_PASSWORD or pass --password")
    if not 0.0 <= args.minimum_confidence <= 1.0:
        raise SystemExit("--minimum-confidence must be between 0 and 1")

    driver = GraphDatabase.driver(args.uri, auth=(args.user, args.password))
    try:
        driver.verify_connectivity()
        source_rows = fetch_associations(
            driver,
            args.database,
            args.minimum_confidence,
            args.validated_only,
        )
        if args.materialize and source_rows:
            materialize_projection(driver, args.database, source_rows, args.batch_size)
            LOGGER.info("Materialized %d ASSOCIATED_WITH assertions", len(source_rows))
    finally:
        driver.close()

    dataset = aggregate_rows(source_rows)
    json_path = args.output_dir / "person_company_associations.json"
    csv_path = args.output_dir / "person_company_associations.csv"
    write_json(json_path, dataset)
    write_csv(csv_path, dataset)
    LOGGER.info("Exported %d dataset rows to %s and %s", len(dataset), csv_path, json_path)


if __name__ == "__main__":
    main()
