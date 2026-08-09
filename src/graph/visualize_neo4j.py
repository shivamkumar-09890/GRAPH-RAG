"""Export a Neo4j knowledge graph as a self-contained interactive HTML file."""

from __future__ import annotations

import argparse
import html
import logging
import os
import webbrowser
from pathlib import Path
from typing import Any

from neo4j import GraphDatabase
from pyvis.network import Network


LOGGER = logging.getLogger("visualize_neo4j")

TYPE_COLORS = {
    "PERSON": "#ef4444",
    "ORG": "#3b82f6",
    "ORGANIZATION": "#3b82f6",
    "GPE": "#22c55e",
    "LOCATION": "#22c55e",
    "LOC": "#22c55e",
    "DATE": "#f59e0b",
    "EVENT": "#a855f7",
    "PRODUCT": "#ec4899",
    "WORK_OF_ART": "#14b8a6",
    "ENTITY": "#64748b",
}


def clean_properties(properties: dict[str, Any]) -> dict[str, Any]:
    """Convert Neo4j values into short, display-friendly strings."""
    cleaned: dict[str, Any] = {}
    for key, value in properties.items():
        if value is None or key == "evidence":
            continue
        rendered = str(value)
        cleaned[key] = rendered if len(rendered) <= 300 else rendered[:297] + "..."
    return cleaned


def tooltip(title: str, properties: dict[str, Any]) -> str:
    rows = [f"<b>{html.escape(title)}</b>"]
    for key, value in clean_properties(properties).items():
        rows.append(f"{html.escape(str(key))}: {html.escape(str(value))}")
    return "<br>".join(rows)


def node_type(properties: dict[str, Any], labels: list[str]) -> str:
    value = properties.get("entity_type") or properties.get("ner_type")
    if value:
        return str(value).upper()
    return next((label.upper() for label in labels if label != "Entity"), "ENTITY")


def export_graph(
    uri: str,
    user: str,
    password: str,
    database: str,
    output: Path,
    limit: int,
    height: str,
    open_browser: bool,
) -> tuple[int, int]:
    driver = GraphDatabase.driver(uri, auth=(user, password))
    query = """
    MATCH (source:Entity)-[relationship]->(target:Entity)
    RETURN elementId(source) AS source_id,
           labels(source) AS source_labels,
           properties(source) AS source_properties,
           elementId(relationship) AS relationship_id,
           type(relationship) AS relationship_type,
           properties(relationship) AS relationship_properties,
           elementId(target) AS target_id,
           labels(target) AS target_labels,
           properties(target) AS target_properties
    LIMIT $limit
    """

    graph = Network(
        height=height,
        width="100%",
        directed=True,
        bgcolor="#0f172a",
        font_color="#e2e8f0",
        cdn_resources="in_line",
        select_menu=True,
        filter_menu=True,
    )
    graph.set_options(
        """
        {
          "nodes": {
            "shape": "dot",
            "size": 22,
            "borderWidth": 2,
            "font": {"size": 16, "face": "Arial", "color": "#e2e8f0"}
          },
          "edges": {
            "arrows": {"to": {"enabled": true, "scaleFactor": 0.8}},
            "color": {"color": "#94a3b8", "highlight": "#f8fafc"},
            "font": {"size": 12, "color": "#cbd5e1", "strokeWidth": 4,
                     "strokeColor": "#0f172a"},
            "smooth": {"enabled": true, "type": "dynamic"}
          },
          "interaction": {
            "hover": true,
            "navigationButtons": true,
            "keyboard": true,
            "multiselect": true
          },
          "physics": {
            "enabled": true,
            "solver": "forceAtlas2Based",
            "forceAtlas2Based": {
              "gravitationalConstant": -60,
              "centralGravity": 0.01,
              "springLength": 170,
              "springConstant": 0.08,
              "avoidOverlap": 0.7
            },
            "stabilization": {"enabled": true, "iterations": 1000}
          }
        }
        """
    )

    seen_nodes: set[str] = set()
    edge_count = 0
    try:
        driver.verify_connectivity()
        with driver.session(database=database) as session:
            for record in session.run(query, limit=limit):
                for prefix in ("source", "target"):
                    node_id = record[f"{prefix}_id"]
                    if node_id in seen_nodes:
                        continue
                    properties = dict(record[f"{prefix}_properties"])
                    labels = list(record[f"{prefix}_labels"])
                    kind = node_type(properties, labels)
                    name = str(properties.get("name") or properties.get("canonical_name") or node_id)
                    graph.add_node(
                        node_id,
                        label=name,
                        title=tooltip(name, {"type": kind, **properties}),
                        color=TYPE_COLORS.get(kind, TYPE_COLORS["ENTITY"]),
                        group=kind,
                    )
                    seen_nodes.add(node_id)

                relationship_type = record["relationship_type"]
                relationship_properties = dict(record["relationship_properties"])
                graph.add_edge(
                    record["source_id"],
                    record["target_id"],
                    label=relationship_type,
                    title=tooltip(relationship_type, relationship_properties),
                    id=record["relationship_id"],
                )
                edge_count += 1
    finally:
        driver.close()

    if not edge_count:
        raise RuntimeError("Neo4j returned no Entity relationships to visualize")

    output.parent.mkdir(parents=True, exist_ok=True)
    graph.write_html(str(output), notebook=False, open_browser=False)
    if open_browser:
        webbrowser.open(output.resolve().as_uri())
    return len(seen_nodes), edge_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default=os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    parser.add_argument("--user", default=os.getenv("NEO4J_USER", "neo4j"))
    parser.add_argument("--password", default=os.getenv("NEO4J_PASSWORD"))
    parser.add_argument("--database", default=os.getenv("NEO4J_DATABASE", "neo4j"))
    parser.add_argument("--output", type=Path, default=Path("output/graph_visualization.html"))
    parser.add_argument("--limit", type=int, default=1000,
                        help="Maximum number of relationships to export")
    parser.add_argument("--height", default="850px")
    parser.add_argument("--open", action="store_true", dest="open_browser",
                        help="Open the visualization after exporting")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not args.password:
        raise SystemExit("Set NEO4J_PASSWORD or pass --password")
    if args.limit < 1:
        raise SystemExit("--limit must be at least 1")

    nodes, edges = export_graph(
        uri=args.uri,
        user=args.user,
        password=args.password,
        database=args.database,
        output=args.output,
        limit=args.limit,
        height=args.height,
        open_browser=args.open_browser,
    )
    LOGGER.info("Saved %d nodes and %d relationships to %s", nodes, edges,
                args.output.resolve())


if __name__ == "__main__":
    main()