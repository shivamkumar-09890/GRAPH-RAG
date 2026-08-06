"""
ontology_ir.py

Intermediate Representation (IR) for RDF/OWL Ontologies.

This module defines a generic in-memory representation for ontologies parsed
from RDF-based formats such as RDF/XML, Turtle, N-Triples, N3, and JSON-LD.
The Intermediate Representation (IR) abstracts away serialization-specific
details and provides a unified structure that can be consumed by downstream
ontology processing, knowledge graph construction, validation, and
Graph-RAG pipelines.

Rather than working directly with RDF triples, the parser converts ontology
elements into structured Python objects that explicitly capture classes,
properties, inheritance relationships, and semantic constraints. This
representation simplifies querying, reasoning, and ontology-guided
information extraction.

The module is designed to be ontology-agnostic and can represent vocabularies
such as FOAF, Schema.org, DBpedia, SKOS, Wikidata ontologies, and custom OWL
ontologies without requiring ontology-specific logic.

---------------------------------------------------------------------------
Core Components
---------------------------------------------------------------------------

CategoryInfo
    Represents an ontology class (category/entity type), such as
    'Person', 'Organization', or 'CreativeWork'.

    Stores:
        • URI and local name
        • Human-readable label and description
        • Superclass and subclass relationships
        • Equivalent and disjoint classes
        • Associated properties (derived from property domains)
        • Additional ontology annotations

PropertyInfo
    Represents an ontology property.

    Stores:
        • URI and local name
        • Property type
            - ObjectProperty
            - DatatypeProperty
            - AnnotationProperty
            - FunctionalProperty
            - etc.
        • Domain and range constraints
        • Inverse relationships
        • Super/Sub property hierarchy
        • Equivalent properties
        • Additional annotations

SubclassGraph
    Maintains the ontology inheritance graph separately from the class
    definitions. This enables efficient traversal operations such as:

        • Parent lookup
        • Child lookup
        • Ancestor retrieval
        • Descendant retrieval

    Separating the graph from individual classes avoids repeatedly traversing
    the ontology whenever inheritance reasoning is required.

OntologyLookup
    Contains precomputed lookup tables generated after parsing.

    These indexes enable constant-time retrieval for common ontology queries,
    including:

        • URI ↔ Name resolution
        • Category → Valid Properties
        • Property → Domain Classes
        • Property → Range Classes

    These lookup structures are heavily used during ontology validation,
    constraint checking, and Graph-RAG information extraction.

OntologyIR
    The top-level ontology container.

    It aggregates all parsed ontology information, including:

        • Categories
        • Properties
        • Subclass graph
        • Lookup indexes
        • Metadata

    It also exposes utility methods for querying ontology elements,
    validating class-property combinations, and accessing semantic
    relationships.

---------------------------------------------------------------------------
Design Goals
---------------------------------------------------------------------------

The IR is designed with the following objectives:

    • Generic
        Supports any RDF/OWL ontology regardless of domain.

    • Efficient
        Frequently used relationships are pre-indexed for fast lookup.

    • Extensible
        New ontology constructs (restrictions, cardinality constraints,
        individuals, ontology imports, etc.) can be incorporated without
        redesigning the existing data model.

    • Graph-RAG Friendly
        The representation serves as the semantic backbone for ontology-aware
        knowledge graph construction, schema-guided information extraction,
        entity validation, and retrieval-augmented generation pipelines.

---------------------------------------------------------------------------
Typical Workflow
---------------------------------------------------------------------------

RDF/XML / Turtle / JSON-LD
            │
            ▼
      RDFParser (rdflib)
            │
            ▼
       OntologyIR (this module)
            │
            ├── Knowledge Graph Construction
            ├── Ontology Validation
            ├── Entity & Relation Extraction
            ├── Schema-Constrained Triple Generation
            └── Graph-RAG Retrieval & Reasoning
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set


# ============================================================
# Category / Class
# ============================================================

@dataclass
class CategoryInfo:
    """
    Represents an ontology class/category.
    Example:
        foaf:Person
        foaf:Organization
        schema:CreativeWork
    """

    # Basic information
    uri: str
    name: str

    label: Optional[str] = None
    comment: Optional[str] = None
    defined_by: Optional[str] = None

    # Hierarchy
    superclasses: Set[str] = field(default_factory=set)
    subclasses: Set[str] = field(default_factory=set)

    # OWL semantics
    equivalent_classes: Set[str] = field(default_factory=set)
    disjoint_classes: Set[str] = field(default_factory=set)

    # Properties whose domain includes this category
    properties: Set[str] = field(default_factory=set)

    # Additional annotations
    annotations: Dict[str, str] = field(default_factory=dict)


# ============================================================
# Property
# ============================================================

@dataclass
class PropertyInfo:
    """
    Represents an RDF/OWL property.
    """

    uri: str
    name: str

    label: Optional[str] = None
    comment: Optional[str] = None
    defined_by: Optional[str] = None

    # DatatypeProperty / ObjectProperty / AnnotationProperty
    property_type: Optional[str] = None

    # Constraints
    domains: Set[str] = field(default_factory=set)
    ranges: Set[str] = field(default_factory=set)

    # OWL semantics
    inverse_of: Optional[str] = None

    equivalent_properties: Set[str] = field(default_factory=set)
    subproperties: Set[str] = field(default_factory=set)
    superproperties: Set[str] = field(default_factory=set)

    # Additional annotations
    annotations: Dict[str, str] = field(default_factory=dict)


# ============================================================
# Subclass Graph
# ============================================================

@dataclass
class SubclassGraph:
    """
    Stores the inheritance graph separately.
    """

    parent_to_children: Dict[str, Set[str]] = field(default_factory=dict)
    child_to_parents: Dict[str, Set[str]] = field(default_factory=dict)

    def add_edge(self, parent: str, child: str):

        self.parent_to_children.setdefault(parent, set()).add(child)
        self.child_to_parents.setdefault(child, set()).add(parent)

    ####################################################################
    # Ancestors
    ####################################################################

    def ancestors(self, node):

        visited = set()

        def dfs(x):

            for parent in self.child_to_parents.get(x, set()):

                if parent not in visited:

                    visited.add(parent)
                    dfs(parent)

        dfs(node)

        return visited

    ####################################################################
    # Descendants
    ####################################################################

    def descendants(self, node):

        visited = set()

        def dfs(x):

            for child in self.parent_to_children.get(x, set()):

                if child not in visited:

                    visited.add(child)
                    dfs(child)

        dfs(node)

        return visited


# ============================================================
# Lookup Tables
# ============================================================

@dataclass
class OntologyLookup:
    """
    Fast lookup indexes.

    These are automatically built after parsing.
    """

    # URI → Name
    uri_to_name: Dict[str, str] = field(default_factory=dict)

    # Name → URI
    name_to_uri: Dict[str, str] = field(default_factory=dict)

    # Category → valid properties
    category_to_properties: Dict[str, Set[str]] = field(default_factory=dict)

    # Property → valid domains
    property_to_domains: Dict[str, Set[str]] = field(default_factory=dict)

    # Property → valid ranges
    property_to_ranges: Dict[str, Set[str]] = field(default_factory=dict)


# ============================================================
# Main Ontology IR
# ============================================================

@dataclass
class OntologyIR:
    """
    Complete ontology representation.
    """

    # ======================================================
    # Main Storage
    # ======================================================

    categories: Dict[str, CategoryInfo] = field(default_factory=dict)

    properties: Dict[str, PropertyInfo] = field(default_factory=dict)

    subclass_graph: SubclassGraph = field(default_factory=SubclassGraph)

    lookup: OntologyLookup = field(default_factory=OntologyLookup)

    # ======================================================
    # Statistics
    # ======================================================

    metadata: Dict[str, str] = field(default_factory=dict)

    # ======================================================
    # Utility Methods
    # ======================================================

    def add_category(self, category: CategoryInfo):

        self.categories[category.name] = category

        self.lookup.uri_to_name[category.uri] = category.name
        self.lookup.name_to_uri[category.name] = category.uri

    def add_property(self, prop: PropertyInfo):

        self.properties[prop.name] = prop

        self.lookup.uri_to_name[prop.uri] = prop.name
        self.lookup.name_to_uri[prop.name] = prop.uri

    def build_indexes(self):
        """
        Build lookup tables after parsing.
        """

        # ---------------------------------------------
        # Category -> Properties
        # ---------------------------------------------

        for category in self.categories.values():

            self.lookup.category_to_properties[
                category.name
            ] = set(category.properties)

        # ---------------------------------------------
        # Property -> Domains
        # ---------------------------------------------

        for prop in self.properties.values():

            self.lookup.property_to_domains[
                prop.name
            ] = set(prop.domains)

            self.lookup.property_to_ranges[
                prop.name
            ] = set(prop.ranges)

    # ======================================================
    # Lookup Helpers
    # ======================================================

    def get_category(self, name: str) -> Optional[CategoryInfo]:

        return self.categories.get(name)

    def get_property(self, name: str) -> Optional[PropertyInfo]:

        return self.properties.get(name)

    def get_properties_of_category(self, category: str):

        return self.lookup.category_to_properties.get(category, set())

    def get_domains(self, prop: str):

        return self.lookup.property_to_domains.get(prop, set())

    def get_ranges(self, prop: str):

        return self.lookup.property_to_ranges.get(prop, set())

    def is_valid_property(self, category: str, prop: str):

        return prop in self.lookup.category_to_properties.get(category, set())

    ####################################################################
    # Category Helpers
    ####################################################################

    def has_category(self, name: str):

        return name in self.categories

    def has_property(self, name: str):

        return name in self.properties

    ####################################################################
    # URI Lookup
    ####################################################################

    def uri(self, name: str):

        return self.lookup.name_to_uri.get(name)

    def name(self, uri: str):

        return self.lookup.uri_to_name.get(uri)

    ####################################################################
    # Domain Lookup
    ####################################################################

    def domains_of(self, property_name):

        return self.lookup.property_to_domains.get(
            property_name,
            set(),
        )

    ####################################################################
    # Range Lookup
    ####################################################################

    def ranges_of(self, property_name):

        return self.lookup.property_to_ranges.get(
            property_name,
            set(),
        )

    ####################################################################
    # Category Properties
    ####################################################################

    def properties_of(self, category):

        return self.lookup.category_to_properties.get(
            category,
            set(),
        )

    ####################################################################
    # Validation
    ####################################################################

    def is_valid_property(
        self,
        category,
        property_name,
    ):

        return property_name in self.lookup.category_to_properties.get(
            category,
            set(),
        )

    # ======================================================
    # Pretty Summary
    # ======================================================

    def summary(self):

        print("=" * 60)
        print("Ontology Summary")
        print("=" * 60)

        print(f"Categories : {len(self.categories)}")
        print(f"Properties : {len(self.properties)}")

        edges = sum(
            len(v)
            for v in self.subclass_graph.parent_to_children.values()
        )

        print(f"Subclass Edges : {edges}")

        print("=" * 60)
