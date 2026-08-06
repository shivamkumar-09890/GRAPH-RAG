"""
rdf_parser.py

Generic RDF/OWL ontology parser.

Supports:
    - RDF/XML
    - Turtle
    - NTriples
    - N3
    - JSON-LD

This parser converts an ontology into the OntologyIR defined in
ontology_ir.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Iterable, Any

from rdflib import Graph, URIRef, Literal
from rdflib.namespace import RDF, RDFS, OWL

from src.models.ontology_ir import (
    OntologyIR,
    CategoryInfo,
    PropertyInfo,
)


class RDFParser:

    ####################################################################
    # Constructor
    ####################################################################

    def __init__(self):

        self.graph = Graph()

        self.ir = OntologyIR()

    ####################################################################
    # Public API
    ####################################################################

    def parse(self, rdf_file: str | Path) -> OntologyIR:
        """
        Parse an ontology.

        Parameters
        ----------
        rdf_file : str | Path

        Returns
        -------
        OntologyIR
        """

        rdf_file = Path(rdf_file)

        if not rdf_file.exists():
            raise FileNotFoundError(rdf_file)

        print(f"\nLoading ontology: {rdf_file}")

        self.graph.parse(str(rdf_file))

        print(f"Loaded {len(self.graph)} RDF triples.")

        self.ir.metadata["source"] = str(rdf_file)
        self.ir.metadata["triple_count"] = len(self.graph)

        #
        # Actual parsing
        #
        self._parse_classes()
        self._parse_properties()
        self._build_indexes()

        return self.ir

    ####################################################################
    # URI Helpers
    ####################################################################

    @staticmethod
    def short_name(uri: URIRef | str | None) -> Optional[str]:
        """
        Converts

        http://xmlns.com/foaf/0.1/Person

        into

        Person
        """

        if uri is None:
            return None

        uri = str(uri)

        if "#" in uri:
            return uri.split("#")[-1]

        return uri.rstrip("/").split("/")[-1]

    ####################################################################
    # Graph Helpers
    ####################################################################

    def _objects(self, subject, predicate):

        return list(self.graph.objects(subject, predicate))

    def _object(self, subject, predicate):

        values = self._objects(subject, predicate)

        if len(values) == 0:
            return None

        return values[0]

    ####################################################################
    # Literal Helpers
    ####################################################################

    def _literal(self, subject, predicate) -> Optional[str]:

        value = self._object(subject, predicate)

        if value is None:
            return None

        if isinstance(value, Literal):
            return str(value)

        return self.short_name(value)

    ####################################################################
    # Resource Helpers
    ####################################################################

    def _resource_list(
        self,
        subject,
        predicate,
    ) -> list[str]:
        """
        Returns list of URI short names.
        """

        values = []

        for obj in self.graph.objects(subject, predicate):

            if isinstance(obj, URIRef):
                values.append(self.short_name(obj))

        return values

    ####################################################################
    # JSON Serialization
    ####################################################################

    def _to_serializable(self, obj: Any):
        """
        Recursively convert dataclasses / sets into JSON.
        """

        if isinstance(obj, set):
            return sorted(list(obj))

        if isinstance(obj, dict):
            return {
                k: self._to_serializable(v)
                for k, v in obj.items()
            }

        if isinstance(obj, list):
            return [
                self._to_serializable(x)
                for x in obj
            ]

        if hasattr(obj, "__dataclass_fields__"):

            return {
                k: self._to_serializable(v)
                for k, v in obj.__dict__.items()
            }

        return obj

    ####################################################################
    # Save
    ####################################################################

    def save(
        self,
        output_path: str | Path = "output/ontology.json",
    ):
        """
        Save OntologyIR to JSON.
        """

        output_path = Path(output_path)

        #
        # Create output directory
        #
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        serializable = self._to_serializable(self.ir)

        with open(output_path, "w", encoding="utf-8") as f:

            json.dump(
                serializable,
                f,
                indent=4,
                ensure_ascii=False,
            )

        print(f"\nOntology saved to:\n{output_path.resolve()}")

    ####################################################################
    # Summary
    ####################################################################

    def summary(self):

        print("\n" + "=" * 70)
        print("Ontology Summary")
        print("=" * 70)

        print(f"Triples      : {len(self.graph)}")
        print(f"Categories   : {len(self.ir.categories)}")
        print(f"Properties   : {len(self.ir.properties)}")

        edge_count = sum(
            len(v)
            for v in self.ir.subclass_graph.parent_to_children.values()
        )

        print(f"Subclass Edges : {edge_count}")

        print("=" * 70)

    ####################################################################
    # Internal Functions
    ####################################################################
    def _parse_classes(self):
        """
        Parse all ontology classes.
        """

        print("\nParsing ontology classes...")

        class_nodes = set()

        #
        # rdfs:Class
        #
        class_nodes.update(
            self.graph.subjects(RDF.type, RDFS.Class)
        )

        #
        # owl:Class
        #
        class_nodes.update(
            self.graph.subjects(RDF.type, OWL.Class)
        )

        print(f"Found {len(class_nodes)} classes.")

        for cls in class_nodes:

            uri = str(cls)
            name = self.short_name(cls)

            category = CategoryInfo(
                uri=uri,
                name=name,
            )

            ########################################################
            # Basic information
            ########################################################

            category.label = self._literal(
                cls,
                RDFS.label,
            )

            category.comment = self._literal(
                cls,
                RDFS.comment,
            )

            defined_by = self._object(
                cls,
                RDFS.isDefinedBy,
            )

            if defined_by:
                category.defined_by = str(defined_by)

            ########################################################
            # Hierarchy
            ########################################################

            category.superclasses.update(
                self._resource_list(
                    cls,
                    RDFS.subClassOf,
                )
            )

            ########################################################
            # Equivalent Classes
            ########################################################

            category.equivalent_classes.update(
                self._resource_list(
                    cls,
                    OWL.equivalentClass,
                )
            )

            ########################################################
            # Disjoint Classes
            ########################################################

            category.disjoint_classes.update(
                self._resource_list(
                    cls,
                    OWL.disjointWith,
                )
            )

            ########################################################
            # Store
            ########################################################

            self.ir.add_category(category)

        ############################################################
        # Build reverse subclass information
        ############################################################

        for category in self.ir.categories.values():

            for parent in category.superclasses:

                #
                # Graph
                #
                self.ir.subclass_graph.add_edge(
                    parent,
                    category.name,
                )

                #
                # Reverse links
                #
                if parent in self.ir.categories:

                    self.ir.categories[parent].subclasses.add(
                        category.name
                    )

        ####################################################################
        # Parse Properties
        ####################################################################

    def _parse_properties(self):
        """
        Parse every RDF property.
        """

        print("\nParsing ontology properties...")

        property_nodes = set()

        ############################################################
        # Generic RDF property
        ############################################################

        property_nodes.update(
            self.graph.subjects(
                RDF.type,
                RDF.Property,
            )
        )

        ############################################################
        # OWL property types
        ############################################################

        owl_property_types = [

            OWL.ObjectProperty,
            OWL.DatatypeProperty,
            OWL.AnnotationProperty,
            OWL.FunctionalProperty,
            OWL.InverseFunctionalProperty,
            OWL.SymmetricProperty,
            OWL.TransitiveProperty,

        ]

        for t in owl_property_types:

            property_nodes.update(
                self.graph.subjects(
                    RDF.type,
                    t,
                )
            )

        print(f"Found {len(property_nodes)} properties.")

        ############################################################
        # Parse each property
        ############################################################

        for prop in property_nodes:

            uri = str(prop)
            name = self.short_name(prop)

            property_info = PropertyInfo(

                uri=uri,
                name=name,

            )

            ########################################################
            # Label
            ########################################################

            property_info.label = self._literal(
                prop,
                RDFS.label,
            )

            ########################################################
            # Comment
            ########################################################

            property_info.comment = self._literal(
                prop,
                RDFS.comment,
            )

            ########################################################
            # Defined By
            ########################################################

            defined_by = self._object(
                prop,
                RDFS.isDefinedBy,
            )

            if defined_by:

                property_info.defined_by = str(
                    defined_by
                )

            ########################################################
            # Property Type
            ########################################################

            rdf_types = self._resource_list(
                prop,
                RDF.type,
            )

            #
            # Keep first one for now
            #
            if rdf_types:

                property_info.property_type = rdf_types[0]

            ########################################################
            # Domain
            ########################################################

            property_info.domains.update(

                self._resource_list(

                    prop,
                    RDFS.domain,

                )

            )

            ########################################################
            # Range
            ########################################################

            property_info.ranges.update(

                self._resource_list(

                    prop,
                    RDFS.range,

                )

            )

            ########################################################
            # Inverse
            ########################################################

            inverse = self._object(

                prop,
                OWL.inverseOf,

            )

            if inverse:

                property_info.inverse_of = self.short_name(
                    inverse
                )

            ########################################################
            # Equivalent Property
            ########################################################

            property_info.equivalent_properties.update(

                self._resource_list(

                    prop,
                    OWL.equivalentProperty,

                )

            )

            ########################################################
            # Super Properties
            ########################################################

            property_info.superproperties.update(

                self._resource_list(

                    prop,
                    RDFS.subPropertyOf,

                )

            )

            ########################################################
            # Store
            ########################################################

            self.ir.add_property(
                property_info
            )

        ############################################################
        # Build reverse subproperty relation
        ############################################################

        for prop in self.ir.properties.values():

            for parent in prop.superproperties:

                if parent in self.ir.properties:

                    self.ir.properties[parent].subproperties.add(
                        prop.name
                    )

        ############################################################
        # Attach properties to their domains
        ############################################################

        for prop in self.ir.properties.values():

            for domain in prop.domains:

                if domain in self.ir.categories:

                    self.ir.categories[
                        domain
                    ].properties.add(
                        prop.name
                    )

        print("Finished parsing properties.")
    ####################################################################
    # Build Lookup Tables
    ####################################################################

    def _build_indexes(self):
        """
        Build all lookup tables after parsing.

        This also propagates inherited properties through the
        subclass hierarchy.
        """

        print("\nBuilding lookup indexes...")

        ############################################################
        # 1. URI <-> Name lookup
        ############################################################

        for category in self.ir.categories.values():

            self.ir.lookup.uri_to_name[category.uri] = category.name
            self.ir.lookup.name_to_uri[category.name] = category.uri

        for prop in self.ir.properties.values():

            self.ir.lookup.uri_to_name[prop.uri] = prop.name
            self.ir.lookup.name_to_uri[prop.name] = prop.uri

        ############################################################
        # 2. Inherit properties
        ############################################################

        visited = set()

        def inherit_properties(category_name):

            if category_name in visited:
                return

            visited.add(category_name)

            category = self.ir.categories.get(category_name)

            if category is None:
                return

            #
            # Visit parents first
            #
            for parent in category.superclasses:

                inherit_properties(parent)

                if parent in self.ir.categories:

                    category.properties.update(
                        self.ir.categories[parent].properties
                    )

        for category in self.ir.categories:

            inherit_properties(category)

        ############################################################
        # 3. Category -> Properties
        ############################################################

        for category in self.ir.categories.values():

            self.ir.lookup.category_to_properties[
                category.name
            ] = set(category.properties)

        ############################################################
        # 4. Property -> Domains/Ranges
        ############################################################

        for prop in self.ir.properties.values():

            self.ir.lookup.property_to_domains[
                prop.name
            ] = set(prop.domains)

            self.ir.lookup.property_to_ranges[
                prop.name
            ] = set(prop.ranges)

        print("Lookup tables built successfully.")


# ####################################################################
# # Standalone Execution
# ####################################################################

if __name__ == "__main__":
    parser = RDFParser()

    ontology = parser.parse("data/20140114.rdf")

    parser.summary()

    parser.save()