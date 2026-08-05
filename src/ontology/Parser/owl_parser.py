from pathlib import Path

from rdflib import Graph, RDF, RDFS, OWL

from src.ontology.Parser.base import BaseOntologyParser


class OwlParser(BaseOntologyParser):
    """
    Parser for OWL/RDF ontologies.
    """

    BUILTIN_CLASSES = {
        str(RDFS.Class),
        str(RDF.Property),
        str(OWL.Class),
        str(OWL.Thing),
        str(OWL.Nothing),
    }

    BUILTIN_TYPES = {
        # Classes
        OWL.Class,
        RDFS.Class,

        # Properties
        RDF.Property,
        OWL.ObjectProperty,
        OWL.DatatypeProperty,
        OWL.AnnotationProperty,

        # Property Characteristics
        OWL.FunctionalProperty,
        OWL.InverseFunctionalProperty,
        OWL.TransitiveProperty,
        OWL.SymmetricProperty,
        OWL.AsymmetricProperty,

        # Ontology metadata
        OWL.Ontology,

        # Restrictions
        OWL.Restriction,

        # Lists / containers
        RDF.List,
    }

    @classmethod
    def supported_extensions(cls):
        return [".owl", ".rdf", ".ttl", ".xml"]

    def parse(self):

        graph = Graph()
        graph.parse(str(self.ontology_file))

        ontology = {
            "classes": [],
            "object_properties": [],
            "data_properties": [],
            "subclasses": [],
            "relationships": [],
            "individuals": [],
            "metadata": {}
        }

        class_uris = set()

        ####################################################
        # CLASSES
        ####################################################
        for cls in graph.subjects(RDF.type, OWL.Class):

            if str(cls) in self.BUILTIN_CLASSES:
                continue

            class_uris.add(cls)

            ontology["classes"].append({
                "name": self._label(graph, cls),
                "uri": str(cls)
            })

        ####################################################
        # SUBCLASS RELATIONSHIPS
        ####################################################
        for child, _, parent in graph.triples((None, RDFS.subClassOf, None)):

            if child not in class_uris:
                continue

            ontology["subclasses"].append({
                "child": self._label(graph, child),
                "parent": self._label(graph, parent)
            })

        ####################################################
        # OBJECT PROPERTIES
        ####################################################
        for prop in graph.subjects(RDF.type, OWL.ObjectProperty):

            domains = [
                self._label(graph, d)
                for d in graph.objects(prop, RDFS.domain)
            ]

            ranges = [
                self._label(graph, r)
                for r in graph.objects(prop, RDFS.range)
            ]

            ontology["object_properties"].append({
                "name": self._label(graph, prop),
                "uri": str(prop),
                "domain": domains,
                "range": ranges
            })

            for d in domains:
                for r in ranges:
                    ontology["relationships"].append({
                        "type": "object_property",
                        "source": d,
                        "relation": self._label(graph, prop),
                        "target": r
                    })

        ####################################################
        # DATA PROPERTIES
        ####################################################
        for prop in graph.subjects(RDF.type, OWL.DatatypeProperty):

            ontology["data_properties"].append({
                "name": self._label(graph, prop),
                "uri": str(prop),
                "domain": [
                    self._label(graph, d)
                    for d in graph.objects(prop, RDFS.domain)
                ],
                "range": [
                    self._label(graph, r)
                    for r in graph.objects(prop, RDFS.range)
                ]
            })

        ####################################################
        # TRUE INDIVIDUALS
        ####################################################

        seen = set()

        for subject in set(graph.subjects()):

            if subject in seen:
                continue

            seen.add(subject)

            # Get ALL rdf:types for this subject
            types = set(graph.objects(subject, RDF.type))

            if not types:
                continue

            # Ignore ontology schema objects
            if any(t in self.BUILTIN_TYPES for t in types):
                continue

            # Ignore classes
            if subject in class_uris:
                continue

            ontology["individuals"].append({
                "name": self._label(graph, subject),
                "uri": str(subject),
                "classes": [self._label(graph, t) for t in types]
            })

        ####################################################
        # METADATA
        ####################################################
        ontology["metadata"] = {
            "file": str(self.ontology_file),
            "num_classes": len(ontology["classes"]),
            "num_object_properties": len(ontology["object_properties"]),
            "num_data_properties": len(ontology["data_properties"]),
            "num_subclasses": len(ontology["subclasses"]),
            "num_relationships": len(ontology["relationships"]),
            "num_individuals": len(ontology["individuals"])
        }

        return ontology

    @staticmethod
    def _label(graph: Graph, node):

        label = graph.value(node, RDFS.label)

        if label:
            return str(label)

        uri = str(node)

        if "#" in uri:
            return uri.split("#")[-1]

        return Path(uri).name