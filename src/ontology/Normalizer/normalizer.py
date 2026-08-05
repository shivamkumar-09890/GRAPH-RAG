from src.models.ontology_ir import (
    OntologyIR,
    EntityType,
    AttributeType,
    RelationshipType,
    Constraint,
)

from .base import BaseNormalizer


class OntologyNormalizer(BaseNormalizer):

    def normalize(self, parsed: dict) -> OntologyIR:

        ir = OntologyIR()

        ####################################################
        # Entities
        ####################################################
        for cls in parsed.get("classes", []):

            ir.entities.append(
                EntityType(
                    name=cls["name"],
                    uri=cls.get("uri")
                )
            )

        ####################################################
        # Datatype Properties -> Attributes
        ####################################################
        for prop in parsed.get("data_properties", []):

            domains = prop.get("domain", [])

            entity = domains[0] if domains else None

            datatype = None

            ranges = prop.get("range", [])

            if ranges:
                datatype = ranges[0]

            ir.attributes.append(
                AttributeType(
                    name=prop["name"],
                    entity=entity,
                    datatype=datatype,
                    uri=prop.get("uri")
                )
            )

        ####################################################
        # Object Properties
        ####################################################
        for rel in parsed.get("relationships", []):

            ir.relationships.append(
                RelationshipType(
                    source=rel["source"],
                    relation=rel["relation"],
                    target=rel["target"],
                    type=rel.get("type", "object_property")
                )
            )

        ####################################################
        # Subclass Constraints
        ####################################################
        for rel in parsed.get("subclasses", []):

            ir.constraints.append(
                Constraint(
                    type="subclass",
                    source=rel["child"],
                    target=rel["parent"]
                )
            )

        ####################################################
        ir.metadata = parsed.get("metadata", {})

        return ir