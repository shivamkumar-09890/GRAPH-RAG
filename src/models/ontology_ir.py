from dataclasses import dataclass, field


@dataclass
class EntityType:
    name: str
    uri: str | None = None
    description: str | None = None


@dataclass
class AttributeType:
    name: str
    entity: str | None = None
    datatype: str | None = None
    uri: str | None = None


@dataclass
class RelationshipType:
    source: str
    relation: str
    target: str
    type: str = "object_property"
    uri: str | None = None


@dataclass
class Constraint:
    type: str
    source: str
    target: str | None = None
    value: str | int | None = None


@dataclass
class OntologyIR:

    entities: list[EntityType] = field(default_factory=list)

    attributes: list[AttributeType] = field(default_factory=list)

    relationships: list[RelationshipType] = field(default_factory=list)

    constraints: list[Constraint] = field(default_factory=list)

    metadata: dict = field(default_factory=dict)