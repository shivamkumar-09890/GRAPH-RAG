from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Entity:
    text: str
    start: int
    end: int
    document_id: str = ""

    wiki_url: Optional[str] = None
    fine_type: str = None
    context: str = None
    ner_type: Optional[str] = None

    entity_type: Optional[str] = None
    canonical_name: Optional[str] = None
    kb_id: Optional[str] = None

    confidence: float = 1.0
    linking_score: float = 0.0
    metadata: dict = field(default_factory=dict)

    coref_cluster: Optional[int] = None
    is_canonical: bool = True
    mention_type: Optional[str] = None  

    def to_dict(self) -> dict:
        """Converts the Entity dataclass into a dictionary."""
        return asdict(self)