from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Entity:

    text: str
    start: int
    end: int
    ner_label: str

    sentence_id: int = -1
    document_id: str = ""

    fine_type: str = None
    context: str = None

    entity_type: Optional[str] = None
    canonical_name: Optional[str] = None
    kb_id: Optional[str] = None

    confidence: float = 1.0
    metadata: dict = field(default_factory=dict)