from dataclasses import dataclass
from typing import Optional

@dataclass
class CandidateEntity:
    """
    Represents one candidate entity retrieved from a Knowledge Base.
    """

    entity_id: str                   # e.g. Q76
    canonical_name: str              # e.g. Barack Obama

    description: Optional[str] = None

    aliases: Optional[list[str]] = None

    entity_type: Optional[str] = None

    source: str = "wikidata"

    score: float = 0.0               # Ranking score

    url: Optional[str] = None