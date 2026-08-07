from dataclasses import dataclass, field, asdict
from typing import Optional

from src.models.comnEntity import Entity


@dataclass
class Triplet:
    """
    Represents a Subject-Predicate-Object (SPO) relationship extracted
    from a document.

    Example:
        Subject   : Abigail Johnson
        Predicate : worksFor
        Object    : Fidelity Investments
    """

    subject: Entity
    predicate: str
    object: Entity

    # Supporting information
    sentence: str
    document_id: str

    # Extraction metadata
    confidence: float = 1.0
    extractor: Optional[str] = None

    # Validation / provenance
    validated: bool = False

    # Additional information
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Converts the Triplet dataclass and its nested Entities into a dictionary."""
        return asdict(self)