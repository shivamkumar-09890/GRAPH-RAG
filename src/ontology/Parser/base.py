from abc import ABC, abstractmethod
from pathlib import Path

class BaseOntologyParser(ABC):
    def __init__(self, ontology_file: str | Path):
        self.ontology_file = Path(ontology_file)

    @abstractmethod
    def parse(self) -> dict:
        """Return the ontology in a standardized format."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def supported_extensions(cls) -> list[str]:
        """Return supported file extensions."""
        raise NotImplementedError