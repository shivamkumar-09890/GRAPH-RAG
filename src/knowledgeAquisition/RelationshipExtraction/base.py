from abc import ABC, abstractmethod

from src.models.SPO_Triplet import Triplet
from src.models.comnEntity import Entity

class RelationExtractor(ABC):

    @abstractmethod
    def extract(
        self,
        text: str,
        entities: list[Entity],
        document_id: str,
    ) -> list[Triplet]:
        """
        Extract SPO triplets from the given text.

        Parameters
        ----------
        text:
            Document or sentence text.

        entities:
            Detected entities within the text.

        document_id:
            Source document identifier.

        Returns
        -------
        list[Triplet]
        """
        pass