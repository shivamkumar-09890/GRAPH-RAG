from abc import ABC, abstractmethod
from typing import List

from src.models.comnEntity import Entity


class BaseEntityLinker(ABC):
    """
    Abstract base class for Entity Linking systems.

    Implementations should resolve entity mentions
    to canonical Knowledge Base entities.
    """

    @abstractmethod
    def link(
        self,
        entities: List[Entity]
    ) -> List[Entity]:
        """
        Resolve every entity.

        Parameters
        ----------
        entities : List[Entity]

        Returns
        -------
        List[Entity]
            Same entities with

            canonical_name
            entity_id
            kb_source

            filled.
        """
        pass