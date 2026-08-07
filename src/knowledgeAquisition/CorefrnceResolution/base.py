"""
Base interface for Coreference Resolution.

A coreference resolver receives the original document text together with
the entities extracted by the NER + Entity Typing stages and returns an
updated list of entities where:

1. Existing entities are assigned a coreference cluster.
2. One entity in each cluster is marked as canonical.
3. New mention entities (pronouns, nominal mentions, etc.) may be added.

Example
-------
Input:

Barack Obama was born in Hawaii.
He attended Harvard.

Entities:
[
    Entity(text="Barack Obama", ...),
    Entity(text="Hawaii", ...),
    Entity(text="Harvard", ...)
]

Output:

[
    Entity(text="Barack Obama", coref_cluster=0, is_canonical=True),
    Entity(text="He", coref_cluster=0, is_canonical=False),
    Entity(text="Hawaii"),
    Entity(text="Harvard")
]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from src.models.comnEntity import Entity

class BaseCoreferenceResolver(ABC):
    """
    Abstract base class for all coreference resolvers.
    """

    @abstractmethod
    def resolve(
        self,
        text: str,
        entities: List[Entity],
    ) -> List[Entity]:
        """
        Perform coreference resolution.

        Parameters
        ----------
        text:
            Original document text.

        entities:
            Output of the NER + Entity Typing pipeline.

        Returns
        -------
        List[Entity]

        The returned list may contain:

        - Updated entities with assigned coreference clusters.
        - Newly created mention entities (pronouns, noun phrases, etc.).
        """
        raise NotImplementedError