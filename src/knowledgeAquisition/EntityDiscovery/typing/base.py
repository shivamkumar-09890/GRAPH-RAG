from abc import ABC, abstractmethod

from typing import List

from src.models.comnEntity import Entity


class BaseEntityTyper(ABC):

    @abstractmethod
    def assign(self, text: str, entities: List[Entity]) -> List[Entity]:
        pass