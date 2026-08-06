from abc import ABC, abstractmethod

from typing import List

from src.models.comnEntity import Entity


class BaseNER(ABC):

    @abstractmethod
    def extract(self, text: str) -> List[Entity]:
        pass