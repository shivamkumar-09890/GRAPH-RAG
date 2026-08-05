from abc import ABC, abstractmethod


class BaseNormalizer(ABC):

    @abstractmethod
    def normalize(self, parsed_ontology):
        raise NotImplementedError