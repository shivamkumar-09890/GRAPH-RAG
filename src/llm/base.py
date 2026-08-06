from abc import ABC, abstractmethod


class BaseLLM(ABC):
    """
    Base class for all LLM providers.
    """

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """
        Generate response for the given prompt.
        """
        pass