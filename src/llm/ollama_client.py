from ollama import Client

from src.llm.base import BaseLLM
from src.llm.config import OLLAMA_URL


class OllamaLLM(BaseLLM):

    def __init__(self, model: str):
        self.model = model
        self.client = Client(host=OLLAMA_URL)

    def generate(self, prompt: str) -> str:

        response = self.client.chat(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return response["message"]["content"]