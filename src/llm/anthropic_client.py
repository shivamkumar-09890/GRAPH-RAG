import anthropic

from .base import BaseLLM
from .config import ANTHROPIC_API_KEY


class AnthropicLLM(BaseLLM):

    def __init__(self, model: str):
        self.model = model
        self.client = anthropic.Anthropic(
            api_key=ANTHROPIC_API_KEY
        )

    def generate(self, prompt: str) -> str:

        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return response.content[0].text
    