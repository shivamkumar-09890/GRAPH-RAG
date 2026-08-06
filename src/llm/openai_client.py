from openai import OpenAI

from .base import BaseLLM
from .config import OPENAI_API_KEY


class OpenAILLM(BaseLLM):

    def __init__(self, model: str):
        self.model = model
        self.client = OpenAI(api_key=OPENAI_API_KEY)

    def generate(self, prompt: str) -> str:

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return response.choices[0].message.content