from src.llm.factory import LLMFactory


class LLM:

    def __init__(self, model_name: str):
        self.backend = LLMFactory.create(model_name)

    def generate(self, prompt: str) -> str:
        return self.backend.generate(prompt)