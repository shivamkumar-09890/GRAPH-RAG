from .ollama_client import OllamaLLM
from .openai_client import OpenAILLM
from .anthropic_client import AnthropicLLM


class LLMFactory:

    @staticmethod
    def create(model_name: str):

        model = model_name.lower()

        if model.startswith("gpt"):
            return OpenAILLM(model_name)

        elif model.startswith("claude"):
            return AnthropicLLM(model_name)

        else:
            # Everything else assumed to be Ollama
            return OllamaLLM(model_name)