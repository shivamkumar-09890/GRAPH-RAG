import pytest

from src.llm.factory import LLMFactory
from src.llm.manager import LLM

# ----------------------------------------------------
# Factory Tests
# ----------------------------------------------------

def test_factory_returns_ollama():
    llm = LLMFactory.create("qwen3:8b")
    assert llm.__class__.__name__ == "OllamaLLM"


def test_factory_returns_openai():
    llm = LLMFactory.create("gpt-5")
    assert llm.__class__.__name__ == "OpenAILLM"


def test_factory_returns_anthropic():
    llm = LLMFactory.create("claude-sonnet-4")
    assert llm.__class__.__name__ == "AnthropicLLM"


# ----------------------------------------------------
# Ollama Integration Test
# ----------------------------------------------------

def test_qwen_response():

    llm = LLM("qwen3:8b")

    response = llm.generate(
        "Reply with exactly one word: Hello"
    )

    assert isinstance(response, str)
    assert len(response) > 0


# # ----------------------------------------------------
# # Optional OpenAI Test
# # Requires OPENAI_API_KEY
# # ----------------------------------------------------

# @pytest.mark.skip(reason="Requires OpenAI API key")
# def test_openai():

#     llm = LLM("gpt-5")

#     response = llm.generate(
#         "What is 2+2?"
#     )

#     assert isinstance(response, str)


# # ----------------------------------------------------
# # Optional Claude Test
# # Requires ANTHROPIC_API_KEY
# # ----------------------------------------------------

# @pytest.mark.skip(reason="Requires Anthropic API key")
# def test_claude():

#     llm = LLM("claude-sonnet-4")

#     response = llm.generate(
#         "What is AI?"
#     )

#     assert isinstance(response, str)