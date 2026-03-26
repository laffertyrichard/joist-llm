import pytest

from joist_llm.providers.ollama import OllamaProvider


@pytest.fixture
def ollama_provider() -> OllamaProvider:
    """Ollama provider pointed at local server. Requires Ollama running."""
    return OllamaProvider()
