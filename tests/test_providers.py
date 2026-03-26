"""Integration tests for LLM providers. Requires Ollama running with qwen2.5:7b pulled."""

import pytest

from joist_llm.schemas import ChatMessage


@pytest.fixture
def simple_messages() -> list[ChatMessage]:
    return [ChatMessage(role="user", content="What is 2+2? Reply with just the number.")]


async def test_ollama_complete(ollama_provider, simple_messages):
    result = await ollama_provider.complete(
        messages=simple_messages,
        model="qwen2.5:7b",
        temperature=0.0,
    )
    assert "4" in result.content
    assert result.model == "qwen2.5:7b"


async def test_ollama_complete_json_mode(ollama_provider):
    messages = [
        ChatMessage(
            role="user",
            content='Return a JSON object with key "answer" and value 42.',
        )
    ]
    result = await ollama_provider.complete(
        messages=messages,
        model="qwen2.5:7b",
        temperature=0.0,
        json_mode=True,
    )
    import json

    data = json.loads(result.content)
    assert data["answer"] == 42


async def test_ollama_stream(ollama_provider, simple_messages):
    tokens = []
    async for token in ollama_provider.stream(
        messages=simple_messages,
        model="qwen2.5:7b",
        temperature=0.0,
    ):
        tokens.append(token)
    full_response = "".join(tokens)
    assert "4" in full_response
    assert len(tokens) > 0
