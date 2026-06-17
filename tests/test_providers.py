"""Integration tests for LLM providers. Requires Ollama running with qwen2.5:7b pulled."""

import pytest

from joist_llm.providers.openai import OpenAIProvider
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


class _FakeCompletions:
    def __init__(self):
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs

        class _Msg:
            content = "{}"

        class _Choice:
            message = _Msg()

        class _Resp:
            choices = [_Choice()]
            usage = None

        return _Resp()


class _FakeClient:
    def __init__(self):
        self.chat = type("C", (), {"completions": _FakeCompletions()})()


async def test_complete_forwards_extra_body():
    p = OpenAIProvider(
        base_url="http://x/v1",
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    fake = _FakeClient()
    p._client = fake  # bypass real network client
    await p.complete([ChatMessage(role="user", content="hi")], model="qwen")
    assert fake.chat.completions.kwargs["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }


class _FakeStreamCompletions:
    def __init__(self):
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs

        async def _agen():
            return
            yield  # makes this an async generator that yields nothing

        return _agen()


class _FakeStreamClient:
    def __init__(self):
        self.chat = type("C", (), {"completions": _FakeStreamCompletions()})()


async def test_stream_forwards_extra_body():
    p = OpenAIProvider(
        base_url="http://x/v1",
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    fake = _FakeStreamClient()
    p._client = fake
    async for _ in p.stream([ChatMessage(role="user", content="hi")], model="qwen"):
        pass
    assert fake.chat.completions.kwargs["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    assert fake.chat.completions.kwargs["stream"] is True


async def test_complete_forwards_max_tokens():
    p = OpenAIProvider(base_url="http://x/v1")
    fake = _FakeClient()
    p._client = fake  # bypass real network client
    await p.complete([ChatMessage(role="user", content="hi")], model="qwen", max_tokens=8192)
    assert fake.chat.completions.kwargs["max_tokens"] == 8192


async def test_complete_omits_max_tokens_when_none():
    p = OpenAIProvider(base_url="http://x/v1")
    fake = _FakeClient()
    p._client = fake
    await p.complete([ChatMessage(role="user", content="hi")], model="qwen")
    assert "max_tokens" not in fake.chat.completions.kwargs


async def test_stream_forwards_max_tokens():
    p = OpenAIProvider(base_url="http://x/v1")
    fake = _FakeStreamClient()
    p._client = fake
    async for _ in p.stream(
        [ChatMessage(role="user", content="hi")], model="qwen", max_tokens=4096
    ):
        pass
    assert fake.chat.completions.kwargs["max_tokens"] == 4096
