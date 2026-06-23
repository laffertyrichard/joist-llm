import pytest
from fastapi import HTTPException

from joist_llm.anthropic_facade import (
    AnthropicMessage,
    AnthropicMessagesRequest,
    anthropic_text,
    anthropic_usage,
    chat_messages_from_anthropic,
    response_from_completion,
)
from joist_llm.endpoints.anthropic_messages import handle_anthropic_messages
from joist_llm.rag.service import RetrievedContext
from joist_llm.routing import ModelRouter
from joist_llm.config import Settings
from joist_llm.schemas import CompletionResult


def test_text_extraction_accepts_string_and_text_blocks():
    assert anthropic_text("plain text") == "plain text"
    assert anthropic_text([
        {"type": "text", "text": "hello"},
        {"type": "image", "source": {"type": "base64"}},
        {"type": "text", "text": "world"},
    ]) == "hello\nworld"


def test_anthropic_request_rejects_placeholder_model():
    with pytest.raises(ValueError, match="real model id"):
        AnthropicMessagesRequest(
            model="string",
            max_tokens=1024,
            messages=[AnthropicMessage(role="user", content="Hi")],
        )


def test_anthropic_request_strips_model():
    request = AnthropicMessagesRequest(
        model="  local-chat  ",
        max_tokens=1024,
        messages=[AnthropicMessage(role="user", content="Hi")],
    )

    assert request.model == "local-chat"


def test_anthropic_request_converts_messages_and_keeps_system_first():
    request = AnthropicMessagesRequest(
        model="local-chat",
        max_tokens=1024,
        system=[{"type": "text", "text": "Be concise."}],
        messages=[
            AnthropicMessage(role="user", content=[{"type": "text", "text": "Hi"}]),
            AnthropicMessage(role="assistant", content="Hello"),
        ],
    )

    messages = chat_messages_from_anthropic(request)

    assert [message.role for message in messages] == ["system", "user", "assistant"]
    assert [message.content for message in messages] == ["Be concise.", "Hi", "Hello"]


def test_anthropic_response_envelope_matches_suite_fields():
    result = CompletionResult(
        content="answer",
        model="local-chat",
        usage={"input_tokens": 7, "output_tokens": 3},
    )

    response = response_from_completion(result, request_model="requested-model")

    assert response.type == "message"
    assert response.role == "assistant"
    assert response.model == "local-chat"
    assert response.content == [{"type": "text", "text": "answer"}]
    assert response.stop_reason == "end_turn"
    assert response.usage == {
        "input_tokens": 7,
        "output_tokens": 3,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }


def test_anthropic_usage_defaults_missing_fields_to_zero():
    assert anthropic_usage({"output_tokens": 2}) == {
        "input_tokens": 0,
        "output_tokens": 2,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }


class _RecordingProvider:
    def __init__(self, content: str = "local answer"):
        self.content = content
        self.messages = []
        self.max_tokens = None
        self.temperature = None

    async def complete(self, messages, model, temperature=0.7, json_mode=False, max_tokens=None):
        self.messages = messages
        self.max_tokens = max_tokens
        self.temperature = temperature
        return CompletionResult(
            content=self.content,
            model=model,
            usage={"input_tokens": 4, "output_tokens": 2},
        )


class _FakeRetriever:
    def __init__(self):
        self.query = ""

    def retrieve_context(self, query):
        self.query = query
        return RetrievedContext(
            block="[1] Project :: spec.md #0\nretrieved context",
            sources=[{"project": "Project", "source": "spec.md", "ordinal": 0, "score": 0.1}],
            grounded=True,
        )


async def test_anthropic_messages_endpoint_uses_grounded_chat_path():
    provider = _RecordingProvider()
    retriever = _FakeRetriever()

    response = await handle_anthropic_messages(
        AnthropicMessagesRequest(
            model="requested-model",
            max_tokens=512,
            temperature=0.2,
            system="caller system",
            messages=[AnthropicMessage(role="user", content="What did we pay for kitchens?")],
        ),
        provider,
        ModelRouter(Settings()),
        retriever,
    )

    assert "What did we pay for kitchens?" in retriever.query
    system_message = next(message for message in provider.messages if message.role == "system")
    assert "retrieved context" in system_message.content
    assert "caller system" not in system_message.content
    assert provider.max_tokens == 512
    assert provider.temperature == 0.2
    assert response.content == [{"type": "text", "text": "local answer"}]
    assert response.usage["input_tokens"] == 4


async def test_anthropic_messages_endpoint_rejects_tools():
    with pytest.raises(HTTPException) as exc:
        await handle_anthropic_messages(
            AnthropicMessagesRequest(
                model="requested-model",
                max_tokens=512,
                tools=[{"name": "get_document_findings"}],
                messages=[AnthropicMessage(role="user", content="Hi")],
            ),
            _RecordingProvider(),
            ModelRouter(Settings()),
            _FakeRetriever(),
        )

    assert exc.value.status_code == 501
