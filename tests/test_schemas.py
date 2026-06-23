import pytest

from joist_llm.schemas import (
    ChatMessage,
    ChatRequest,
    CompletionResult,
    ParseRequest,
    ParseResponse,
    QueryRequest,
    QueryResponse,
)


def test_chat_message_creation():
    msg = ChatMessage(role="user", content="hello")
    assert msg.role == "user"
    assert msg.content == "hello"


def test_chat_message_rejects_invalid_role():
    with pytest.raises(ValueError):
        ChatMessage(role="invalid", content="hello")


def test_chat_request_rejects_placeholder_model():
    with pytest.raises(ValueError, match="real model id"):
        ChatRequest(
            messages=[ChatMessage(role="user", content="hello")],
            model="string",
        )


def test_chat_request_strips_model_override():
    req = ChatRequest(
        messages=[ChatMessage(role="user", content="hello")],
        model="  mlx-community/Qwen3.6-35B-A3B-4bit  ",
    )

    assert req.model == "mlx-community/Qwen3.6-35B-A3B-4bit"


def test_completion_result_serialization():
    result = CompletionResult(
        content='{"key": "value"}',
        model="qwen2.5:7b",
        usage={"prompt_tokens": 10, "completion_tokens": 20},
    )
    data = result.model_dump()
    assert data["model"] == "qwen2.5:7b"
    assert data["usage"]["prompt_tokens"] == 10


def test_parse_request_with_text():
    req = ParseRequest(text="some invoice text", output_schema={"type": "object"})
    assert req.text == "some invoice text"
    assert req.file_path is None


def test_parse_response_with_parsed_data():
    resp = ParseResponse(
        parsed={"vendor": "ABC Supply", "total": 1234.56},
        raw_response="...",
        model="qwen2.5:32b",
    )
    assert resp.parsed["vendor"] == "ABC Supply"


def test_query_request_defaults():
    req = QueryRequest(question="Estimate framing for 2400 sqft")
    assert req.context == {}


def test_query_response_round_trip():
    resp = QueryResponse(
        answer={"cost": 28000},
        raw_response="...",
        model="qwen2.5:7b",
    )
    assert resp.answer["cost"] == 28000


def test_query_response_provenance_defaults():
    r = QueryResponse(answer={"answer": "x"}, raw_response="{}", model="m")
    assert r.sources == []
    assert r.grounded is True
    r2 = QueryResponse(
        answer={}, raw_response="{}", model="m", sources=[{"project": "p"}], grounded=False
    )
    assert r2.sources == [{"project": "p"}]
    assert r2.grounded is False


def test_completion_result_provenance_defaults():
    r = CompletionResult(content="hi", model="m")
    assert r.sources == []
    assert r.grounded is True
