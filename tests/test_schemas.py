from joist_llm.schemas import (
    ChatMessage,
    ChatRequest,
    CompletionResult,
    ParseRequest,
    ParseResponse,
    QueryRequest,
    QueryResponse,
    TransformRequest,
    TransformResponse,
)


def test_chat_message_creation():
    msg = ChatMessage(role="user", content="hello")
    assert msg.role == "user"
    assert msg.content == "hello"


def test_chat_message_rejects_invalid_role():
    import pytest

    with pytest.raises(ValueError):
        ChatMessage(role="invalid", content="hello")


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
