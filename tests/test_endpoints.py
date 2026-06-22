"""Integration tests for endpoints. Requires Ollama running with configured models."""

import json
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from httpx import ASGITransport, AsyncClient

from joist_llm.config import Settings
from joist_llm.endpoints.chat import handle_chat
from joist_llm.endpoints.parse import handle_parse
from joist_llm.endpoints.query import handle_query
from joist_llm.endpoints.transform import handle_transform
from joist_llm.main import app
from joist_llm.rag.index import build_index
from joist_llm.rag.service import IndexUnavailableError, RetrievedContext, Retriever
from joist_llm.routing import ModelRouter
from joist_llm.schemas import (
    ChatRequest,
    CompletionResult,
    ParseRequest,
    QueryRequest,
    TransformRequest,
)
from tests.rag.stubs import StubEmbedder


class _RecordingProvider:
    """Captures the prompt and returns canned JSON — no network."""

    def __init__(self):
        self.last_prompt = ""
        self.last_max_tokens = "unset"

    async def complete(self, messages, model, temperature=0.7, json_mode=False, max_tokens=None):
        self.last_prompt = messages[0].content
        self.last_max_tokens = max_tokens
        return CompletionResult(content='{"answer": "ok"}', model=model)

    async def stream(self, messages, model, temperature=0.7):  # pragma: no cover
        yield "ok"


def _query_db(tmp_path: Path) -> Path:
    parsed = tmp_path / "rag_parsed"
    (parsed / "p").mkdir(parents=True)
    (parsed / "p" / "spec.md").write_text("structural steel joist deflection limits L/360")
    db = tmp_path / "construction.db"
    build_index(parsed, db, StubEmbedder())
    return db


async def test_query_injects_retrieved_context_and_sources(tmp_path):
    retriever = Retriever(_query_db(tmp_path), StubEmbedder(), top_k=1)
    provider = _RecordingProvider()
    resp = await handle_query(
        QueryRequest(question="joist deflection limits"),
        provider,
        ModelRouter(Settings()),
        retriever,
    )
    assert "structural steel joist deflection" in provider.last_prompt  # context reached prompt
    assert resp.grounded is True
    assert resp.sources and resp.sources[0]["project"] == "p"


async def test_query_passes_configured_max_tokens(tmp_path):
    # Regression: without an output cap, mlx_lm.server defaults to ~512 tokens and
    # truncates /query's structured JSON answer mid-string (HTTP 422).
    retriever = Retriever(_query_db(tmp_path), StubEmbedder(), top_k=1)
    provider = _RecordingProvider()
    await handle_query(
        QueryRequest(question="joist deflection limits"),
        provider,
        ModelRouter(Settings(max_output_tokens=4096)),
        retriever,
    )
    assert provider.last_max_tokens == 4096


async def test_parse_passes_configured_max_tokens():
    # Same MLX truncation risk as /query: structured JSON output must not be capped at ~512.
    provider = _RecordingProvider()
    await handle_parse(
        ParseRequest(text="some invoice text"),
        provider,
        ModelRouter(Settings(max_output_tokens=4096)),
    )
    assert provider.last_max_tokens == 4096


async def test_transform_passes_configured_max_tokens():
    provider = _RecordingProvider()
    await handle_transform(
        TransformRequest(text="raw", target_schema={"type": "object"}),
        provider,
        ModelRouter(Settings(max_output_tokens=4096)),
    )
    assert provider.last_max_tokens == 4096


async def test_query_missing_index_raises_index_unavailable(tmp_path):
    retriever = Retriever(tmp_path / "absent.db", StubEmbedder())
    with pytest.raises(IndexUnavailableError):
        await handle_query(
            QueryRequest(question="x"),
            _RecordingProvider(),
            ModelRouter(Settings()),
            retriever,
        )


@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


async def test_parse_returns_structured_json(client):
    resp = await client.post(
        "/parse",
        json={"text": "2x4x8 studs, 50 pcs @ $4.50 each\n1/2 inch drywall, 20 sheets @ $12.00"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "parsed" in data
    assert "model" in data
    assert isinstance(data["parsed"], dict)


async def test_query_returns_estimate(client):
    resp = await client.post(
        "/query",
        json={"question": "What does it cost to frame a 1200 sq ft garage in Denver?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "answer" in data
    assert isinstance(data["answer"], dict)
    assert "model" in data


async def test_chat_returns_sse_stream(client):
    resp = await client.post(
        "/chat",
        json={
            "messages": [{"role": "user", "content": "Say hello in one word"}],
            "stream": True,
        },
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    body = resp.text
    assert "data:" in body


async def test_chat_non_streaming(client):
    resp = await client.post(
        "/chat",
        json={
            "messages": [{"role": "user", "content": "Say hello in one word"}],
            "stream": False,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "content" in data
    assert "model" in data


async def test_transform_converts_text_to_json(client):
    resp = await client.post(
        "/transform",
        json={
            "text": "2x4 studs, 100 pieces at $5.00 each. 1/2 inch plywood, 30 sheets at $45.00.",
            "target_schema": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "quantity": {"type": "number"},
                                "unit_price": {"type": "number"},
                            },
                        },
                    }
                },
            },
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "transformed" in data
    assert isinstance(data["transformed"], dict)


class _RecordingChatProvider:
    def __init__(self):
        self.system = ""
        self.last_max_tokens = "unset"

    async def complete(self, messages, model, temperature=0.7, json_mode=False, max_tokens=None):
        self.system = next((m.content for m in messages if m.role == "system"), "")
        self.last_max_tokens = max_tokens
        return CompletionResult(content="answer", model=model)

    async def stream(self, messages, model, temperature=0.7, max_tokens=None):
        self.system = next((m.content for m in messages if m.role == "system"), "")
        self.last_max_tokens = max_tokens
        yield "answer"


async def test_chat_injects_retrieved_context_into_system_prompt(tmp_path):
    retriever = Retriever(_query_db(tmp_path), StubEmbedder(), top_k=1)
    provider = _RecordingChatProvider()
    result = await handle_chat(
        ChatRequest(
            messages=[{"role": "user", "content": "joist deflection limits"}],
            stream=False,
        ),
        provider,
        ModelRouter(Settings()),
        retriever,
    )
    assert "structural steel joist deflection" in provider.system  # grounding reached system msg
    assert result.grounded is True and result.sources


class _QueryRecordingRetriever:
    def __init__(self):
        self.query = ""

    def retrieve_context(self, question: str):
        self.query = question
        return RetrievedContext("", [], False)


async def test_chat_retrieval_query_includes_bounded_history():
    retriever = _QueryRecordingRetriever()
    await handle_chat(
        ChatRequest(
            messages=[
                {"role": "user", "content": "We are reviewing a kitchen remodel."},
                {"role": "assistant", "content": "I found prior bid notes."},
                {"role": "user", "content": "What did we usually pay for that?"},
            ],
            stream=False,
        ),
        _RecordingChatProvider(),
        ModelRouter(Settings()),
        retriever,
    )

    assert "kitchen remodel" in retriever.query
    assert "What did we usually pay for that?" in retriever.query
    assert "user:" in retriever.query
    assert len(retriever.query) < 1000


async def test_chat_passes_configured_max_tokens_non_streaming(tmp_path):
    retriever = Retriever(_query_db(tmp_path), StubEmbedder(), top_k=1)
    provider = _RecordingChatProvider()
    await handle_chat(
        ChatRequest(messages=[{"role": "user", "content": "hi"}], stream=False),
        provider,
        ModelRouter(Settings(max_output_tokens=4096)),
        retriever,
    )
    assert provider.last_max_tokens == 4096


async def test_chat_passes_configured_max_tokens_streaming(tmp_path):
    retriever = Retriever(_query_db(tmp_path), StubEmbedder(), top_k=1)
    provider = _RecordingChatProvider()
    response = await handle_chat(
        ChatRequest(messages=[{"role": "user", "content": "hi"}], stream=True),
        provider,
        ModelRouter(Settings(max_output_tokens=4096)),
        retriever,
    )
    # drain the stream so the generator actually calls provider.stream(...)
    async for _ in response.body_iterator:
        pass
    assert provider.last_max_tokens == 4096


async def test_chat_streaming_emits_token_then_sources_then_done(tmp_path):
    retriever = Retriever(_query_db(tmp_path), StubEmbedder(), top_k=1)
    provider = _RecordingChatProvider()
    response = await handle_chat(
        ChatRequest(
            messages=[{"role": "user", "content": "joist deflection limits"}],
            stream=True,
        ),
        provider,
        ModelRouter(Settings()),
        retriever,
    )
    assert isinstance(response, StreamingResponse)
    raw = [c.decode() if isinstance(c, bytes) else c async for c in response.body_iterator]
    token_events = [e for e in raw if '"token"' in e]
    sources_events = [e for e in raw if '"sources"' in e]
    assert token_events
    assert len(sources_events) == 1
    sources_data = json.loads(sources_events[0].removeprefix("data: ").strip())
    assert sources_data["sources"]
    assert sources_data["sources"][0]["project"] == "p"
    assert sources_data["grounded"] is True
    token_idx = max(raw.index(e) for e in token_events)
    sources_idx = raw.index(sources_events[0])
    done_idx = raw.index("data: [DONE]\n\n")
    assert token_idx < sources_idx < done_idx


async def test_chat_streaming_ungrounded_emits_empty_sources(tmp_path):
    retriever = Retriever(_query_db(tmp_path), StubEmbedder(), top_k=1)
    provider = _RecordingChatProvider()
    response = await handle_chat(
        ChatRequest(messages=[{"role": "assistant", "content": "hi"}], stream=True),
        provider,
        ModelRouter(Settings()),
        retriever,
    )
    raw = [c.decode() if isinstance(c, bytes) else c async for c in response.body_iterator]
    sources_events = [e for e in raw if '"sources"' in e]
    assert len(sources_events) == 1
    data = json.loads(sources_events[0].removeprefix("data: ").strip())
    assert data["sources"] == []
    assert data["grounded"] is False


class _FailingChatProvider:
    def __init__(self, failures: int = 1, content: str = "recovered"):
        self.failures = failures
        self.calls = 0
        self.content = content

    async def complete(self, messages, model, temperature=0.7, json_mode=False, max_tokens=None):
        self.calls += 1
        if self.calls <= self.failures:
            raise TimeoutError("local provider timeout")
        return CompletionResult(content=self.content, model=model)

    async def stream(self, messages, model, temperature=0.7, max_tokens=None):
        self.calls += 1
        if self.calls <= self.failures:
            raise TimeoutError("local provider timeout")
        yield self.content


class _EmptyThenRecoveredProvider(_FailingChatProvider):
    async def complete(self, messages, model, temperature=0.7, json_mode=False, max_tokens=None):
        self.calls += 1
        if self.calls == 1:
            return CompletionResult(content="", model=model)
        return CompletionResult(content=self.content, model=model)


async def test_chat_non_streaming_provider_failure_returns_503(tmp_path):
    retriever = Retriever(_query_db(tmp_path), StubEmbedder(), top_k=1)
    with pytest.raises(HTTPException) as exc:
        await handle_chat(
            ChatRequest(messages=[{"role": "user", "content": "hi"}], stream=False),
            _FailingChatProvider(failures=2),
            ModelRouter(Settings()),
            retriever,
        )

    assert exc.value.status_code == 503
    assert "local chat provider unavailable" in exc.value.detail
    assert "Traceback" not in exc.value.detail


async def test_chat_streaming_provider_failure_emits_error_event(tmp_path):
    retriever = Retriever(_query_db(tmp_path), StubEmbedder(), top_k=1)
    response = await handle_chat(
        ChatRequest(messages=[{"role": "user", "content": "hi"}], stream=True),
        _FailingChatProvider(failures=2),
        ModelRouter(Settings()),
        retriever,
    )

    raw = [c.decode() if isinstance(c, bytes) else c async for c in response.body_iterator]

    assert any('"error"' in event for event in raw)
    assert raw[-1] == "data: [DONE]\n\n"


async def test_chat_retries_empty_non_streaming_output_once(tmp_path):
    retriever = Retriever(_query_db(tmp_path), StubEmbedder(), top_k=1)
    provider = _EmptyThenRecoveredProvider()

    result = await handle_chat(
        ChatRequest(messages=[{"role": "user", "content": "hi"}], stream=False),
        provider,
        ModelRouter(Settings()),
        retriever,
    )

    assert result.content == "recovered"
    assert provider.calls == 2
