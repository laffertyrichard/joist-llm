# RAG-Grounded Joist Chat Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Connect the built RAG index (`construction.db`) to the FastAPI service so corpus knowledge reaches the model — grounding `/query` (Stage 1) and growing a takeover-ready grounded `/chat` on Qwen3.6 via MLX (Stage 2).

**Architecture:** One shared retrieval helper (`rag/service.py`) loads the embedder + DB once and returns formatted context with provenance. `/query` and `/chat` both inject that context before calling the LLM provider. Stage 1 ships against the default provider; Stage 2 points the provider at a local Qwen3.6-35B-A3B MLX server (OpenAI-compatible) with thinking disabled.

**Tech Stack:** Python 3.11+, FastAPI, Pydantic v2, pydantic-settings, sqlite-vec, sentence-transformers (`BAAI/bge-small-en-v1.5`), MLX (`mlx-community/Qwen3.6-35B-A3B-4bit`), pytest.

**Spec:** `docs/superpowers/specs/2026-06-03-rag-grounded-joist-chat-design.md`

---

## File Structure

| File | Responsibility | Stage |
|------|----------------|-------|
| `src/joist_llm/rag/service.py` (create) | `Retriever`, `RetrievedContext`, `IndexUnavailableError`, `format_context` — the shared retrieval seam | 1 |
| `src/joist_llm/config.py` (modify) | Add `rag_db_path`, `rag_top_k`, `rag_embed_model`, `mlx_base_url`; add `"mlx"` provider literal | 1/2 |
| `src/joist_llm/main.py` (modify) | Add cached `get_retriever()`; pass retriever into `/query` and `/chat` | 1/2 |
| `src/joist_llm/schemas.py` (modify) | `QueryResponse.sources/grounded`; `CompletionResult.sources/grounded` | 1/2 |
| `src/joist_llm/prompts/nl_query.txt` (modify) | Add `{retrieved}` slot | 1 |
| `src/joist_llm/endpoints/query.py` (modify) | Inject retrieved context; map `IndexUnavailableError` → 503 | 1 |
| `src/joist_llm/providers/openai.py` (modify) | Optional `extra_body` forwarded to both create calls (thinking-off) | 2 |
| `src/joist_llm/routing.py` (modify) | `"mlx"` branch in `build_provider` | 2 |
| `src/joist_llm/endpoints/chat.py` (modify) | Inject retrieved context into system prompt; sources in response/stream | 2 |
| `scripts/mlx_servers.sh` (modify) | Add Qwen3.6 chat server launch (guarded by memory budget) | 2 |
| `tests/rag/test_service.py` (create) | Unit + fixture-DB integration for the helper | 1 |
| `tests/test_endpoints.py` (modify) | Grounded `/query` + `/chat` handler tests | 1/2 |
| `tests/test_providers.py` (modify) | `extra_body` forwarding | 2 |

**Reuse (do not reinvent):** `tests/rag/stubs.py::StubEmbedder` (deterministic, `dim=16`), `joist_llm.rag.index.{build_index,retrieve}`, `joist_llm.rag.embed.{Embedder,SentenceTransformerEmbedder}`.

---

# STAGE 1 — Retrieval MVP into `/query` (independently shippable; no MLX required)

### Task 1: `format_context` — render hits into a promptable block

**Files:**
- Create: `src/joist_llm/rag/service.py`
- Test: `tests/rag/test_service.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/rag/test_service.py
from joist_llm.rag.service import format_context


def test_format_context_labels_each_hit_with_provenance():
    hits = [
        {"project": "2599R_b", "source_path": "/x/spec.md", "ordinal": 0,
         "text": "install new roof framing", "score": 0.1},
        {"project": "2513R_a", "source_path": "/y/proposal.md", "ordinal": 3,
         "text": "demolition of kitchen tile", "score": 0.4},
    ]
    block = format_context(hits)
    assert "[1]" in block and "[2]" in block
    assert "2599R_b" in block and "spec.md" in block
    assert "install new roof framing" in block


def test_format_context_empty_is_empty_string():
    assert format_context([]) == ""
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/rag/test_service.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'joist_llm.rag.service'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/joist_llm/rag/service.py
"""Shared retrieval seam: load embedder + index once, return grounded context.

Both /query and /chat depend on this so corpus knowledge reaches the model from
one place. See docs/superpowers/specs/2026-06-03-rag-grounded-joist-chat-design.md.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from joist_llm.rag.embed import Embedder
from joist_llm.rag.index import retrieve


class IndexUnavailableError(RuntimeError):
    """Raised when the RAG index has not been built (rag_* tables absent)."""


@dataclass
class RetrievedContext:
    block: str
    sources: list[dict]
    grounded: bool


def format_context(hits: list[dict]) -> str:
    """Render retrieved chunks into a labelled, promptable block. Deterministic."""
    if not hits:
        return ""
    parts = []
    for i, h in enumerate(hits, 1):
        label = f"[{i}] {h['project']} :: {Path(h['source_path']).name} #{h['ordinal']}"
        parts.append(f"{label}\n{h['text']}")
    return "\n\n".join(parts)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/rag/test_service.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add src/joist_llm/rag/service.py tests/rag/test_service.py
git commit -m "feat(rag): format_context renders retrieval hits with provenance"
```

---

### Task 2: `Retriever.retrieve_context` over a fixture DB

**Files:**
- Modify: `src/joist_llm/rag/service.py`
- Test: `tests/rag/test_service.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/rag/test_service.py  (append)
from pathlib import Path

import pytest

from joist_llm.rag.index import build_index
from joist_llm.rag.service import IndexUnavailableError, Retriever
from tests.rag.stubs import StubEmbedder


def _fixture_db(tmp_path: Path) -> Path:
    parsed = tmp_path / "rag_parsed"
    (parsed / "2599R_b").mkdir(parents=True)
    (parsed / "2599R_b" / "spec.md").write_text("install new roof framing and trusses")
    (parsed / "2513R_a").mkdir(parents=True)
    (parsed / "2513R_a" / "proposal.md").write_text("demolition of the existing kitchen tile")
    db = tmp_path / "construction.db"
    build_index(parsed, db, StubEmbedder())
    return db


def test_retrieve_context_returns_grounded_block_and_sources(tmp_path):
    db = _fixture_db(tmp_path)
    r = Retriever(db, StubEmbedder(), top_k=1)
    ctx = r.retrieve_context("roof framing and trusses")
    assert ctx.grounded is True
    assert "roof framing" in ctx.block
    assert len(ctx.sources) == 1
    assert ctx.sources[0]["project"] == "2599R_b"
    assert "score" in ctx.sources[0]


def test_retrieve_context_missing_index_raises_index_unavailable(tmp_path):
    empty = tmp_path / "no_index.db"  # file does not exist -> no rag_* tables
    r = Retriever(empty, StubEmbedder())
    with pytest.raises(IndexUnavailableError):
        r.retrieve_context("anything")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/rag/test_service.py -k retrieve_context -v`
Expected: FAIL with `ImportError: cannot import name 'Retriever'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/joist_llm/rag/service.py  (append)
class Retriever:
    """Holds the embedder + index path; retrieves grounded context per query.

    Construct once and reuse — the embedder is expensive to build. Endpoints get
    the shared instance via joist_llm.main.get_retriever().
    """

    def __init__(self, db_path: Path, embedder: Embedder, top_k: int = 5) -> None:
        self._db = Path(db_path)
        self._embedder = embedder
        self._k = top_k

    def retrieve_context(self, question: str, k: int | None = None) -> RetrievedContext:
        if not self._db.exists():
            raise IndexUnavailableError(f"RAG index not found at {self._db}")
        try:
            hits = retrieve(self._db, question, self._embedder, k or self._k)
        except sqlite3.OperationalError as e:  # rag_* tables absent
            raise IndexUnavailableError(str(e)) from e
        sources = [
            {"project": h["project"], "source": h["source_path"],
             "ordinal": h["ordinal"], "score": h["score"]}
            for h in hits
        ]
        return RetrievedContext(
            block=format_context(hits), sources=sources, grounded=bool(hits)
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/rag/test_service.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/joist_llm/rag/service.py tests/rag/test_service.py
git commit -m "feat(rag): Retriever.retrieve_context with IndexUnavailable handling"
```

---

### Task 3: Config fields + cached `get_retriever()`

**Files:**
- Modify: `src/joist_llm/config.py`
- Modify: `src/joist_llm/main.py`
- Test: `tests/test_routing.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_routing.py  (append)
from joist_llm.config import Settings


def test_settings_has_rag_defaults():
    s = Settings()
    assert s.rag_db_path == "training-data/_derived/construction.db"
    assert s.rag_top_k == 5
    assert s.rag_embed_model == "BAAI/bge-small-en-v1.5"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_routing.py::test_settings_has_rag_defaults -v`
Expected: FAIL with `AttributeError: 'Settings' object has no attribute 'rag_db_path'`

- [ ] **Step 3: Write minimal implementation**

In `src/joist_llm/config.py`, add inside `Settings` (after the `vision_model` line, before `# Inference defaults`):

```python
    # RAG retrieval
    rag_db_path: str = "training-data/_derived/construction.db"
    rag_top_k: int = 5
    rag_embed_model: str = "BAAI/bge-small-en-v1.5"

    # Local MLX (Stage 2): OpenAI-compatible Qwen3.6 server
    mlx_base_url: str = "http://127.0.0.1:7004/v1"
```

Also change the provider literal on the `provider:` line to include `"mlx"`:

```python
    provider: Literal["ollama", "openai", "anthropic", "zai", "mlx"] = "ollama"
```

In `src/joist_llm/main.py`, add the import and a cached factory. Add to imports:

```python
from pathlib import Path

from joist_llm.rag.embed import SentenceTransformerEmbedder
from joist_llm.rag.service import Retriever
```

Add after `get_router()`:

```python
@lru_cache
def get_retriever() -> Retriever:
    s = get_settings()
    return Retriever(
        Path(s.rag_db_path),
        SentenceTransformerEmbedder(s.rag_embed_model),
        s.rag_top_k,
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_routing.py::test_settings_has_rag_defaults -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/joist_llm/config.py src/joist_llm/main.py tests/test_routing.py
git commit -m "feat(config): RAG + MLX settings and cached get_retriever()"
```

---

### Task 4: Extend `QueryResponse` with provenance

**Files:**
- Modify: `src/joist_llm/schemas.py:54-57`
- Test: `tests/test_schemas.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_schemas.py  (append)
from joist_llm.schemas import QueryResponse


def test_query_response_provenance_defaults():
    r = QueryResponse(answer={"answer": "x"}, raw_response="{}", model="m")
    assert r.sources == []
    assert r.grounded is True
    r2 = QueryResponse(answer={}, raw_response="{}", model="m",
                       sources=[{"project": "p"}], grounded=False)
    assert r2.sources == [{"project": "p"}] and r2.grounded is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_schemas.py::test_query_response_provenance_defaults -v`
Expected: FAIL with `TypeError`/validation error (unexpected keyword `sources`)

- [ ] **Step 3: Write minimal implementation**

In `src/joist_llm/schemas.py`, replace the `QueryResponse` class body:

```python
class QueryResponse(BaseModel):
    answer: dict[str, Any]
    raw_response: str
    model: str
    sources: list[dict[str, Any]] = []
    grounded: bool = True
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_schemas.py::test_query_response_provenance_defaults -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/joist_llm/schemas.py tests/test_schemas.py
git commit -m "feat(schemas): add sources/grounded provenance to QueryResponse"
```

---

### Task 5: Wire retrieval into `/query`

**Files:**
- Modify: `src/joist_llm/prompts/nl_query.txt`
- Modify: `src/joist_llm/endpoints/query.py`
- Modify: `src/joist_llm/main.py` (route passes retriever)
- Test: `tests/test_endpoints.py`

- [ ] **Step 1: Write the failing test** (deterministic — real retrieval, stubbed LLM)

```python
# tests/test_endpoints.py  (append)
import json as _json
from pathlib import Path

import pytest
from fastapi import HTTPException

from joist_llm.config import Settings
from joist_llm.endpoints.query import handle_query
from joist_llm.rag.index import build_index
from joist_llm.rag.service import Retriever
from joist_llm.routing import ModelRouter
from joist_llm.schemas import CompletionResult, QueryRequest
from tests.rag.stubs import StubEmbedder


class _RecordingProvider:
    """Captures the prompt and returns canned JSON — no network."""

    def __init__(self):
        self.last_prompt = ""

    async def complete(self, messages, model, temperature=0.7, json_mode=False):
        self.last_prompt = messages[0].content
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
        provider, ModelRouter(Settings()), retriever,
    )
    assert "structural steel joist deflection" in provider.last_prompt  # context reached prompt
    assert resp.grounded is True
    assert resp.sources and resp.sources[0]["project"] == "p"


async def test_query_missing_index_returns_503(tmp_path):
    retriever = Retriever(tmp_path / "absent.db", StubEmbedder())
    with pytest.raises(HTTPException) as ei:
        await handle_query(
            QueryRequest(question="x"), _RecordingProvider(),
            ModelRouter(Settings()), retriever,
        )
    assert ei.value.status_code == 503
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_endpoints.py -k "injects_retrieved or missing_index" -v`
Expected: FAIL — `handle_query()` takes 3 positional args but 4 were given.

- [ ] **Step 3: Write minimal implementation**

In `src/joist_llm/prompts/nl_query.txt`, insert after the `Additional context: {context}` line:

```
Additional context: {context}

Retrieved reference material from past proposals and specs:
{retrieved}
```

Replace `src/joist_llm/endpoints/query.py` entirely:

```python
from __future__ import annotations

import json

from fastapi import HTTPException

from joist_llm.endpoints import parse_json_response
from joist_llm.prompts import render_prompt
from joist_llm.providers.base import LLMProvider
from joist_llm.rag.service import IndexUnavailableError, Retriever
from joist_llm.routing import ModelRouter
from joist_llm.schemas import ChatMessage, QueryRequest, QueryResponse


async def handle_query(
    request: QueryRequest,
    provider: LLMProvider,
    model_router: ModelRouter,
    retriever: Retriever,
) -> QueryResponse:
    try:
        ctx = retriever.retrieve_context(request.question)
    except IndexUnavailableError as e:
        raise HTTPException(status_code=503, detail=f"RAG index unavailable: {e}")

    context_str = json.dumps(request.context) if request.context else "None provided"
    prompt = render_prompt(
        "nl_query",
        question=request.question,
        context=context_str,
        retrieved=ctx.block or "None found",
    )
    model = model_router.model_for_task("query")

    result = await provider.complete(
        messages=[ChatMessage(role="user", content=prompt)],
        model=model,
        temperature=0.1,
        json_mode=True,
    )

    try:
        answer = parse_json_response(result.content)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=422, detail=f"Model returned invalid JSON: {e}")

    return QueryResponse(
        answer=answer,
        raw_response=result.content,
        model=model,
        sources=ctx.sources,
        grounded=ctx.grounded,
    )
```

In `src/joist_llm/main.py`, update the route to pass the retriever:

```python
@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    return await handle_query(request, get_provider(), get_router(), get_retriever())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_endpoints.py -k "injects_retrieved or missing_index" -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Run the full fast suite + lint**

Run: `pytest -m "not slow" -q && ruff check src tests`
Expected: all pass, no lint errors. (The pre-existing live-Ollama `test_query_returns_estimate` needs Ollama + a built index; it is not part of `-m "not slow"` gating — if it errors on a missing index, that is expected without the DB and is covered by the new deterministic tests.)

- [ ] **Step 6: Commit**

```bash
git add src/joist_llm/endpoints/query.py src/joist_llm/main.py \
        src/joist_llm/prompts/nl_query.txt tests/test_endpoints.py
git commit -m "feat(query): ground /query in RAG retrieval with provenance + 503 on missing index"
```

**STAGE 1 COMPLETE — `/query` is now RAG-grounded and independently shippable.**

---

# STAGE 2 — Qwen3.6 on MLX + grounded `/chat`

### Task 6: `extra_body` passthrough on `OpenAIProvider` (thinking-off)

**Files:**
- Modify: `src/joist_llm/providers/openai.py`
- Test: `tests/test_providers.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_providers.py  (append)
from joist_llm.providers.openai import OpenAIProvider
from joist_llm.schemas import ChatMessage


class _FakeCompletions:
    def __init__(self): self.kwargs = None
    async def create(self, **kwargs):
        self.kwargs = kwargs
        class _Msg: content = "{}"
        class _Choice: message = _Msg()
        class _Resp:
            choices = [_Choice()]; usage = None
        return _Resp()


class _FakeClient:
    def __init__(self): self.chat = type("C", (), {"completions": _FakeCompletions()})()


async def test_complete_forwards_extra_body():
    p = OpenAIProvider(base_url="http://x/v1",
                       extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    fake = _FakeClient()
    p._client = fake  # bypass real network client
    await p.complete([ChatMessage(role="user", content="hi")], model="qwen")
    assert fake.chat.completions.kwargs["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_providers.py::test_complete_forwards_extra_body -v`
Expected: FAIL — `OpenAIProvider.__init__` got an unexpected keyword argument `extra_body`.

- [ ] **Step 3: Write minimal implementation**

In `src/joist_llm/providers/openai.py`, add the field and forward it. Change the dataclass header:

```python
@dataclass
class OpenAIProvider:
    """LLM provider backed by the OpenAI API (or any OpenAI-compatible server)."""

    api_key: str = ""
    base_url: str = ""
    extra_body: dict = field(default_factory=dict)
    _client: AsyncOpenAI = field(init=False, repr=False)
```

In `complete`, after building `kwargs` and before the `create` call, add:

```python
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
```

In `stream`, replace the `create` call with one that includes `extra_body`:

```python
        resp = await self._client.chat.completions.create(
            model=model,
            messages=[m.model_dump() for m in messages],
            temperature=temperature,
            stream=True,
            **({"extra_body": self.extra_body} if self.extra_body else {}),
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_providers.py::test_complete_forwards_extra_body -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/joist_llm/providers/openai.py tests/test_providers.py
git commit -m "feat(providers): OpenAIProvider extra_body passthrough (Qwen3 thinking-off)"
```

---

### Task 7: `mlx` provider branch in `build_provider`

**Files:**
- Modify: `src/joist_llm/routing.py`
- Test: `tests/test_routing.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_routing.py  (append)
from joist_llm.providers.openai import OpenAIProvider
from joist_llm.routing import build_provider


def test_build_provider_mlx_disables_thinking():
    s = Settings(provider="mlx", mlx_base_url="http://127.0.0.1:7004/v1")
    p = build_provider(s)
    assert isinstance(p, OpenAIProvider)
    assert p.base_url == "http://127.0.0.1:7004/v1"
    assert p.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_routing.py::test_build_provider_mlx_disables_thinking -v`
Expected: FAIL — `ValueError: Unknown provider: mlx`

- [ ] **Step 3: Write minimal implementation**

In `src/joist_llm/routing.py::build_provider`, add before the final `raise`:

```python
    if settings.provider == "mlx":
        return OpenAIProvider(
            api_key="not-needed",
            base_url=settings.mlx_base_url,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_routing.py::test_build_provider_mlx_disables_thinking -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/joist_llm/routing.py tests/test_routing.py
git commit -m "feat(routing): mlx provider branch (OpenAI-compatible, thinking-off)"
```

---

### Task 8: Extend `CompletionResult` with provenance

**Files:**
- Modify: `src/joist_llm/schemas.py:20-23`
- Test: `tests/test_schemas.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_schemas.py  (append)
from joist_llm.schemas import CompletionResult


def test_completion_result_provenance_defaults():
    r = CompletionResult(content="hi", model="m")
    assert r.sources == [] and r.grounded is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_schemas.py::test_completion_result_provenance_defaults -v`
Expected: FAIL — `AttributeError: 'CompletionResult' object has no attribute 'sources'`

- [ ] **Step 3: Write minimal implementation**

In `src/joist_llm/schemas.py`, replace `CompletionResult`:

```python
class CompletionResult(BaseModel):
    content: str
    model: str
    usage: dict[str, int] = {}
    sources: list[dict[str, Any]] = []
    grounded: bool = True
```

Confirm `Any` is imported at the top of `schemas.py` (it is — used by `QueryRequest`/`QueryResponse`).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_schemas.py::test_completion_result_provenance_defaults -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/joist_llm/schemas.py tests/test_schemas.py
git commit -m "feat(schemas): add sources/grounded provenance to CompletionResult"
```

---

### Task 9: Ground `/chat` (system-prompt injection + provenance)

**Files:**
- Modify: `src/joist_llm/endpoints/chat.py`
- Modify: `src/joist_llm/main.py` (route passes retriever)
- Test: `tests/test_endpoints.py`

- [ ] **Step 1: Write the failing test** (deterministic — real retrieval, stub provider)

```python
# tests/test_endpoints.py  (append)
from joist_llm.endpoints.chat import handle_chat
from joist_llm.schemas import ChatRequest


class _RecordingChatProvider:
    def __init__(self): self.system = ""
    async def complete(self, messages, model, temperature=0.7, json_mode=False):
        self.system = next((m.content for m in messages if m.role == "system"), "")
        return CompletionResult(content="answer", model=model)
    async def stream(self, messages, model, temperature=0.7):  # pragma: no cover
        self.system = next((m.content for m in messages if m.role == "system"), "")
        yield "answer"


async def test_chat_injects_retrieved_context_into_system_prompt(tmp_path):
    retriever = Retriever(_query_db(tmp_path), StubEmbedder(), top_k=1)
    provider = _RecordingChatProvider()
    result = await handle_chat(
        ChatRequest(messages=[{"role": "user", "content": "joist deflection limits"}],
                    stream=False),
        provider, ModelRouter(Settings()), retriever,
    )
    assert "structural steel joist deflection" in provider.system  # grounding reached system msg
    assert result.grounded is True and result.sources
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_endpoints.py::test_chat_injects_retrieved_context_into_system_prompt -v`
Expected: FAIL — `handle_chat()` takes 3 positional args but 4 were given.

- [ ] **Step 3: Write minimal implementation**

Replace `src/joist_llm/endpoints/chat.py` entirely:

```python
from __future__ import annotations

import json

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from joist_llm.prompts import load_prompt
from joist_llm.providers.base import LLMProvider
from joist_llm.rag.service import IndexUnavailableError, RetrievedContext, Retriever
from joist_llm.routing import ModelRouter
from joist_llm.schemas import ChatMessage, ChatRequest, CompletionResult


def _grounded_system_prompt(ctx: RetrievedContext) -> str:
    base = load_prompt("chat_system")
    if not ctx.grounded:
        return base
    return (
        f"{base}\n\nRetrieved reference material from past proposals and specs "
        f"(cite when used):\n{ctx.block}"
    )


async def _stream_events(provider, messages, model, temperature, sources):
    async for token in provider.stream(messages=messages, model=model, temperature=temperature):
        yield f"data: {json.dumps({'token': token})}\n\n"
    yield f"data: {json.dumps({'sources': sources})}\n\n"
    yield "data: [DONE]\n\n"


async def handle_chat(
    request: ChatRequest,
    provider: LLMProvider,
    model_router: ModelRouter,
    retriever: Retriever,
) -> StreamingResponse | CompletionResult:
    model = request.model or model_router.model_for_task("chat")

    last_user = next(
        (m.content for m in reversed(request.messages) if m.role == "user"), ""
    )
    try:
        ctx = retriever.retrieve_context(last_user) if last_user else RetrievedContext("", [], False)
    except IndexUnavailableError as e:
        raise HTTPException(status_code=503, detail=f"RAG index unavailable: {e}")

    messages = list(request.messages)
    messages = [m for m in messages if m.role != "system"]
    messages.insert(0, ChatMessage(role="system", content=_grounded_system_prompt(ctx)))

    if request.stream:
        return StreamingResponse(
            _stream_events(provider, messages, model, request.temperature, ctx.sources),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    result = await provider.complete(
        messages=messages, model=model, temperature=request.temperature
    )
    result.sources = ctx.sources
    result.grounded = ctx.grounded
    return result
```

In `src/joist_llm/main.py`, update the chat route:

```python
@app.post("/chat", response_model=None)
async def chat(request: ChatRequest) -> CompletionResult | StreamingResponse:
    return await handle_chat(request, get_provider(), get_router(), get_retriever())
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_endpoints.py::test_chat_injects_retrieved_context_into_system_prompt -v`
Expected: PASS

- [ ] **Step 5: Run full fast suite + lint**

Run: `pytest -m "not slow" -q && ruff check src tests`
Expected: all pass, no lint errors.

- [ ] **Step 6: Commit**

```bash
git add src/joist_llm/endpoints/chat.py src/joist_llm/main.py tests/test_endpoints.py
git commit -m "feat(chat): ground /chat in RAG retrieval; provenance in response + SSE"
```

---

### Task 10: Launch the Qwen3.6 chat server (manual, memory-budget-aware)

**Files:**
- Modify: `scripts/mlx_servers.sh`

> No automated test — this is infra. The spec's §8 memory constraint is binding:
> Kimi-48B (26G) + Qwen3-2507 (16G) ≈ 42G already warm; adding Qwen3.6-35B-A3B
> (~19G) → ~61G → OOM risk. Run the chat server via a **separate profile**, not
> additively alongside both opencode executors.

- [ ] **Step 1: Add a guarded chat-server launch**

In `scripts/mlx_servers.sh`, after the existing `start planner-fast ...` line, add:

```bash
# Chat brain for the RAG-grounded /chat endpoint (joist-llm).
# MEMORY: only safe to run alongside ONE other server (≈42G ceiling for two).
# Enable explicitly: MLX_START_CHAT=1 scripts/mlx_servers.sh
if [[ "${MLX_START_CHAT:-0}" == "1" ]]; then
  start chat mlx-community/Qwen3.6-35B-A3B-4bit 7004
fi
```

- [ ] **Step 2: Bring up the chat server alone (or with at most one executor)**

Run: `MLX_START_CHAT=1 scripts/mlx_servers.sh`
Then health-check (weights take 30–60s):
Run: `curl -s http://127.0.0.1:7004/v1/models | jq .`
Expected: JSON listing `mlx-community/Qwen3.6-35B-A3B-4bit`.

- [ ] **Step 3: Verify thinking is disabled end-to-end (the §4.4 landmine)**

Run:
```bash
JOIST_LLM_PROVIDER=mlx JOIST_LLM_SMALL_MODEL=mlx-community/Qwen3.6-35B-A3B-4bit \
  uvicorn joist_llm.main:app --port 8100 &
sleep 2
curl -s -X POST http://127.0.0.1:8100/chat \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is a typical cost per LF for luxury rift white oak cabinets?"}],"stream":false}' | jq '{content, grounded, sources}'
```
Expected: non-empty `content` (NOT empty — empty means thinking still on; confirm `extra_body` from Task 6/7 is reaching MLX), `grounded: true`, and a populated `sources` array.

- [ ] **Step 4: Commit**

```bash
git add scripts/mlx_servers.sh
git commit -m "feat(mlx): opt-in Qwen3.6-35B-A3B chat server on 7004 (memory-guarded)"
```

**STAGE 2 COMPLETE — `/chat` is RAG-grounded on local Qwen3.6, takeover-ready.**

---

## Out of scope (documented follow-ups, do NOT build here)

- Suite-side cutover (`ClaudeClient` `base_url` / `LLMAdapter` migration) — spec §10.
- Anthropic-Messages-compatible facade for the config-only cutover path — spec §10.
- Reconciling joist-llm RAG with the suite's `_chat_helpers` retrieval — spec §2.
- The local-OCR / document-parsing benchmark — separate seed
  (`docs/superpowers/specs/2026-06-03-local-ocr-document-parsing-SEED.md`).
- History condensation for the `/chat` retrieval query (currently last user turn only) — spec §11.
- **DRY `IndexUnavailableError → 503`** (deferred from Task 9 code review): both `handle_query` and `handle_chat` wrap retrieval in an identical `try/except IndexUnavailableError → HTTPException(503)`. The idiomatic fix is a single `@app.exception_handler(IndexUnavailableError)` in `main.py`. Deferred because the deterministic 503 tests call the handlers directly (not via the ASGI app), so this refactor also requires moving routes to `Depends`-based DI for `get_retriever`/`get_provider`/`get_router` to keep the 503 path deterministically testable (otherwise `get_retriever()` builds a real embedder + hits the real index). Acceptable duplication at 2 sites; do this deliberately before a 3rd endpoint copies it.
- **`max_tokens` not threaded into the provider → `/query` truncates on MLX** (surfaced by live end-to-end testing): `OpenAIProvider.complete`/`stream` never pass `max_tokens`, so `mlx_lm.server` applies its low default (~512 tokens). `/chat` survives (free-form text just stops early), but `/query` asks for a structured JSON answer (`answer`/`line_items`/`assumptions`/`confidence`), and a non-trivial estimate exceeds ~512 tokens → the JSON is truncated mid-string → `parse_json_response` raises → **HTTP 422** ("Unterminated string"). Confirmed live: `/chat` returned 1620 chars grounded in 5 real projects; `/query` 422'd on a tile-cost question. Direct MLX test confirmed `response_format: json_object` itself works (HTTP 200), so the root cause is purely the missing output cap. Fix: thread `max_tokens` from `Settings`/the per-task limit into `complete`/`stream` (config already documents 8192 output ceilings). Small change but needs its own TDD + provider test; out of scope for the RAG-wiring branch. **`/query` on the `mlx` provider is effectively unusable for real estimates until this lands; `/chat` on `mlx` and `/query` on `ollama` are unaffected.**
- **Provider-failure → structured 502/503** (spec §7, surfaced by the final whole-implementation review): there is currently no handling around `provider.complete`/`provider.stream`, so an MLX/Ollama connection failure or Qwen3.6 cold-start zero-output surfaces as an unhandled 500 (and in streaming mode the status can't change — 200 headers are already sent before the provider is called). Spec §7 calls for a structured 502/503 plus a wall-clock ceiling + one retry for the documented Qwen3.6 cold-start flakiness. Accepted soft edge for an internal tool; implement alongside the exception-handler refactor above.

---

## Self-Review

**Spec coverage:** retrieval helper (Tasks 1–2) ✓ · `/query` MVP grounding + provenance (Tasks 4–5) ✓ · grounded `/chat` (Tasks 8–9) ✓ · Qwen3.6 MoE serving + thinking-off (Tasks 6,7,10) ✓ · IndexUnavailable→503 (Tasks 2,5,9) ✓ · zero-hit `grounded:false` (Task 2 + 9) ✓ · config (Task 3) ✓ · memory-budget §8 (Task 10 guard) ✓ · integration §10 / OCR seed → Out of scope ✓. No uncovered spec section.

**Placeholder scan:** every code step shows full code; no TBD/TODO; commands have expected output. Clear.

**Type consistency:** `Retriever(db_path, embedder, top_k)`, `RetrievedContext(block, sources, grounded)`, `retrieve_context(question, k=None)`, `IndexUnavailableError`, `format_context(hits)`, `handle_query(req, provider, router, retriever)`, `handle_chat(req, provider, router, retriever)`, `OpenAIProvider(..., extra_body)`, `QueryResponse.sources/grounded`, `CompletionResult.sources/grounded` — all names match across tasks.
