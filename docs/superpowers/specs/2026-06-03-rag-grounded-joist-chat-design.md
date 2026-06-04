# RAG-Grounded Joist Chat — Design

**Date:** 2026-06-03
**Status:** Approved for planning
**North star:** This service eventually becomes the backend for the Mccully Construction Suite's soft-bid chat (`web-application/src/routes/soft_bid_chat.py`), replacing the cloud Claude call with a local, RAG-grounded Qwen3.6 model.

---

## 1. Problem

`joist-llm` has two finished-but-disconnected halves:

- A **RAG index** — `training-data/_derived/construction.db` (125 MB, 2,696 parsed proposal/spec docs, `BAAI/bge-small-en-v1.5` embeddings) with a working `retrieve(db, query, embedder, k)` function (`src/joist_llm/rag/index.py:72`).
- A **FastAPI service** whose `/query` endpoint renders a prompt and calls the LLM **without ever touching the index** (`src/joist_llm/endpoints/query.py:19-28`).

So the knowledge we built does not reach the model. This design wires retrieval into the service and grows a chat endpoint shaped for the eventual takeover of the suite's soft-bid chat.

## 2. Goals / Non-Goals

**Goals**
- A single, reusable **retrieval helper** that loads the embedder + DB once and returns grounded context.
- **MVP:** `/query` answers are grounded in retrieved corpus chunks (the literal ask).
- **Takeover target:** a grounded `/chat` endpoint backed by the Qwen3.6 MoE on MLX, shaped so the suite can adopt it with minimal change.
- Honest, documented cutover path — no pretense that it's a one-line flip.

**Non-Goals (explicit)**
- **No writes to `mccully-construction-suite`.** This plan changes only `joist-llm`. Suite cutover is a documented follow-up.
- **Does not replace the suite's existing `_chat_helpers` retrieval** (trade estimates, historical reference). joist-llm's corpus RAG **augments** that; reconciling the two is deferred.
- No fine-tuning. The "joist llm" is a stock Qwen3.6 model grounded by RAG.
- No streaming in the MVP (added with `/chat`; see §6).

## 3. Architecture (Approach A — RAG-as-a-service, staged)

Knowledge lives in `joist-llm`. Retrieval happens server-side, then the model is called.

```
            ┌──────────────────────── joist-llm service ────────────────────────┐
client ───▶ │  /query  (MVP)      ┐                                              │
            │  /chat   (target)   ├─▶ retrieval helper ─▶ inject context ─▶ LLM  │
            │                     ┘        │                            provider  │
            └─────────────────────────────┼────────────────────────────┬────────┘
                                           ▼                            ▼
                              construction.db (sqlite-vec)     MLX Qwen3.6-35B-A3B
                                                               (OpenAI-compatible)
```

The two endpoints share **one** retrieval path. The MVP proves retrieval quality on the simpler one-shot `/query`; `/chat` reuses the identical helper for the conversational, takeover-ready surface.

## 4. Components

### 4.1 Retrieval helper — `src/joist_llm/rag/service.py` (new)
The seam both endpoints depend on. One clear purpose: given a query string, return grounded context.

- `get_retriever()` — module-level singleton (mirrors `get_provider()` in `main.py:34`), lazy-loads `SentenceTransformerEmbedder` (MPS, ~one-time cost) and resolves the DB path from config. Loading the embedder per-request is the thing to avoid.
- `retrieve_context(question: str, k: int) -> RetrievedContext` — calls `rag.index.retrieve()`, returns a small DTO: the formatted context block + raw hits (project, source_path, ordinal, score) for provenance/citations.
- `format_context(hits) -> str` — deterministic, testable rendering of chunks into a promptable block with source labels.
- **Index-missing handling:** `retrieve()` raises `sqlite3.OperationalError` when `rag_*` tables are absent. The helper catches it and raises a typed `IndexUnavailableError` so endpoints return a clean 503, not a 500 stack trace.

### 4.2 `/query` change — `src/joist_llm/endpoints/query.py`
Inject retrieved context before prompting. Minimal diff:
1. Call `retrieve_context(request.question, k)`.
2. Pass the context block into the `nl_query` prompt (replacing the current `request.context`-only path; user-supplied `context` is merged, not dropped).
3. Add retrieved `sources` to `QueryResponse` for provenance (schema extension, additive).

### 4.3 Grounded `/chat` — `src/joist_llm/endpoints/chat.py` (extend)
Conversational surface, the takeover target.
- Retrieve using the **latest user turn** (and optionally a condensed history) as the query.
- Inject context via the `chat_system.txt` system prompt (grounding instructions + retrieved block).
- Honor `ChatRequest.stream`. Reuses the existing streaming machinery already in `handle_chat`.
- Same `sources` provenance in the response.

### 4.4 Model serving — Qwen3.6-35B-A3B (MoE)
- **Chosen brain:** `mlx-community/Qwen3.6-35B-A3B-4bit` (~19 GB, ~57–67 tok/s) — benchmark "best all-rounder," fast enough for interactive chat. Served on a **new MLX port** via `scripts/mlx_servers.sh` (memory budget: see §8).
- **Thinking-mode landmine (must handle):** Qwen3.x thinking models stream reasoning in `delta.reasoning` and burn the entire token budget thinking — emitting **empty `content`** — over the OpenAI-compatible endpoint unless thinking is disabled via `chat_template_kwargs={"enable_thinking": false}`, NOT via a `/no_think` system-prompt string (the msq quant ignores the string). The provider must send this. (`docs/model-directory.md:74`, `docs/findings.md:34`.)
- **Provider:** point the existing OpenAI-compatible provider (`providers/openai.py`) at the MLX base URL via config; the service stays model-agnostic.

### 4.5 Config — `src/joist_llm/config.py`
Add (all `JOIST_LLM_`-prefixed, with defaults):
- `rag_db_path` → `training-data/_derived/construction.db`
- `rag_top_k` → 5
- `rag_embed_model` → `BAAI/bge-small-en-v1.5`
- chat model id + MLX base URL for the Qwen3.6 server.

## 5. Data flow (request → grounded answer)

1. Request hits `/query` or `/chat`.
2. Helper embeds the query (cached embedder) → `retrieve()` → top-k chunks from `construction.db`.
3. `format_context()` renders chunks with source labels.
4. Context injected into the prompt/system message.
5. Provider calls MLX Qwen3.6 (`enable_thinking: false`).
6. Response returned with `sources` provenance.

## 6. Staging

- **Stage 1 (MVP — the literal ask):** retrieval helper + `/query` grounding + provenance + tests. Provider can stay on the current default; proves retrieval quality end-to-end.
- **Stage 2 (takeover target):** stand up the Qwen3.6 MLX server, point the provider at it (with the thinking fix), grounded streaming `/chat`, provenance.

Stage 1 is independently shippable and demonstrable.

## 7. Error handling

- **Index missing/empty:** `IndexUnavailableError` → HTTP 503 with a structured Pydantic error (not a raw string), per repo error-handling convention.
- **Zero retrieval hits:** proceed ungrounded but flag `grounded: false` in the response so callers can detect it.
- **MLX server down / cold-start zero-output:** provider surfaces the error; endpoint returns 502/503 structured error. (Qwen3.6 has a documented flaky cold-start; a wall-clock ceiling + one retry is advisable — note for planning.)
- Let FastAPI exception handlers catch; don't wrap every line in try/except.

## 8. Memory budget (64 GB, Metal OOMs ~61 GB)

`scripts/mlx_servers.sh` already keeps **two** warm servers (Kimi-48B 26 G + Qwen3-2507 16 G ≈ 42 G). Adding Qwen3.6-35B-A3B (~19 G) → ~61 G → OOM risk. The chat server cannot simply be additive. Resolution options (decide in plan): (a) run the chat model **in place of** one opencode executor when serving chat, or (b) a separate launch profile that brings up only the chat server. The script's existing comments (`mlx_servers.sh:48-61`) are the authority on this constraint.

## 9. Testing

Integration-first (per repo convention), `pytest` + fixtures:
- `format_context()` — pure, deterministic: parametrized unit tests.
- Retrieval helper against a **tiny fixture DB** (a handful of chunks) — asserts top-k ordering, provenance fields, and `IndexUnavailableError` on an empty/missing DB. No dependence on the 125 MB prod index.
- `/query` grounded path — FastAPI `TestClient`, provider stubbed, asserts retrieved context reaches the prompt and `sources` populate.
- `/chat` grounded + streaming — same approach.
- Mark any test that loads the real embedder/model `@pytest.mark.slow` (existing marker).

## 10. Integration / takeover path (honest, follow-up — NOT in this plan)

The suite's soft-bid chat calls `get_claude_client()` → `ClaudeClient`, which builds `AsyncAnthropic(api_key=...)` **with no `base_url` arg** (`shared-libraries/utilities/claude_client.py:63`). The Anthropic SDK auto-reads `ANTHROPIC_BASE_URL` from env. Therefore cutover is **one of**:

1. **Config-only** — IF joist-llm later exposes an **Anthropic-Messages-compatible** facade (MLX speaks OpenAI, not Anthropic, so this is real work in joist-llm), the suite flips `ANTHROPIC_BASE_URL` + `CLAUDE_CHAT_MODEL`. No suite code edit.
2. **One-line suite edit** — pass `base_url` into `AsyncAnthropic`, or migrate the 4 chat call-sites to the suite's existing LiteLLM `LLMAdapter` (`LLM_MODEL` + `api_base`), which already speaks OpenAI-compatible and would point straight at MLX/joist-llm.

This design **builds the OpenAI-compatible grounded interface** that makes option 2 trivial and option 1 a well-scoped later addition. It does not implement either cutover.

## 11. Open decisions for planning

- Memory-budget resolution for the chat server (§8 a vs b).
- Whether `/chat` history is condensed before being used as the retrieval query, or only the last turn is used.
- Citation format in responses (inline markers vs a `sources` array — leaning `sources` array, additive to schema).
