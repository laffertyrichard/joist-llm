# Milestone M1 — Chat swap: replace Sonnet in the suite's AI chat with local Qwen3.6

**Created:** 2026-06-17
**Owner:** _unassigned_
**Status:** Backend built and `/query` verified live on MLX; **suite-side cutover not started.**

**One-liner:** Point the construction suite's interactive AI chat at joist-llm's
RAG-grounded `/chat` (local Qwen3.6-35B-A3B on MLX) instead of cloud Sonnet, with
graceful fallback to cloud on local failure.

**Source documents**
- Spec: `docs/superpowers/specs/2026-06-03-rag-grounded-joist-chat-design.md`
- Plan: `docs/superpowers/plans/2026-06-03-rag-grounded-joist-chat.md`
- This milestone inherits the §10 ("suite-side cutover") and §7 ("provider failure")
  follow-ups the plan deliberately left out of scope.

---

## Why this milestone exists

The suite's chat answers questions over past proposals/specs. It runs on cloud Sonnet
today. We have a local index (`training-data/_derived/construction.db`, 131MB) and a
local model strong enough to use it; finishing the cutover removes the per-chat cloud
cost and keeps proposal content on-box, consistent with the project's local-first
premise.

---

## Current state (DONE — joist-llm side)

The entire RAG-grounded chat backend shipped (commits `81de14b → 2cdb27d`, plus this
session's `eb48dfa`). Concretely:

- **`/query` and `/chat` are RAG-grounded.** A shared `rag/service.py::Retriever`
  loads the embedder + `construction.db` once and injects labelled, cited context
  before the LLM call. Both responses carry `sources` + `grounded`.
- **`mlx` provider.** `routing.py::build_provider` has an `mlx` branch:
  `OpenAIProvider` against an OpenAI-compatible MLX server with
  `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` (Qwen3 thinking
  must be off or output comes back empty — the §4.4 landmine).
- **Server:** `scripts/mlx_servers.sh` starts Qwen3.6-35B-A3B-4bit on `:7004` when
  `MLX_START_CHAT=1` (in place of the Kimi coder — memory budget, see below).
- **`max_tokens` fixed (this session).** `OpenAIProvider` now forwards
  `Settings.max_output_tokens` (default 8192). This closed the `/query` 422 — MLX's
  ~512-token default was truncating the structured JSON mid-string.

### Verified live (2026-06-17)

Brought up Qwen3.6 on `:7004` + joist-llm with `JOIST_LLM_PROVIDER=mlx`, posted a
real estimate question to `/query`:

- **HTTP 200** (was 422), 5361-byte response, valid JSON envelope
  (`answer`/`assumptions`/`line_items`/`confidence`), `grounded: true`, 5 real
  sources. `/chat` was already known-good (1620 chars grounded in 5 projects).

So the joist-llm half of M1 is **functionally complete and proven**.

---

## What remains (the milestone scope)

All remaining work is **suite-side** plus hardening. None of it is built yet.

### 1. Decide the cutover seam (DECISION REQUIRED — blocks the rest)

The suite talks to Claude via `ClaudeClient` / `LLMAdapter`. Two ways to redirect it:

- **(A) Anthropic-Messages-compatible facade** in front of joist-llm so the suite's
  existing `ClaudeClient` only changes its `base_url`. Lowest suite churn; requires
  building a `/v1/messages`-shaped shim that maps to joist-llm `/chat`.
- **(B) Config-only swap** — give the suite an OpenAI-compatible client path and point
  it at joist-llm `/chat` directly. No shim, but touches the suite's client wiring and
  the SSE/streaming contract.

Recommendation: **(A)** if the suite has more than one Claude call-site (facade covers
them all uniformly); **(B)** if chat is the only call-site. Pick before estimating.

### 2. Build the chosen seam + env gate

Mirror M2's discipline: `CHAT_BACKEND=claude` (default) → zero behavior change;
`CHAT_BACKEND=local` → joist-llm. Keep the suite's existing chat UI/stream contract
intact.

### 3. Provider-failure → structured degradation (spec §7)

Today an MLX connection failure or a Qwen3.6 cold-start zero-output surfaces as an
unhandled 500, and in streaming mode the 200 headers are already sent before the
provider is called (status can't change mid-stream). Needed:

- structured **502/503** on provider failure,
- a wall-clock ceiling + **one retry** for the documented Qwen3.6 cold-start flakiness,
- **automatic cloud fallback** so a local hiccup never breaks a user's chat (parallels
  M2's `claude-fallback`).

### 4. Reconcile retrieval (spec §2)

The suite has its own `_chat_helpers` retrieval. Decide whether the suite stops
retrieving and lets joist-llm ground, or whether they compose. Avoid double-grounding.

### 5. History condensation (spec §11)

`/chat` currently retrieves on the **last user turn only**. Multi-turn chats need the
retrieval query to consider history (condense prior turns into the query) or grounding
degrades as the conversation moves.

### 6. DRY the `IndexUnavailableError → 503` (deferred from plan Task 9)

`handle_query` and `handle_chat` each wrap retrieval in identical
`try/except IndexUnavailableError → HTTPException(503)`. Collapse into a single
`@app.exception_handler` — but this requires moving routes to `Depends`-based DI for
`get_retriever`/`get_provider`/`get_router` so the deterministic 503 tests stay
deterministic. Do this before a third endpoint copies the pattern.

---

## Memory note (binding)

64GB, ~61GB Metal OOM ceiling. Qwen3.6-35B-A3B ≈ 19G. It **cannot** run additively on
top of both opencode executors (Kimi-48B 26G + Qwen3-2507 16G = 42G; +19G = 61G → OOM).
`MLX_START_CHAT=1` starts the chat brain **in place of** the Kimi coder. If M1 and M2
host services must coexist, budget explicitly — you cannot assume chat + olmOCR + LLM +
opencode executors are all resident.

---

## Definition of done

- [ ] Cutover seam chosen (A or B) and built behind `CHAT_BACKEND` gate (default off).
- [ ] Suite chat works end-to-end against local Qwen3.6 with the existing UI/stream UX.
- [ ] Local failure / cold-start degrades to structured 502/503 **and** auto-falls back
      to cloud — proven by pulling the network mid-session.
- [ ] Multi-turn grounding works (history-aware retrieval), no double-grounding with
      `_chat_helpers`.
- [ ] A short pilot-smoke note in `docs/` (which questions grounded, latency, fallbacks
      observed) — same artifact M2 produces.

## Open questions / decisions for the human

1. **Seam A vs B** (§1) — needs the count of suite Claude call-sites to decide.
2. **Quality bar:** is Qwen3.6-grounded chat "good enough" to replace Sonnet for users,
   or does this need an eval like M2's before cutover? (M1's risk is plumbing, but a
   quick side-by-side on real questions would de-risk the UX claim.)
3. **Memory coexistence with M2** — do both pilots ever run on the same Mac at once?
