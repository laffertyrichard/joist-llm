> **⚠️ CORRECTION (2026-05-29, see `local-agent-toolcall-sweep-2026-05-29.md`):**
> The "Key Failure Mode" below — *"Qwen3-Coder tool-call serialization fails on large
> payloads"* — is **wrong**. Direct measurement (logging proxy + raw SSE capture) shows
> the MLX serving stack is clean: opencode sends `max_tokens: 8192`, the server emits
> well-formed OpenAI `tool_calls`, and no XML ever leaks. The real cause is **model
> behavior**: Qwen-family models *abandon tool-calling and narrate code as prose* on large
> writes (`finish_reason=stop`, zero tool_calls). It is **not a serialization bug and not
> universal** — **Kimi-Linear-48B is the only local model that writes whole files via
> clean tool calls at all** (though only intermittently, ~half the time). The
> recommendation below (Qwen3-Coder) is superseded: for reliable work, **decompose into
> small edits** (Qwen3-30B-A3B-2507 is reliable there); use **Kimi-Linear-48B-A3B (with
> `--trust-remote-code`)** as the coder for best-effort whole-file writes with retry.
> No local model is reliable enough to run unattended.

# Real-World Test: Local LLM as Coding Agent Executing a TDD Plan

**Date:** 2026-05-29
**Question:** Can our top local coding model drive a real, multi-task TDD implementation
plan end-to-end through opencode — acting as the implementer while Claude orchestrates
and reviews?

**Plan under test:** `asana/docs/superpowers/plans/2026-05-29-mcp-server-hardening.md`
(MCP server security hardening, Slice A — SSRF guard, path-traversal guard, input
validation, error genericization; 8 tasks, TDD/red-first, exact code provided per task).

## Setup

- **Runtime:** opencode CLI → OpenAI-compatible MLX server (`_mlx_server_no_mpi.py`
  wrapper) on `127.0.0.1:7002`, one model resident at a time (lazy load).
- **Orchestration model:** subagent-driven-development, adapted per user override —
  the *local model* is the implementer (`opencode run --agent coder --dir asana`),
  **Claude is controller + spec/quality reviewer**. Division of labor: local model
  **writes + runs tests**; Claude **reviews and commits**.
- **Model chain (user-specified):** gemma-4-26b-a4b-it-4bit (primary) →
  Huihui-Qwen3.6-27B-abliterated-4.5bit-msq, think-OFF (backup) →
  Qwen3-Coder-30B-A3B-Instruct-4bit (final fallback).

## Result Summary

| Task | Outcome | Implementer |
|---|---|---|
| 1 — add `ipaddr.js` | ✅ committed | **gemma-4** (its only success — pure-bash step, no code fidelity needed) |
| 2 — `url-guard.ts` (SSRF) | ✅ committed, 9 tests | Qwen3-Coder (3 attempts on test file) |
| 3 — `path-guard.ts` | ✅ committed, 5 tests | test file authored **verbatim by the abliterated model** (kept as-is); impl by Qwen3-Coder (gemma-4's attempt rejected) |
| vitest config fix | ✅ committed | Claude (plan gap) |
| 4 — wire SSRF into fetch | ⚠️ source committed (8 tests pass); 4 SSRF tests not added | Qwen3-Coder source + Claude structural repair |
| 5–8 | not started | — |

**Committed, working, tested:** SSRF guard (`assertPublicUrl`), path-traversal guard
(`resolveWithinVault`), and the `fetch_and_extract` redirect-revalidation wiring.
14 guard tests + 8 existing fetch tests green; source typechecks clean.

## Model Comparison — Benchmark Rank ≠ Agentic Capability

| Model | Codegen bench (exec) | Agentic loop through opencode |
|---|---|---|
| **gemma-4-26b** | **0.971 (1st)** | ❌ Executes tools, but **zero fidelity**. Ignored "verbatim" instructions twice; improvised its own `path-guard` that dropped `PathGuardError`, changed the signature, and used `startsWith(root)` — **reintroducing the exact sibling-prefix vulnerability the task fixes**. Also hallucinated a nonexistent "typo." It is an `a4b` reasoning variant that emits a `reasoning` field and over-plans. |
| **Qwen3.6-27b-abliterated** (think-OFF) | — | ⚠️ **Best fidelity** — its verbatim `path-guard.test.ts` was correct and is the version **shipped/committed**. But **unreliable execution**: it transcribed the test, then on the follow-up to write the impl it emitted a plan/status report and ended its turn without issuing the write tool call. Faithful output, couldn't get to the second step. |
| **Qwen3-Coder-30B** | 0.881 (4th) | ✅ **Only reliable agent.** Faithful on small files/edits, executes tool calls consistently — *with the caveat below.* |

The top execution-benchmark model was the **worst** agent; the agentic-tuned 4th-place
model was the only one that could drive the loop. One-shot codegen score does not
predict sustained tool-use.

## Key Failure Mode (Qwen3-Coder): tool-call serialization on large payloads

Qwen3-Coder emits Hermes-style `<tool_call>…<parameter>` XML that the MLX server
translates to OpenAI tool calls. On **large payloads** (a full-file write, a
multi-`it()`-block test append) this **failed to execute** — 4/4 large dispatches did
nothing (2 whole-file overwrites + 2 four-test appends), while every small edit
executed. The raw `<tool_call>…</parameter></function>` XML leaking as assistant text
was **directly observed once** (first whole-file overwrite); the other three are
inferred from non-execution. Candidate trigger for the source file: the verbatim block
contained an em-dash (`—`) and `->` in inline comments; dropping those comments did not
fix it, so payload size/shape is the likelier cause. **Small, targeted edits**
(single-line, single contiguous block, single `it()`) executed reliably.

Secondary fidelity drifts even when execution succeeded:
- Dropped the `vi.mock()` + `beforeEach` blocks from the `url-guard` test (would have
  shipped a test silently hitting **real DNS** — false confidence). Took 3 attempts,
  the last a one-line import fix.
- A 3-edit source change landed the logic but **dropped the `try {` opener, duplicated
  a line, and flattened indentation** → broken `try/catch`. Required a corrective
  region-replace.

## Scaffolding Required (honesty ledger)

"Qwen executed the plan" is too generous. To keep it faithful, Claude had to:
decompose tasks into single-file / single-edit prompts; fix `vitest.config.ts` (plan
gap); diff every output against the plan; feed back specific defects; repair a mangled
`try/catch` Qwen produced; and retry parse failures. (The committed `path-guard.test.ts`
was the abliterated model's verbatim output, kept as-is — Claude authored no test code.)
The **amount** of
hand-holding is itself the finding: a local model could **not** drive this plan
end-to-end through opencode without a strong reviewing orchestrator.

## Plan Defects Surfaced (independent of model)

1. **vitest `include`** was `src/__tests__/**` only; the plan co-locates guard tests at
   `src/lib/security/*.test.ts` → they wouldn't run. Fixed by broadening `include`.
2. **Task 8 "tsc clean" is unmeetable**: two `fetchSpy` typing errors
   (`fetch-and-extract.test.ts:19`, `search-web.test.ts:15`) exist on the branch
   **before** any work. Re-baseline to "no new errors."
3. **6 defensive "add headers" patches in Task 4 are dead code**: `res.headers.get` is
   only reached for redirect status (300–399); existing non-redirect mocks never hit it.
   Verified — skipped them; all 8 tests still pass.

## Outstanding / Uncommitted Artifacts

- `asana/opencode.json` — test harness config (MLX provider + `coder` agent). Untracked.
- `asana/mcp-server/package.json` + lock — incidental `vitest ^4.0.18 → ^4.1.7` bump from
  agent `npx` runs. Unrelated to the slice; left uncommitted.
- Task 4's 4 SSRF test cases, and Tasks 5–8, remain to be done.

## Recommendation

For driving real coding plans locally today: **Qwen3-Coder-30B** is the only viable
local implementer, and only for **small, decomposed edits** under a reviewing
orchestrator — not whole-file writes or multi-block changes (tool-call serialization
fails). Do not pick a local coding agent by codegen-benchmark rank; agentic tool-use is
a separate capability. The opencode `coder` provider should point at Qwen3-Coder, not
the currently-configured Qwen2.5-Coder-32B (slower, no better) or gemma-4.
