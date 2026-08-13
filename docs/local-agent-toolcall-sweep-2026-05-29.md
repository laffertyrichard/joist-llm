# Local LLM Coding-Agent Reliability: Tool-Call Sweep & Root-Cause

**Date:** 2026-05-29
**Question:** Can any local LLM on the 64GB M4 Mac mini *reliably* drive coding tasks
through opencode (tool-calling: write files, run bash) — not just score well on one-shot
codegen benchmarks?

**TL;DR (honest):** **No local model is *reliable* at whole-file writes.** But
**Kimi-Linear-48B-A3B is the only local model that does them at all** — it emits a clean
whole-file Write tool call **intermittently (~half the time)**, where the **entire Qwen
family does it ~never** (they narrate code as prose instead of calling the write tool).
For **small, decomposed edits**, **Qwen3-30B-A3B-2507 is reliable (3/3)** and fast. The
practical answer: **decompose work into small edits under a reviewing orchestrator**;
that path is reliable today. The prior doc's "tool-call serialization fails on large
payloads" diagnosis is **wrong**: the MLX serving stack is clean; the failure is **model
behavior** (prose instead of tool call), and it is Qwen-family-specific.

---

## What the prior doc got wrong (correction)

`local-agent-execution-test-2026-05-29.md` concluded Qwen3-Coder's large-write failures
were **"tool-call serialization on large payloads"** — the MLX server mangling/truncating
the Hermes XML. Direct measurement refutes this:

| Hypothesis | Verdict | Evidence |
|---|---|---|
| 512 default `max_tokens` truncates | **Not the cause** | A logging proxy shows opencode sends `max_tokens: 8192` on **every** request. The 512 default (`mlx_lm.server` CLI) only bites clients that *omit* it. |
| MLX parser leaks/mangles `<tool_call>` XML | **Not the cause** | Captured raw SSE across all runs: server always emits clean OpenAI `tool_calls` deltas. `xml_leak=0` in 100% of runs. Kimi's 163-line file came through as a **143 KB** tool call, parsed perfectly. |
| Model abandons tool-calling on large output | **CONFIRMED** | On large writes Qwen models finish with `finish_reason=stop`, **zero tool_calls**, content deltas like *"Here's the SSRF guard implementation..."* — i.e. prose, not a tool call. |

Two real (smaller) effects do exist:
- **Self-truncation:** sometimes a Qwen model *starts* a tool call but over-preambles and
  runs into the 8192 cap mid-JSON → `finish_reason=length` → server logs
  *"Failed to parse tool call … truncated mid-generation"* → dropped. (Raising
  `limit.output` would only help this minority sub-case, not the prose case.)
- **512 footgun:** any client that forgets to send `max_tokens` gets silently capped at
  512. The benchmark runner sends 8192; opencode sends 8192; a naive script wouldn't.

---

## Method

opencode `run --agent coder` → `@ai-sdk/openai-compatible` → **streaming tee proxy**
(7002, chunk-flushing so it can't mask a client-side stream bug) → `mlx_lm.server` 0.31.3
(7010, one model resident). Per run we capture: raw SSE, `finish_reason`, tool_calls
count/names, raw-XML leak, and whether the target file was actually written. Three task
shapes:

- **small** — write `scratch-add.ts` (one tiny function).
- **large** — write a complete ~80-line `url-guard.ts` (SSRF guard), bash forbidden.
- **bash** — run one shell command (probes the required-params failure mode).

Temperature defaulted to **0.0** (greedy/deterministic) — "worked on some things, not
others" is **not** temperature noise; it's task-shape-dependent model behavior.

## Results matrix

| Model | small write | large write | bash | tok/s | Verdict |
|---|---|---|---|---|---|
| **Kimi-Linear-48B-A3B** | ✓ reliable | **intermittent (~half)** — clean tool call when it works | ✓ (incl. `description`) | ~72 | **Only model that writes whole files at all; still not reliable** |
| Qwen3-30B-A3B-Instruct-2507 | **3/3 ✓** | **0/3** (prose) | ✓ (but malformed dup `description`) | ~72 | **Reliable for small edits only** |
| Qwen3-Coder-30B-A3B | 0/1 (prose) | 0/1 (truncated tool call) | ✓ | ~70 | Intermittent even on small |
| Qwen2.5-Coder-32B (dense) | 0/1 (prose) | timeout | timeout | ~11 | **Worst** — slow *and* unreliable |
| Kimi-Linear *(without `--trust-remote-code`)* | ERROR | ERROR | ERROR | — | Server can't load custom arch on this path |

Notes:
- **Kimi large-write is intermittent, not deterministic.** Initial runs through a logging
  proxy on a *fresh* single-Kimi server suggested 3/3 (all 163-line files), but verifying
  the **shipped 2-server path** told the real story: the same forceful prompt produced a
  163-line file, a 214-line file, **and several `NO_FILE` (prose) runs**; a genuinely
  novel large-write task (a token-bucket rate limiter) **failed every attempt observed**.
  So "5/5" was one prompt shape on a fresh server, not a reliability rate. Different
  line counts (163 vs 214) confirm it is **not greedy-deterministic across opencode
  sessions** — opencode injects session-specific context, so each run's prompt differs.
  Net: Kimi is **materially better than the Qwen family (which is ~0/N on large writes)**
  but is **not** something to trust unattended for whole-file writes.
- **Prompt forcefulness matters.** Loose phrasing ("create the file…") drifts Kimi to
  prose far more often than imperative phrasing ("your ONLY action: a single Write tool
  call … write the COMPLETE file now"). Even forceful phrasing is only ~half.
- **Code correctness ≠ tool-call mechanics:** when Kimi *does* write, its code still needs
  review — its `url-guard.ts` hallucinated `import { dns } from '@cloudflare/workers-types'`
  (should be node `dns/promises`), so it wouldn't compile as-is. Local models remain
  implementers-under-a-reviewer, never autonomous.
- **bash `description` omission is intermittent, not categorical.** The prior doc's
  `SchemaError(Missing key ["description"])` was real but context-dependent: given an
  explicit bash task, Qwen3-Coder *did* include `description`. It drops required params
  under load/ambiguity.

## Operational gotchas (64GB headroom)

- **Multi-model OOM:** one `mlx_lm.server` lazy-loading several large models keeps them
  resident and **OOM-crashes** the Metal allocator (observed loading Kimi-48B on top of
  Qwen3-Coder + Qwen3-2507 → `Insufficient Memory`). Run **one large model per server**,
  or budget memory hard. The 3-server opencode setup (32B planner + 32B coder + 30B fast
  ≈ 52GB+ before KV cache) is on the edge.
- **Kimi needs `--trust-remote-code`** (custom "Kimi-Linear" architecture). The plain
  server launch omits it → generation errors → empty responses. Add the flag.
- **Memory budget (on-disk 4-bit weights):** Kimi-48B **26 GB**, Qwen3-32B 17 GB,
  Qwen3-2507 16 GB, Qwen3-Coder 16 GB. The Metal allocator OOM'd at ~61 GB resident, so
  the practical ceiling for weights+KV is ~55 GB. **You cannot keep three warm servers
  with Kimi as coder** (26+17+16 = 59 GB). Safe topologies:
  - **Coder-only** (single Kimi server) for pure implementation loops, or
  - **Two-warm**: Kimi coder (26) + Qwen3-2507 doubling as planner+fast (16) ≈ 42 GB, or
  - lazy single-model serving (one model resident at a time).

  The previous 3-tier opencode config (Qwen3-32B planner + Kimi coder + Qwen3-2507 fast)
  must **not** run all-warm; drop the dense 32B planner.

## Recommendation

1. **Default the loop to small, decomposed edits — this is the only reliable path today.**
   Drive coding through single-file / single-edit prompts, not whole-file writes. On that
   path **Qwen3-30B-A3B-2507** is reliable (3/3), fast (~72 tok/s), and cheap (16 GB).
   This matches the prior doc's working pattern; what's corrected is the *mechanism* and
   the *model*.
2. **Point opencode's `coder` at Kimi-Linear-48B-A3B** (launched with `--trust-remote-code`)
   as the **best-available** executor: it's the only local model that emits whole-file
   Write tool calls *at all*, and it also handles small writes + bash cleanly. But treat
   whole-file writes as **best-effort with retry** — it drifts to prose roughly half the
   time, so wrap large writes in a "retry up to N / fall back to decomposition" loop and
   always diff the output. Still strictly better than the previously-wired
   **Qwen2.5-Coder-32B** (slow *and* couldn't emit tool calls).
3. **Do not** select a local coding agent by codegen-benchmark rank. gemma-4 (#1 exec) and
   Qwen3-Coder are poor agents; the benchmark measures one-shot code, not sustained
   tool-use. Agentic tool-call reliability is a separate, decisive axis.
4. Keep the reviewing-orchestrator pattern: local model implements; a stronger model
   (Claude) reviews/commits. Even Kimi ships wrong imports. **No local model is reliable
   enough to run unattended.**

## Reproduce

Server: `benchmarks/_mlx_server_no_mpi.py --model <id> [--trust-remote-code] --port 7010`.
Harness scripts used: `/tmp/tee_proxy.py` (capture), `/tmp/run_model.sh` (3-task sweep),
`/tmp/reliab.sh` (repeat-N). opencode provider `mlx` → `http://127.0.0.1:7002/v1`,
`coder` agent, `temperature` defaults to server 0.0.
