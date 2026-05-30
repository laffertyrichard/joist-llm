# Local Agent Policy: Think-ON Guard for Qwen3.6 Hybrids

**Date:** 2026-05-30
**Question:** When a Qwen3.6 hybrid (the `35B-A3B` MoE or the `27B` dense/abliterated)
is used as a production opencode agent, when — if ever — should its thinking mode be on?

**TL;DR:** **Default every agent to no-think. Enable thinking ONLY for a dedicated,
opt-in chained-arithmetic agent — never for general coding, cleanup, or constraint/regex
work.** On these models think-ON is not a quality dial; it is a task-specific trade that
*rescues* bare arithmetic but triggers a non-converging token-cap **runaway to zero output**
on constraint-satisfaction — exactly the task no-think solves in ~1.5 s. Status: **policy
only — not yet wired**, because production currently runs non-thinking instruct models
(`Qwen3-30B-A3B-Instruct-2507`, `Kimi-Linear-48B-A3B-Instruct`), which cannot think and
need no guard. Apply the wiring below the moment a hybrid is adopted.

---

## Why (measured, 2026-05-30)

Full data in `docs/findings.md` (May 30 MoE section + cap sweep). For `Qwen3.6-35B-A3B-4bit`,
no-think vs think-ON on the reasoning suite:

| Task | no-think | think-ON | verdict |
|---|---|---|---|
| `bid_arithmetic` (chained math) | 0.00 | **1.00** (~19 s) | thinking **required** |
| `regex_inversion` (constraint) | **0.90** (1.5 s) | **0.00** (runaway) | thinking **harmful** |
| stack_trace / off_by_one / code_path | 1.0 | 1.0 | no effect |

The runaway is not a budget shortfall — raising the output cap just feeds it:

| `--max-tokens` | `regex_inversion` wall-clock | output | score |
|---|---|---|---|
| 8 192 | 145.8 s | no JSON | 0.00 |
| 16 384 | 299.2 s | no JSON | 0.00 |
| 32 768 | 639.2 s (~10.6 min, **one prompt**) | degenerate regex (0/6 positives) | 0.40 |

Wall-clock is dead-linear in the cap; the model runs to `finish_reason=length` every time
without converging. More tokens = strictly worse. (The abliterated 4.5bit clears *both*
arithmetic and `regex_inversion` think-ON without runaway — this sharper guard is specific
to the MoE's smaller active-parameter budget.)

## The guard (two layers)

**1. Server-side default = no-think (robust, enforced for every client).**
`mlx_lm.server` honors a default chat-template arg; launch any hybrid server with it so a
plain opencode request can never think by default. Add to `scripts/mlx_servers.sh` for the
hybrid's `start` line:

```sh
# Qwen3.6 hybrids default thinking ON with no kwarg — force it OFF at the server.
--chat-template-args '{"enable_thinking": false}'
```

This is the load-bearing layer. It does not depend on opencode forwarding body params.
Fail-safe: if the opt-in override (below) doesn't reach the server, the worst case is the
arithmetic agent also runs no-think (degraded, not dangerous).

**2. Opt-in thinking = one dedicated agent, for arithmetic only.**
The wire mechanism is `chat_template_kwargs: {"enable_thinking": true}` in the request body
(the `/no_think` / `/think` string is not reliably honored). When adopting the MoE, add an
agent like this to `opencode.json` (the `options` block is passed through to the provider;
**verify empirically** that it reaches the server — see Verification):

```jsonc
"arith": {
  "description": "Chained-arithmetic specialist (Qwen3.6 MoE, thinking ON). Use ONLY for bid math, load rollups, and multi-step numeric reasoning. NEVER for codegen, cleanup, or constraint/regex tasks — thinking runs away to zero output on those (see docs/local-agent-thinking-guard.md).",
  "mode": "subagent",
  "model": "mlx-fast/mlx-community/Qwen3.6-35B-A3B-4bit",
  "temperature": 0.2,
  "options": { "chat_template_kwargs": { "enable_thinking": true } },
  "permission": { "edit": "deny", "bash": "ask" }
}
```

**3. Mandatory runtime guards on the thinking agent** (it can hang ~10 min on one prompt):
- Tight per-request output cap (`limit.output` ≤ ~2048) — do **not** raise it to "give it room."
- Per-prompt wall-clock ceiling + treat zero-output (`finish_reason=length`, empty content)
  as failure and retry no-think, rather than surfacing a 10-minute hang.

## Verification (hard gate — do not infer "guarded" from config presence)

After wiring, confirm thinking is actually off by default and on only for `@arith`:

```sh
# Should answer WITHOUT a <think> block / reasoning stream:
curl -s http://127.0.0.1:7003/v1/chat/completions -d '{
  "model":"mlx-community/Qwen3.6-35B-A3B-4bit",
  "messages":[{"role":"user","content":"Reply with the single word: ok"}]}' | jq .
```

Then drive a `regex_inversion`-style constraint prompt through the default agent and confirm
it returns promptly (no `finish_reason=length`), and a `bid_arithmetic` prompt through
`@arith` and confirm it gets the math right. If the default request thinks, the server flag
isn't applied — fix layer 1 before shipping.

## One-line policy

**No-think is the production default (enforce server-side); thinking is a single opt-in
arithmetic agent with a tight cap and a zero-output guard — never on constraint/regex/codegen.**
