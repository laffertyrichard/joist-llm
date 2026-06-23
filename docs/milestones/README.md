# Milestones — Replace cloud Claude tiers with local MLX

**Created:** 2026-06-17
**Premise:** joist-llm exists to keep construction-suite LLM work *local-first* (see
the `Local-Only Processing with Chunking Over Cloud Fallback` decision). Two suite
features still call cloud Claude. Each gets its own milestone because they cut over
independently, but they are deliberately **parallel in shape** — same backend
(local MLX served by joist-llm), same cutover seam (a drop-in for the suite's Claude
client), same fallback discipline (escalate / fall back to cloud only on real need).

| # | Milestone | Replaces | Backend status | Cutover status |
|---|-----------|----------|----------------|----------------|
| **M1** | [Chat swap](./M1-chat-swap.md) | Sonnet (suite AI chat) | **Built + /query verified live** | Not started |
| **M1A** | [Chat smoke handoff](./M1A-chat-smoke-handoff.md) | Operational gap between M1 backend and suite smoke | **Hardened; `/chat` + `/v1/messages` smoke pass** | Browser/UI suite smoke + fallback pending |
| **M2** | [Document-parsing swap](./M2-document-parsing-swap.md) | Haiku (bid-field extraction) | **Built + benchmarked** | Wiring plan written, **execution on HOLD** |

## Why two milestones, not one

They share infrastructure but differ on the hard part:

- **M1's risk is plumbing.** The local chat backend works; the open question is *how*
  the suite points at it (Anthropic-compatible facade vs. config swap) and how failures
  degrade. Quality is largely a solved problem (RAG grounding + a capable 35B model).
- **M2's risk is quality.** The wiring is fully designed and pilot-gated; the open
  question is whether the local cascade reaches *rich-field parity* with Haiku on a
  real sample (current evidence: structured fields strong, free-text fields mixed,
  n=15).

Treating them separately keeps M1 (ship-when-plumbed) from being blocked on M2's
accuracy bar, and keeps M2's accuracy work from being rushed by M1's readiness.

## Shared building blocks (reuse across both)

- **Provider seam:** `joist_llm/routing.py::build_provider` + the `mlx` provider
  branch (`OpenAIProvider` against an OpenAI-compatible MLX server, thinking-off).
- **`max_tokens` plumbing:** merged `eb48dfa` — every endpoint forwards
  `Settings.max_output_tokens` (default 8192) so MLX's ~512 default no longer
  truncates structured JSON. Both milestones depend on this.
- **Host MLX lifecycle:** `scripts/mlx_servers.sh` (chat brain, memory-guarded) and
  the M2 `scripts/local_extraction_services.sh` (olmOCR sidecar + LLM server).
- **64GB memory ceiling (~61GB Metal OOM):** at most two ~hot servers. Neither
  milestone can assume all models are resident simultaneously — see each doc's
  memory note.
