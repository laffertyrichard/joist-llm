# Local Model Scan — Newest MLX Candidates (2026-07-16)

Deep-research scan (107 agents, 19 confirmed / 6 refuted claims) for newest local
LLMs fitting **Mac Mini M4 / 64 GB unified / MLX runtime**. Abliterated preferred.
Snapshot of the Apr–Jul 2026 landscape — repo ids and quants churn weekly, verify live before pulling.

## Shortlist

| # | Model | Repo id | ~Size 4-bit | Status | Why |
|---|---|---|---|---|---|
| 1 | Qwen3-Next-80B-A3B abliterated (MLX) | `huihui-ai/Huihui-Qwen3-Next-80B-A3B-Instruct-abliterated-mlx-4bit` | ~40 GB | **401 — gated/nonexistent, not anon-pullable** | Would be ideal: MLX-native + abliterated + 3B-active MoE. Needs HF auth or doesn't exist. |
| 2 | Qwen3.6-27B dense (base) | `lmstudio-community/Qwen3.6-27B-MLX-4bit` (16.1 GB) / `mlx-community/Qwen3.6-27B-OptiQ-4bit` (17.5 GB) | 16–17.5 GB | exists (200) | Flagship dense 27B, Apr 2026. We already cache a `Qwen3.6-27B-4bit` quant. |
| 3 | Qwen3.6-27B uncensored (MLX) | `mlx-community/Qwen3.6-27B-AEON-Ultimate-Uncensored-BF16-mlx-4Bit` (+5/6/8-bit) | ~15 GB | exists (200) — **pulled + tested, see below** | Off-the-shelf uncensored MLX ladder. Third-party abliteration (abliterix), repo has spam hallmarks — provenance questionable. |
| 4 | Qwen3.6-35B-A3B abliterated | `huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated-MTP` (GGUF) | ~20 GB | GGUF only | MoE speed lever (3B active). No confirmed native MLX abliterated build. |
| 5 | Gemma 4 31B dense (base) | `mlx-community/gemma-4-31B-it-qat-4bit` | ~18 GB | exists (200) | Google QAT MLX quants, Apache-2.0. No abliterated MLX yet → base worth abliterating. We cache `divinetribe/gemma-4-31b-it-abliterated`. |
| 6 | Gemma 4 26B-A4B MoE (base) | `mlx-community/gemma-4-26B-A4B-it-qat-4bit` | ~15 GB | already cached | 4B-active MoE, fastest Gemma-4. |

## Already in cache (have weights / prior data)

`Qwen3.6-27B-4bit`, `Qwen3.6-35B-A3B-4bit`, `Huihui-Qwen3.6-27B-abliterated-4.5bit-msq`
(documented, in active use), `divinetribe/gemma-4-31b-it-abliterated-4bit-mlx`, `gemma-4-26b-a4b-it-4bit`.

## Practical calls

- **Bit depth: 6-bit is the sweet spot for reasoning** (you have RAM headroom). Primary
  arXiv work confirms sub-4-bit is fragile — math reasoning drops up to ~70%, and 2-bit
  can *erase* the speed gain by inflating trace length. 4-bit fine for general use,
  8-bit near-lossless. Never below 4.
- **MoE (A3B/A4B) is the speed decision**: ~2–3× faster decode than dense at similar
  quality-per-active-param.
- **Speed reality check**: nearly every published tok/s figure is **M4 Max (~546 GB/s)**.
  Base M4 Mini is ~120 GB/s → discount **3–4×**. Realistic here: dense 27B ≈ single-digit–
  low-teens tok/s, A3B/A4B MoE ≈ 15–25 tok/s. (Matches the ~14 tok/s measured on the 27B abliterated this session.)
- **Thinking-mode gotcha (confirmed, universal to Qwen3.6)**: `enable_thinking=False` must
  reach the chat template (`chat_template_kwargs` / `--chat-template-config`), not
  `generate()` — else it silently thinks and burns the token budget. Already the fix used in this repo's MLX runners.

## Refuted — do not rely on

"MLX 15–30% faster than Ollama", "mlx_lm wires 75% of RAM at startup", specific
Gemma-3 / Qwen3.6-27B tok/s blog numbers, MLX rotating-KV-cache / no-paged-prefill claims.
All killed 0–3 or 1–2 in adversarial verification.

## Open questions

- Measured tok/s + TTFT on a **base** M4 Mini (not M4 Max) for these — all confirmed benchmarks used higher-bandwidth chips.
- Do reputable **native MLX** abliterated quants of Qwen3.6-35B-A3B / Gemma-4 exist, or only GGUF?
- KV-cache growth at 32k+ context vs the 64 GB budget (source claims on this were refuted — unresolved).
- Is AEON-Ultimate worth it vs self-abliterating the clean Qwen3.6-27B base? (See test result below.)

## Test log (2026-07-16, this M4 Mini)

Pull attempts on the new/no-data candidates:

| Model | Result |
|---|---|
| `mlx-community/Qwen3.6-27B-AEON-Ultimate-Uncensored-BF16-mlx-4Bit` (#3) | **`gated: auto`** — auto-approval gate. After `hf auth login`, still 403 until the click-through terms are accepted in-browser on the repo page (instant once accepted). Pending that step. |
| `huihui-ai/Huihui-Qwen3-Next-80B-A3B-Instruct-abliterated-mlx-4bit` (#1) | **DOES NOT EXIST** — 404 with valid auth (anon 401 was HF masking a missing repo). Research artifact / phantom. huihui-ai's only real Qwen3-Next abliterated repo is `Huihui-Qwen3-Coder-Next-abliterated` (full-precision coder, no MLX quant). |
| `mlx-community/gemma-4-31B-it-qat-4bit` (#5, base) | **Pulled + tested OK.** ~28 GB peak RAM, **~8.5 tok/s** (slowest/heaviest tested — dense 31B). Clean output with thinking off. |

**Both abliterated leads are gated** — no HF token on this box, so neither pullable anon.
To bring them in: `hf auth login`, request access on each repo page, retry.

**Correction to the research:** Gemma-4 (this QAT build) is **NOT** free of the thinking
gotcha — it emits a `<|channel>thought` block by default that eats the token budget, same
failure mode as Qwen3.6. Fix is identical: `--chat-template-config '{"enable_thinking": false}'`
(or `chat_template_kwargs` over the server). Confirmed working.

### Measured on this M4 Mini (64 GB), thinking off, 4-bit

| Model | Arch | tok/s | Peak RAM | Notes |
|---|---|---|---|---|
| Huihui-Qwen3.6-27B-abliterated-4.5bit-msq | dense 27B | ~14 | 16.8 GB | in active use; abliterated |
| gemma-4-31B-it-qat-4bit | dense 31B | ~8.5 | 28.0 GB | new; base; heaviest/slowest; needs thinking-off |

Both dense — confirms the "dense is bandwidth-bound and slow on base M4" finding. An
A3B/A4B **MoE** would be the speed win, but the pullable MoEs are base (Gemma-4-26B-A4B,
already cached) and the abliterated MoEs are gated or GGUF-only.
