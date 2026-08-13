# Joist LLM Model Directory

Models available to the joist-llm service for local inference via Ollama on Mac Mini M4 (64GB).

## Active Models

### qwen2.5:7b — Real-Time Tasks

| Attribute | Value |
|---|---|
| **Role** | Chat, natural language queries |
| **VRAM** | 8.2 GB |
| **TTFT** | ~630 ms |
| **Throughput** | ~50 tok/s |
| **Routing** | `chat`, `query` tasks |

Primary model for all user-facing, latency-sensitive interactions. Returns bare JSON without markdown fences. Lowest TTFT of any tested model at this quality tier.

### mistral-small:24b — Background Tasks

| Attribute | Value |
|---|---|
| **Role** | Document parsing, data transformation |
| **VRAM** | ~30 GB |
| **TTFT** | ~4,000 ms |
| **Throughput** | ~16 tok/s |
| **Routing** | `parse`, `transform` tasks |

Used for offline/background jobs where accuracy matters more than speed. Best TTFT among 24B+ models. Note: adds ISO datetime formatting to JSON output — downstream consumers should tolerate this.

### gemma3:12b — Vision Tasks

| Attribute | Value |
|---|---|
| **Role** | Blueprint/construction drawing analysis |
| **VRAM** | ~12 GB |
| **TTFT** | ~2,500 ms |
| **Throughput** | ~25 tok/s |
| **Routing** | `vision` tasks |

Only model that demonstrates reliable spatial reasoning on construction documents (e.g., correctly identifies room adjacency relationships). Use for any image-based analysis of floor plans, elevations, details, and schedules.

### Qwen3-Coder-30B-A3B-Instruct (MLX) — Code-Judgment

| Attribute | Value |
|---|---|
| **Repo** | `mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit` (~16 GB) |
| **Runtime** | MLX (`mlx_lm.server`), not Ollama |
| **Role** | Code-quality judgment: dead-code, dedup, type/error audits |
| **TTFT** | ~0.8 s |
| **Throughput** | ~61 tok/s |
| **Benchmarks** | Cleanup-suite **0.850** (7/7 format) · Reasoning-suite 0.464 |

MoE (≈3B active params) → fast and cheap. Top of the cleanup leaderboard among local models and 5× faster than the dense 27B below. Weak on general/arithmetic reasoning — keep it in its lane (code judgment), not multi-step reasoning. Default executor for the overnight MLX cleanup runner.

### Huihui-Qwen3.6-27B-abliterated (MLX) — Reasoning / Uncensored

| Attribute | Value |
|---|---|
| **Repo** | `mlx-community/Huihui-Qwen3.6-27B-abliterated-4.5bit-msq` (~16 GB) |
| **Runtime** | MLX (`mlx_lm.server`); also pulled in Ollama as `huihui_ai/Qwen3.6-abliterated:27b` |
| **Role** | Background/async reasoning + code-quality judgment; abliterated (refusals removed) |
| **TTFT** | ~5 s |
| **Throughput** | ~12 tok/s (MLX) / ~8 tok/s (Ollama) — dense 27B, **slow regardless of runtime** |
| **Benchmarks** | Cleanup **0.937** (6/7 correct) · Reasoning **1.000** thinking-on / 0.764 thinking-off |

Highest reasoning ceiling of any local model tested (perfect 5/5 with thinking enabled) and 2nd on cleanup behind only `qwen2.5-coder:32b`. **Two operating modes — pick deliberately:**

- **Thinking off** (`enable_thinking=false`): ~5–10 s/query, reasoning ~0.76. Use for cleanup/judgment and latency-tolerant reasoning.
- **Thinking on** (`--think`): perfect reasoning but **2–9 minutes per query**. Async/offline only.

MLX is only ~1.6× faster than Ollama here (12 vs 8 tok/s) — the dense architecture, not the runtime, is the bottleneck. The slightly higher cleanup score on MLX (0.937 vs 0.837) is attributable to the higher-precision `4.5bit-msq` quant, within single-run noise. Stable weak spot on `slop_detection` (~0.37) across both runtimes and quants. **Not** for interactive tasks — strictly background/async tier.

> **Gotcha:** Qwen3.x hybrid-thinking models stream reasoning in `delta.reasoning` and the answer in `delta.content`; the `/no_think` *string* is not honored by all builds (notably the 3.6 msq quant). Disable thinking via `chat_template_kwargs={"enable_thinking": false}`, not the system prompt — otherwise the model spends its whole token budget thinking and emits no content (silent 0-score). The MLX benchmark runners handle this automatically.

### NVIDIA Nemotron 3.5 Lightning 30B-A3B (MLX) — Evaluated Specialist

| Attribute | Value |
|---|---|
| **Preferred repo** | `mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit` (~17.8 GB) |
| **Runtime** | MLX (`mlx_lm.server`), not Ollama |
| **Architecture** | 30B total / ~3B active; hybrid Mamba-2 + MoE + attention |
| **Peak memory / speed** | ~17.9 GB; ~75 tok/s in project suites (102.5 tok/s short smoke) |
| **Benchmarks** | Cleanup 0.635 · Codegen 0.837 (30/36) · Reasoning 0.600 no-think / **1.000 think-ON** |
| **Role** | Async think-ON reasoning; promising structured extraction/tool-use candidate |

The 4-bit build fits 64 GB comfortably and beat its tested third-party 6-bit conversion
on codegen and reasoning while running faster. It does **not** replace
Qwen3.6-35B-A3B for everyday no-think coding/cleanup. Thinking defaults on; pass
`chat_template_kwargs={"enable_thinking": false}` except for deliberate reasoning runs.
See `docs/findings.md` (August 12 Nemotron section) for bid-extraction and tool-call results.

## Concurrent Loading

The system can run **one small + one large model** simultaneously in 64GB unified memory:

| Combination | Total VRAM | Status |
|---|---|---|
| qwen2.5:7b + mistral-small:24b | ~38 GB | Confirmed working, 100% GPU |
| qwen2.5:7b + gemma3:12b | ~20 GB | Fits comfortably |
| All three loaded | ~50 GB | Should fit; not yet validated |

Models are kept warm at startup to avoid cold-start penalties.

## Alternates (Benchmarked, Not Active)

Available to pull from Ollama if needed for specific use cases:

| Model | Best For | Trade-off |
|---|---|---|
| **qwen3:30b-a3b** | Coding/reasoning tasks | 500ms TTFT, 58 tok/s, 18GB. MoE. Ignores structured output format instructions — outputs reasoning inline. Use for coding assistance, not pipeline. Requires native Ollama API with `think: false`. |
| **gemma3:4b** | High-volume vision descriptions | Fastest throughput (54 tok/s, 1.3s TTFT) but spatial reasoning errors |
| **qwen2.5:32b** | Cleanest JSON output | Slower than mistral-small (5.1s TTFT, 12 tok/s) but no extra formatting |
| **phi4:14b** | General quality | Solid but slow (2.3s TTFT, 25 tok/s) |

## Not Recommended

| Model | Reason |
|---|---|
| **qwen3:32b** | Slower than mistral-small:24b on both TTFT (~3s) and throughput (11.6 tok/s). No advantage for any task. |
| **deepseek-r1:7b/32b** | Chain-of-thought reasoning inflates TTFT to 13-103s. Only viable for async jobs where latency is irrelevant. |
| **llama3.1:8b** | 41s cold-start on first inference. Normal after warmup but unreliable for on-demand use. |
| **llava:13b** | Fast TTFT but poor construction domain accuracy — fails room identification on blueprints. |
| **qwen2.5vl:7b** | Consumes 52GB VRAM, 25-35s TTFT per image. Hung for 30+ minutes on complex drawings. |
| **llama3.3:70b** | OOM crash — 42GB model exceeds memory when KV cache is allocated. |

## Task Routing Summary

```
User sends request
    │
    ├── chat / query  ──→  qwen2.5:7b     (fast, interactive)
    ├── parse / transform ──→  mistral-small:24b  (accurate, background)
    └── vision  ──→  gemma3:12b    (spatial reasoning, blueprints)
```

## Configuration

Models are set via environment variables or `config.py` defaults:

```
JOIST_LLM_SMALL_MODEL=qwen2.5:7b
JOIST_LLM_LARGE_MODEL=mistral-small:24b
JOIST_LLM_VISION_MODEL=gemma3:12b
JOIST_LLM_PROVIDER=ollama
JOIST_LLM_OLLAMA_BASE_URL=http://localhost:11434/v1
```

Any endpoint accepts a `model` parameter to override routing for one-off requests.

## Cloud Fallback

Tasks requiring 70B+ reasoning capability exceed local hardware. A cloud fallback policy (OpenAI/Anthropic) is needed for:

- Complex multi-step reasoning beyond local model capability
- High-concurrency bursts that saturate local GPU
- Any task where local quality benchmarks fall short of production requirements

The service supports `openai` and `anthropic` providers via the `JOIST_LLM_PROVIDER` setting and corresponding API keys.

## Hardware Requirements

| Resource | Spec |
|---|---|
| **Machine** | Mac Mini M4 |
| **Memory** | 64 GB unified (shared CPU/GPU) |
| **GPU** | Apple Metal acceleration via Ollama |
| **Disk** | ~50 GB for all active + alternate model weights |
| **Runtime** | Ollama (native macOS) |
