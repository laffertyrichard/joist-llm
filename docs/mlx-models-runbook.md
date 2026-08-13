# MLX Models Runbook — Mac Mini M4 / 64 GB

What's cached locally and how to run it through the terminal. All models live in
`~/.cache/huggingface/hub/` and run via the **uv-tool** `mlx_lm` (not anaconda's python).
Last verified 2026-08-12.

## Stand-up: three ways

**1. One-shot prompt** (quickest check):
```bash
mlx_lm.generate --model <repo-id> \
  --chat-template-config '{"enable_thinking": false}' \
  --prompt "your question" --max-tokens 512
```

**2. Interactive REPL:**
```bash
mlx_lm.chat --model <repo-id>          # note: no thinking toggle — see gotcha below
```

**3. OpenAI-compatible server** (for chatting / API use). Anaconda ships MPICH, which
crashes the stock `mlx_lm.server` at startup, so use the repo's no-MPI wrapper:
```bash
cd ~/projects/joist-llm && \
"$HOME/.local/share/uv/tools/mlx-lm/bin/python" \
  benchmarks/_mlx_server_no_mpi.py --model <repo-id> --port 8082
```
Then query it:
```bash
curl -s http://localhost:8082/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model":"<repo-id>",
  "messages":[{"role":"user","content":"your question"}],
  "max_tokens":800,
  "chat_template_kwargs":{"enable_thinking":false}
}' | python3 -c "import sys,json;print(json.load(sys.stdin)['choices'][0]['message']['content'])"
```

### Two gotchas that bite every time
- **Thinking mode is default-ON** for Qwen3.x, Gemma-4, and Nemotron 3.5. It emits `<think>` / `<|channel>thought`
  blocks that eat your whole `max_tokens` before answering. Disable with
  `enable_thinking:false` at the **chat-template** layer (`--chat-template-config` or
  `chat_template_kwargs`), NOT `generate()`. The `/no_think` string is ignored by some quants.
  (Leave it ON for the R1/QwQ reasoning models — that's the point of them.)
- **Use the uv-tool python for the server** (`$HOME/.local/share/uv/tools/mlx-lm/bin/python`).
  Anaconda's `python3` has a broken `mlx` and MPICH that SIGABRTs the server.

### Speed expectation
Base M4 Mini ≈ 120 GB/s bandwidth. Dense 27–32B ≈ 8–14 tok/s; older A3B/A4B MoEs
≈ 15–70 tok/s depending on architecture; 70B ≈ 4–8 tok/s. Nemotron 3.5's hybrid
Mamba/MoE architecture measured ~75 tok/s in the project suites (4-bit), so do not apply
the older 15–25 tok/s estimate to it. Published figures are usually M4 **Max**, ~4×
faster — discount unverified numbers.

## Inventory & best use

### Chat / reasoning — daily drivers
| Model (repo-id) | Size | Best use |
|---|---|---|
| **`mlx-community/Huihui-Qwen3.6-27B-abliterated-4.5bit-msq`** | 16 GB | **Primary uncensored chat/reasoning.** Refusals removed, highest reasoning ceiling of the local set. ~14 tok/s. The keeper. |
| `mlx-community/Qwen3.6-27B-4bit` | 15 GB | Newest dense flagship (Apr 2026), strong general + coding, censored. Fast-ish dense. |
| `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit` | 16 GB | MoE (3B active) → **fastest general chat**. Reach for this when latency matters. |
| `mlx-community/Qwen3-32B-4bit` | 17 GB | Dense general. Slower than the MoE for similar quality — situational. |

### Coding
| Model | Size | Best use |
|---|---|---|
| `mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit` | 16 GB | MoE code model → **fast code-judgment / cleanup**. Repo's overnight cleanup executor. |
| `mlx-community/Qwen2.5-Coder-32B-Instruct-4bit` | 17 GB | Dense coder, top code quality of the local set; slower than the MoE. |

### Reasoning (thinking-on, async/offline)
| Model | Size | Best use |
|---|---|---|
| `mlx-community/Qwen3.6-35B-A3B-4bit` | 19 GB | Everyday MoE all-rounder; stronger no-think coding/cleanup than Nemotron. |
| **`mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit`** | 17.8 GB | Hybrid Mamba/MoE; 1.0 on the 5-task think-ON suite, ~75 tok/s no-think. Promising tool calls; not the coding leader. |
| `Vontra/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-6bit` | 25.7 GB | Third-party 6-bit conversion; slower, with no compelling gain in this single pass. |
| `mlx-community/QwQ-32B-4bit` | 17 GB | Dedicated reasoning model, chain-of-thought. |
| `mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit` | 17 GB | R1-distilled reasoning; math/logic. |
| `mlx-community/DeepSeek-R1-Distill-Llama-70B-4bit` | 37 GB | Heaviest reasoner; highest ceiling but ~4–8 tok/s. Async only. |

### Vision / OCR / multimodal
| Model | Size | Best use |
|---|---|---|
| `mlx-community/Kimi-VL-A3B-Thinking-2506-6bit` | 13 GB | Vision + reasoning (MoE). Image analysis with thinking. |
| `mlx-community/olmOCR-7B-0725-8bit` | 8.8 GB | Document OCR (higher accuracy). |
| `mlx-community/dots.ocr-8bit` | 4.1 GB | Lightweight/fast OCR. |
| `divinetribe/gemma-4-31b-it-abliterated-4bit-mlx` | 16 GB | Gemma-4 multimodal, **abliterated**; blueprint/vision + uncensored text. |
| `mlx-community/gemma-4-26b-a4b-it-4bit` | 15 GB | Gemma-4 MoE (4B active) — fast multimodal. |
| `mlx-community/gemma-4-31B-it-qat-4bit` | 27 GB | Gemma-4 dense base (QAT). Heaviest/slowest tested (~8.5 tok/s) — prefer the abliterated or MoE gemma above. |

### Large / long-context / specialist
| Model | Size | Best use |
|---|---|---|
| `mlx-community/Llama-3.3-70B-Instruct-4bit` | 37 GB | Big general/instruct. Fits 64 GB but tight with KV cache; slow. Cloud-fallback replacement. |
| `mlx-community/Kimi-Linear-48B-A3B-Instruct-4bit` | 26 GB | MoE w/ linear attention → **long-context** work, memory-efficient at length. |

### Embeddings (not chat)
| Model | Size | Best use |
|---|---|---|
| `BAAI/bge-small-en-v1.5` | 128 MB | Text embeddings / retrieval. |
| `sentence-transformers/all-MiniLM-L6-v2` | 87 MB | Lightweight embeddings. |

## Quick picks
- **Uncensored chat, right now** → `Huihui-Qwen3.6-27B-abliterated-4.5bit-msq` (server on 8082).
- **Fast general** → `Qwen3-30B-A3B-Instruct-2507-4bit`.
- **Code cleanup** → `Qwen3-Coder-30B-A3B-Instruct-4bit`.
- **Hard reasoning, thinking enabled** → `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit` (fastest measured 1.0 row); keep guards/timeouts.
- **Uncensored + vision** → `divinetribe/gemma-4-31b-it-abliterated-4bit-mlx`.

## Scan notes
See `docs/local-model-scan-2026-07-16.md` for the newest-model landscape scan. Takeaways:
the two abliterated upgrade leads were dead ends — the 80B-A3B MLX repo doesn't exist (404),
and the AEON-Ultimate 27B is gated + questionable provenance (skipped). The Huihui-Qwen3.6-27B
already in use remains the best local abliterated model.
