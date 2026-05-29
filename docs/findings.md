# LLM Benchmark Findings

Benchmarks run on local hardware to select models for the Joist construction platform's LLM layer.

## Hardware

- Mac Mini M4, 64GB unified memory
- Ollama running natively with Metal GPU acceleration

## Model Recommendations

### Best Small Model: qwen2.5:7b

Use for chat and natural language queries. Best balance of TTFT (629ms), throughput (49.7 tok/s), and output quality. Returns bare JSON without markdown fences — no post-processing needed.

### Best Large Model: mistral-small:24b

Use for document parsing and data transformation. Lowest TTFT among 24b+ models (4,028ms), 16.4 tok/s. Note: adds ISO datetime formatting to JSON output.

### Runner-up Small: gemma3:4b

Highest throughput (70.9 tok/s) and fastest total chat time (8,317ms). Good option for high-volume, latency-tolerant paths where output volume matters more than TTFT.

### Runner-up Large: qwen2.5:32b

Cleanest JSON output (bare, no fences, no extra formatting). Slower than mistral-small at 5,146ms TTFT and 11.8 tok/s, but worth considering for pipelines where output predictability is critical.

### Best Coding/Reasoning Model: Huihui-Qwen3.6-27B-abliterated (2026-05-29)

Top scorer on both the Cleanup-Suite (0.937) and Reasoning-Suite (0.79 no-think / 1.00 thinking), and the only model tested that solves the `regex_inversion` constraint task that hangs every R1-family model. Run no-think (Ollama `think: false` or MLX) for ~40 s interactive latency; enable thinking only for chained-arithmetic tasks. Slow (~12 tok/s MLX, ~7 tok/s Ollama) and has a flaky zero-output cold-start failure — gate with a wall-clock ceiling and retry. See the May 29 Leaderboard Update below for full results. **Prefer `Qwen3-Coder-30B-A3B-Instruct-4bit` (MLX, ~62 tok/s) when throughput matters more than peak accuracy.**

**Prior pick — qwen3:30b-a3b (MoE):** Still solid for coding where verbose reasoning is acceptable. 500ms TTFT, 58 tok/s — 4x faster TTFT and 3.5x faster throughput than mistral-small:24b. Correctly identifies bugs, writes proper Pydantic v2 code, handles construction domain logic. **Not suitable for pipeline structured output** — ignores "return only JSON" instructions and outputs reasoning inline. Requires native Ollama API with `think: false`; the OpenAI-compatible endpoint does not support disabling thinking mode. 18GB VRAM (MoE architecture).

### Not Recommended: qwen3:32b

Slower than mistral-small:24b on both TTFT (~3s) and throughput (11.6 tok/s) despite being larger (20GB). No advantage over existing models for any task category.

### Best Vision Model: gemma3:12b

Use for blueprint image analysis requiring accuracy. Correctly identifies rooms, dimensions, and construction details. Only model that answered spatial Q&A correctly (e.g., "room adjacent to garage" = Laundry). 2.5s avg TTFT, 25 tok/s. Slower than smaller models but worth it for construction document interpretation.

### Vision Runner-up: gemma3:4b

Fastest vision throughput (54 tok/s, 1.3s TTFT). Good for high-volume description tasks where speed matters more than accuracy. Identifies drawing types and major elements but makes spatial reasoning errors on Q&A tasks.

### Multi-Model Memory

qwen2.5:7b (8.2GB) + qwen2.5:32b (30GB) = 38.2GB, both confirmed at 100% GPU via `ollama ps`. The 64GB system can run a small and large model concurrently without swapping. llama3.3:70b (42GB) crashes at inference due to KV cache overhead exceeding available memory.

## Benchmark Results

### Small Models

| Model | Avg TTFT (ms) | Avg Tok/s | Chat Total (ms) | Notes |
|---|---|---|---|---|
| **qwen2.5:7b** | 629 | 49.7 | 26,623 | Best overall small model |
| gemma3:4b | 1,005 | 70.9 | 8,317 | Fastest throughput, lowest TTFT after qwen2.5:7b |
| phi4:14b | 2,251 | 24.6 | 41,344 | Solid quality, slow throughput |
| gemma3:12b | 3,886 | 27.1 | 20,375 | Good quality, high cold-start TTFT |
| llama3.1:8b | 10,766 | 46.1 | 23,893 | Cold-start outlier (41s first prompt, then normal) |
| deepseek-r1:7b | 23,094 | 47.2 | 69,250 | Chain-of-thought makes TTFT 13-32s, unusable for real-time |

### Large Models

| Model | Avg TTFT (ms) | Avg Tok/s | Chat Total (ms) | Notes |
|---|---|---|---|---|
| **mistral-small:24b** | 4,028 | 16.4 | 68,392 | Best large model by TTFT |
| qwen2.5:32b | 5,146 | 11.8 | 89,679 | Strong quality, slower |
| deepseek-r1:32b | 77,247 | 11.1 | 299,268 | Reasoning overhead 58-103s TTFT |

### Qwen3 Models (April 2026)

Benchmarked with `think: false` via native Ollama API, isolated (single model loaded), warm.

| Model | Avg TTFT (ms) | Avg Tok/s | VRAM | Notes |
|---|---|---|---|---|
| **qwen3:30b-a3b** | 500 | 57.7 | 18GB | MoE. Blazing speed, poor instruction following for structured output |
| qwen3:32b | 2,970 | 11.6 | 20GB | Slower than mistral-small:24b on both metrics |

**Coding prompt results (code_function, code_bugfix, code_refactor, code_explain):**

| Model | TTFT Range | Tok/s | Bug Detection | Code Quality |
|---|---|---|---|---|
| qwen3:30b-a3b | 343-580ms | 55-65 | Found all bugs + bonus stud spacing fix | Correct, Pydantic v2 idioms |
| mistral-small:24b | 841-2,925ms | 16-17 | Found both planted bugs | Correct, clean format |
| qwen3:32b | 1,417-4,073ms | 11-12 | Not tested (deprioritized) | N/A |

**Critical finding:** qwen3:30b-a3b ignores format instructions ("Return ONLY valid JSON", "no explanation") and dumps reasoning inline even with `think: false`. The flag suppresses the separate thinking field but the model still reasons in the response body. Makes it unusable for pipeline structured output but valuable for coding/reasoning tasks where verbose output is acceptable.

**Concurrent loading warning:** Running 3 models simultaneously (~52GB) caused catastrophic GPU contention — TTFT inflated 20-100x. Always benchmark with isolated model loading.

### Experimental: WithinUsAI Opus4.7-GODs.Ghost.Codex-4B GGUF (2026-04-24)

Community Qwen3.5-4B code fine-tune from HF (`hf.co/WithinUsAI/Opus4.7-GODs.Ghost.Codex-4B.GGuF:Q8_0`, 4.5 GB). The "Opus" name is marketing — unrelated to Anthropic.

**Packaging gotchas:** The uploader shipped the GGUF with no chat template (`TEMPLATE {{ .Prompt }}`) and a 262K default context. Straight `ollama pull` + chat API produced 0 tokens in 4+ minutes. Fixed by rebuilding with a local Modelfile: ChatML template, `num_ctx 8192`, and `<|im_start|>`/`<|im_end|>`/`<|endoftext|>` stop tokens (tagged `godscodex-4b:q8`).

**Thinking-mode control:** The native-API `think: false` flag is ignored here (the toggle lives in the chat template, which the uploader omitted). A `/no_think` system-message prompt is honored — produces an empty `<think></think>` then the answer.

| Prompt | TTFT (ms) | Total (s) | Tok/s |
|---|---|---|---|
| code_function | 314 | 15.8 | 24.9 |
| code_bugfix | 740 | 31.3 | 24.6 |
| code_refactor | 769 | 11.0 | 24.5 |
| code_explain | 838 | 15.8 | 24.5 |

**Performance:** TTFT 314–838 ms (excellent), ~24.5 tok/s steady. Comparable TTFT to `qwen3:30b-a3b` but ~2.3× slower throughput.

**Code quality issues observed:**
- `code_function` (parse_dimension): used 39.3701 as a mm conversion factor (that's mm-to-feet, not mm-to-inches).
- `code_refactor`: emitted Pydantic v1 `.dict()` instead of v2 `.model_dump()`.
- `code_explain`: several hallucinated critiques — flagged correct formulas as wrong, then proposed the same formula as the fix.
- `code_bugfix`: correctly identified the `=+` vs `+=` planted bug.

**Verdict:** Functional for tight-loop scratch code where speed matters more than correctness, but subtle errors in math and API versions make it unsuitable for the coding tier in joist-llm. `qwen3:30b-a3b` stays the coding recommendation.

### Cleanup-Suite Benchmark (2026-04-24)

Purpose: pick the model to run the 7-track read-only cleanup analysis overnight against `mccully-construction-suite`. Benchmark harness: 5 task-specific prompts authored from real code samples in the target repo, each with a hand-graded gold answer. Scoring weights safety-critical prompts (dead code) at 2×, deduplication/type-inference at 1.5×. See `benchmarks/prompts/cleanup_*.txt` and `benchmarks/prompts/cleanup_gold.json`.

Prompts exercise all seven decisive judgment calls of the protocol: dead-code classification, AI-slop detection, dedup-vs-flag judgment (should NOT merge), type strengthening from caller evidence, try/except audit (mixed bag of 3 handlers), type-consolidation drift detection (StatusUpdateRequest pair with different status type domains), and cycle-break extraction (real `main ↔ routes.jobs` cycle with pure `_dispatch_recovered_job` extractable).

| Rank | Model | Accuracy | JSON format | Fully correct | Total (s) | Avg tok/s |
|---|---|---|---|---|---|---|
| **1** | **qwen2.5-coder:32b** | **0.965** | **7/7** | 6/7 | 80 | 11.4 |
| 2 | mistral-small:24b | 0.785 | 6/7 | 5/7 | 69 | 15.4 |
| 3 | qwen2.5:32b | 0.785 | 7/7 | 5/7 | 77 | 11.2 |
| 4 | codestral:22b | 0.700 | 7/7 | 5/7 | 65 | 17.7 |
| 5 | qwen3:30b-a3b | 0.600 | 4/7 | 4/7 | 167 | 54.6 |

**Winner: `qwen2.5-coder:32b`** for the overnight cleanup assessment pass.

**Tracks 4 and 6 are non-discriminating.** All 5 models correctly classified the type-consolidation FLAG case and the cycle-extraction case. All 5 even named `_dispatch_recovered_job` as the extractable symbol. This means:
- Those two tracks are safe to run with the faster runner-up (mistral-small:24b) if wall-clock matters.
- Model selection for overnight shouldn't be gated on tracks 4/6 — only the discriminating tracks (1, 2, 5, 7) matter.

Safety-critical signals from the losers:

- **`codestral:22b` marked the live function `coefficient_of_variation` as HIGH_REMOVE.** The function has one active caller in the same module. Despite the grep output showing the caller explicitly, codestral declared safe-to-delete. Highest throughput in the matrix (17.2 tok/s), but this is a false-positive pattern that would cause silent live-code deletion.
- **`qwen3:30b-a3b` failed JSON format compliance on 3/5 prompts** — confirms the earlier finding that it dumps inline reasoning even with `think:false` + `/no_think` system message. 53 tok/s is wasted throughput when half the output is unparseable.
- **`qwen2.5:32b` chose FLAG over STRENGTHEN** on the type-inference prompt even though 5 keys were directly evidenced across 2 call sites. Overly conservative.
- **`mistral-small:24b` emitted `"KEEP + flag"`** for handler A in the error-audit prompt — a hybrid not in the allowed enum. Semantically close but breaks strict format compliance.

qwen2.5-coder's only non-perfect result was slop detection (score 0.65): it found both true-positive slop lines (recall 1.0) but added a third line (the block-header comment on line 39) that the gold didn't flag. That's the safe failure mode — over-flagging goes to `.cleanup/track-N-flagged.md` for human review, never causes a bad delete.

**Throughput sanity check for overnight run:** at ~11.4s per assessment, ~350 per-file assessments across 7 tracks = ~66min of inference. Leaves margin for per-track aggregation steps.

**Per-track discrimination matrix** (✓ = correct, ✗ = wrong, F = format fail):

| Track | qwen2.5-coder | mistral | qwen2.5:32b | codestral | qwen3 |
|---|---|---|---|---|---|
| 1. dead code (2×) | ✓ | ✓ | ✓ | ✗ | ✓ |
| 2. slop | 0.65 | 0.35 | 0.35 | ✗ | F |
| 3. dedup | ✓ | ✓ | ✓ | ✓ | ✓ |
| 4. type consolidation | ✓ | ✓ | ✓ | ✓ | ✓ |
| 5. type strengthening | ✓ | ✓ | ✗ | ✓ | F |
| 6. cycle break | ✓ | ✓ | ✓ | ✓ | ✓ |
| 7. error audit | ✓ | ✗ | ✓ | ✓ | F |

Only tracks **1, 2, 5, 7** discriminate between candidates. Tracks 3, 4, 6 are shared skills across all 5 models. Per-track model routing could use mistral-small (35% faster) for tracks 3/4/6 and qwen2.5-coder for 1/2/5/7 — saves perhaps 15-20 min but adds model-swap overhead. Single-model default is simpler to audit and the winner.

**Models rejected from further consideration:** `codestral:22b` (unsafe on dead-code judgment despite good format compliance — declares a live function HIGH_REMOVE), `qwen3:30b-a3b` (format-compliance failures on 3/7 prompts dominate its speed advantage for this workload).

### Reasoning-Suite Benchmark (2026-04-24)

Purpose: test whether chain-of-thought reasoning models justify their latency over the non-reasoning cleanup winner (Qwen3-30B-A3B-Instruct), on a task profile where cleanup judgment couldn't discriminate them. Harness: 5 task-specific prompts exercising chained arithmetic, multi-hop trace-following, constraint satisfaction (regex inversion), symbolic loop reasoning (off-by-one), and backward reasoning (code-path analysis). See `benchmarks/prompts/reasoning_*.txt` and `benchmarks/prompts/reasoning_gold.json`. Runner: `benchmarks/run_reasoning_mlx.py`. All models served via `mlx_lm.server` through the MPI-bypass wrapper.

| Rank | Model | Accuracy | Fully correct | Total | Avg tok/s |
|---|---|---|---|---|---|
| **1** | **mlx-community/QwQ-32B-4bit** | **0.786** | 4/5 | 18.7 min | 10.9 |
| 2 | mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit | 0.700 | 3/5 | **7.7 s** | 61.8 |
| 3 | mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit | 0.679 | 3/5 | 17.1 min | 11.7 |
| 3 | mlx-community/DeepSeek-R1-Distill-Llama-70B-4bit | 0.679 | 3/5 | 34.5 min | 5.3 |

**Per-prompt discrimination matrix:**

| Prompt | Qwen3 (no reason) | QwQ-32B | DS-R1-Qwen-32B | DS-R1-Llama-70B |
|---|---|---|---|---|
| bid_arithmetic (chained math) | 0.00 / 0.7 s | 1.00 / 78.6 s | 1.00 / 51.5 s | 1.00 / 146.2 s |
| stack_trace (root-cause pick) | 1.00 / 1.4 s | 1.00 / 47.9 s | 1.00 / 45.5 s | 1.00 / 115.8 s |
| regex_inversion (constraints) | 0.60 / 3.3 s | **0.00 / 13.9 min HANG** | **0.00 / 13.9 min HANG** | **0.00 / 25.6 min HANG** |
| off_by_one (loop bug) | 1.00 / 0.9 s | 1.00 / 48.8 s | 0.50 / 56.6 s | 0.50 / 165.2 s |
| code_path (backward reasoning) | 1.00 / 1.3 s | 1.00 / 109.5 s | 1.00 / 40.6 s | 1.00 / 105.1 s |

Three decisive findings:

1. **Both DeepSeek-R1 distills tied at 0.679 — *below* the non-reasoning Qwen3 baseline.** Scaling 32B → 70B did not help; the 70B was just slower.
2. **Every R1-family model hung on regex_inversion identically.** QwQ-32B: 14 min / 0 visible tokens. DS-R1-Qwen-32B: 14 min / 0 tokens. DS-R1-Llama-70B: 25.6 min / 0 tokens. Qwen3 non-reasoning answered the same prompt in 3.3 s at 0.60 partial credit. This is an architectural pathology of R1-style reasoning on constraint-satisfaction tasks with no obvious reduction step, not a parameter-count problem.
3. **QwQ wins only because DS-R1 distills also missed off_by_one.** The two prompts that discriminate between reasoning and non-reasoning (bid_arithmetic and regex_inversion) point in opposite directions — reasoning wins arithmetic decisively, loses constraint satisfaction decisively. Net weighted score depends entirely on which prompt is weighted higher.

**Production verdict for joist-llm routing:**

- **Qwen3-30B-A3B-Instruct-2507-4bit remains the default.** 150× less latency (7.7 s vs 18.7 min) for ~10% less accuracy is the right tradeoff for any workload that doesn't require multi-step reasoning. Already selected for cleanup; no change.
- **QwQ-32B earns a narrow niche** for chained-arithmetic tasks only (bid-sheet computation, load rollup), *gated on*: (a) per-prompt wall-clock ceiling ~60–90 s, (b) treat zero-output as a failure signal, never wait to max_tokens, (c) never routed to constraint-satisfaction tasks.
- **DeepSeek-R1 distills (32B and 70B) rejected.** Neither clears the Qwen3 baseline; 70B is the worst choice on this hardware (lowest tok/s, identical accuracy to 32B).

The 70B-on-MLX feasibility test succeeded — model loaded (38 GB, RSS ~41 GB), served correctly, ran 4/5 prompts to completion at 5.3 tok/s. But parameter count did not buy accuracy on this workload.

### May 29 Leaderboard Update: Qwen3.6-abliterated:27b leads both suites (2026-05-29)

Re-ran the Cleanup-Suite (7 tracks) and Reasoning-Suite (5 tasks) harnesses adding `Huihui-Qwen3.6-27B-abliterated` (`huihui_ai/Qwen3.6-abliterated:27b` on Ollama; `mlx-community/Huihui-Qwen3.6-27B-abliterated-4.5bit-msq` on MLX). It is the new top scorer on **both** suites and is the **only model tested that solves `regex_inversion`** — the constraint-satisfaction task that hung every R1-family model (Apr 24) and that Qwen3-Coder fails outright.

**Cleanup-Suite (MLX, 7 tracks, weighted):**

| Rank | Model | Accuracy | JSON format | Fully correct | Total (s) | Avg tok/s |
|---|---|---|---|---|---|---|
| **1** | **Huihui-Qwen3.6-27B-abliterated-4.5bit** | **0.937** | **7/7** | 6/7 | 76 | ~12 |
| 2 | Qwen3-Coder-30B-A3B-Instruct-4bit | 0.850 | 7/7 | 5/7 | **15** | ~62 |

Abliterated's only miss was slop detection (0.37, precision 0.5 / recall 1.0) — the *safe* over-flagging failure mode, same as the Apr 24 winner. Qwen3-Coder missed both slop (0.00, precision 0.12) and error_audit (0.67). Ollama run of the abliterated model scored 0.837 (5/7) at 107 s — MLX is both faster and more accurate for this model.

**Reasoning-Suite (5 tasks, weighted):**

| Rank | Model | Accuracy | Fully correct | Total | Avg tok/s |
|---|---|---|---|---|---|
| **1** | **Huihui-Qwen3.6-27B-abliterated** (MLX, thinking ON) | **1.000** | 5/5 | 19.9 min | ~11 |
| 2 | Huihui-Qwen3.6-27B-abliterated (Ollama, no-think) | 0.786 | 4/5 | **43.5 s** | ~7 |
| 3 | Huihui-Qwen3.6-27B-abliterated (MLX, no-think) | 0.764 | 3/5 | 35.4 s | ~11 |
| 4 | Qwen3-Coder-30B-A3B-Instruct-4bit | 0.464 | 2/5 | **9.2 s** | ~62 |

**Per-prompt (abliterated):**

| Prompt | MLX think-ON | Ollama no-think | MLX no-think | Qwen3-Coder |
|---|---|---|---|---|
| bid_arithmetic (chained math) | 1.00 / 199 s | 0.00 / 4.5 s | 0.00 / 4.9 s | 0.00 / 3.6 s |
| stack_trace (root-cause pick) | 1.00 / 133 s | 1.00 / 10.4 s | 1.00 / 8.5 s | 1.00 / 1.4 s |
| regex_inversion (constraints) | **1.00 / 538 s** | **1.00 / 11.1 s** | 0.90 / 7.7 s | 0.00 / 1.8 s (fmt fail) |
| off_by_one (loop bug) | 1.00 / 208 s | 1.00 / 7.2 s | 1.00 / 5.9 s | 0.50 / 1.1 s |
| code_path (backward reasoning) | 1.00 / 116 s | 1.00 / 10.4 s | 1.00 / 8.5 s | 1.00 / 1.3 s |

Two decisive findings:

1. **Thinking mode buys the perfect score but at catastrophic latency.** The MLX think-ON run got 5/5 but TTFT spiked to 199 s / 538 s on individual prompts (~20 min total). With thinking suppressed (Ollama / MLX no-think) it lands 76–79% in well under a minute — still beating the prior QwQ-32B leader (0.786) without the R1 hang. The only prompt thinking flips is `bid_arithmetic` (chained math), consistent with the Apr 24 finding that reasoning wins arithmetic decisively.
2. **It cracks `regex_inversion` where every R1 model hung.** Both Ollama and think-ON MLX score 1.0; no-think MLX scores 0.90. This is the constraint-satisfaction task that burned 14–26 min / zero output on QwQ-32B and both DeepSeek-R1 distills. Abliterated gets reasoning-grade results without the architectural pathology.

**Flaky cold-start caveat.** One MLX cleanup run (`cleanup-suite-mlx-20260529-084003.json`) scored 0.0 — all 7 prompts emitted **zero output tokens** at ~91 s each. The immediate rerun (`084507`) scored 0.937. Apply the same guard set as the R1 models: per-prompt wall-clock ceiling, treat zero-output as failure, and retry on hang.

**Updated production verdict:**

- **Reasoning default → `Huihui-Qwen3.6-27B-abliterated`.** Best accuracy and the only model that handles constraint satisfaction. Run no-think for interactive latency (~40 s, 0.79); enable thinking only for chained-arithmetic tasks where the 0.00→1.00 jump justifies the ~3–9 min wall-clock, gated on the zero-output failure guard.
- **Coding/cleanup → `Huihui-Qwen3.6-27B-abliterated` for accuracy (0.937)**; keep `Qwen3-Coder-30B-A3B-Instruct-4bit` (0.850) when throughput matters — it is ~5× faster (~62 vs ~12 tok/s).

Result files: `benchmarks/results/cleanup-suite-mlx-20260529-084507.json`, `cleanup-suite-mlx-20260529-084626.json`, `reasoning-suite-mlx-20260529-{084552,090959}.json`, `reasoning-suite-ollama-20260529-082144.json`.

### 70B (original)

llama3.3:70b: OOM crash — 42GB model exceeds available memory when KV cache is allocated. Cannot run on this hardware. (Note: superseded for the MLX runtime — DeepSeek-R1-Distill-Llama-70B-4bit does load and run via `mlx_lm.server`; see Reasoning-Suite Benchmark above.)

### Vision Models

| Model | Avg TTFT (ms) | Avg Tok/s | Describe Quality | Extract Score | Notes |
|---|---|---|---|---|---|
| **gemma3:12b** | 2,501 | 25.0 | Identifies rooms, types, labels | 0.0 (no raw JSON) | Best accuracy, correct Q&A |
| gemma3:4b | 1,304 | 54.2 | Identifies types, major elements | 0.0 (no raw JSON) | Fastest, spatial errors |
| llava:13b | 1,198 | 27.8 | Type ID only, misses room names | 0.0 (no raw JSON) | Fast TTFT, lowest quality |
| qwen2.5vl:7b | 25,000+ | 35.2 | Good detail when it completes | 0.0 (no raw JSON) | Impractically slow on large blueprints |

**Key findings:**
- No model returned raw JSON for structured extraction — all wrapped in markdown fences or returned prose. The scoring pipeline needs a JSON-stripping preprocessor.
- qwen2.5vl:7b processes images at native resolution, consuming 52GB VRAM and taking 25-35s TTFT per image. It hung for 30+ minutes on complex detail sheets and could not complete the full benchmark.
- gemma3:12b is the only model that correctly identified the laundry room adjacent to the garage, demonstrating better spatial reasoning on construction drawings.
- All models correctly identify drawing types (floor plan, elevation, detail, etc.) in describe prompts.

## Architecture Decisions

**Two-tier routing:** Route user-facing chat and NL queries to qwen2.5:7b (fast TTFT, good quality). Route background jobs like document parsing and data transformation to mistral-small:24b or qwen2.5:32b.

**Avoid reasoning models for structured output:** deepseek-r1 variants produce `<think>...</think>` blocks before JSON output, inflating TTFT to 13-103 seconds. qwen3 models default to thinking mode (77-287s TTFT); disabling via `think: false` on native Ollama API recovers speed but the 30b-a3b MoE still dumps reasoning inline, ignoring format constraints.

**Qwen3 thinking mode:** Only controllable via native Ollama API (`/api/chat` with `"think": false`). The OpenAI-compatible endpoint (`/v1/chat/completions`) ignores `extra_body` parameters. The benchmark runner supports `--no-think` flag for this.

**JSON parsing:** All 9 models returned parseable JSON for all structured prompts (9/9). Strip markdown fences defensively — most models don't add them, but phi4 and others occasionally do.

**Cold-start handling:** llama3.1:8b has a 41s cold-start on first inference after load, then returns to normal (~10s TTFT). Keep models warm if using llama3.1.

**Concurrent model loading:** 64GB allows one small + one large model in VRAM simultaneously. Design the service to pre-load both at startup rather than swapping.

**Vision model selection:** gemma3:12b for accuracy-critical blueprint analysis (spatial reasoning, room identification). gemma3:4b for bulk description tasks where throughput matters. Avoid qwen2.5vl:7b — native resolution processing consumes 52GB VRAM and causes 25-35s TTFT on construction drawings. llava:13b has fast TTFT but poor construction domain accuracy.

**Vision extraction preprocessing:** All tested models wrap structured output in markdown code fences. Add a fence-stripping step before JSON parsing in the extraction pipeline.

## Known Limitations

- Vision extraction scoring shows 0.0 across all models because they wrap JSON in markdown fences. A preprocessing step to strip fences before scoring would give more accurate quality metrics.
- qwen2.5vl:7b could not complete the full benchmark — impractically slow on large blueprint images at native resolution.
- Benchmarks used synthetic prompts. Real-world construction domain prompts (RFIs, submittals, change orders) may shift relative quality rankings.
- 70B models are not viable on this hardware. Cloud fallback needed for any task that requires a larger reasoning model.
- deepseek-r1 models are only useful for offline/async jobs where latency doesn't matter and reasoning quality justifies the wait.
- Throughput numbers reflect single-request load. Concurrent request behavior under API server load is not characterized.

## Next Steps

1. Add JSON fence-stripping preprocessor to vision extraction scoring for more accurate quality metrics.
2. Validate qwen2.5:7b and mistral-small:24b on real Joist domain prompts (RFIs, submittals, daily reports).
3. Implement the two-tier routing layer in the FastAPI service (text: qwen2.5:7b, vision: gemma3:12b).
4. Add a model warm-up call at service startup to eliminate cold-start latency.
5. Define a cloud fallback policy for tasks that exceed local model capability.
6. Test vision models with lower-resolution images (100 DPI) to reduce TTFT for real-time use cases.
