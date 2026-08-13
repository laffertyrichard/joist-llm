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

Top scorer on both the Cleanup-Suite (0.937) and Reasoning-Suite (0.79 no-think / 1.00 thinking), and the only model tested that solves the `regex_inversion` constraint task that hangs every R1-family model. Run no-think (Ollama `think: false` or MLX) for ~40 s interactive latency; enable thinking only for chained-arithmetic tasks. Slow (~12 tok/s MLX, ~7 tok/s Ollama) and has a flaky zero-output cold-start failure — gate with a wall-clock ceiling and retry. See the May 29 Leaderboard Update below for full results. **For fast cleanup, prefer `Kimi-Linear-48B-A3B-Instruct-4bit` (MLX, 0.900, ~62 tok/s) — near-abliterated accuracy at ~5× the speed; it tops the same speed tier as `Qwen3-Coder-30B-A3B-Instruct-4bit` (0.850, ~62 tok/s).** Reach for abliterated only when peak accuracy or hard reasoning (constraint satisfaction, chained arithmetic) is required — none of the fast MoEs clear its no-think reasoning score (0.764). See May 29 Leaderboard Update #2 below. **Update (May 30): the abliteration adds almost nothing — stock `Qwen3.6-27B-4bit` ties it on codegen (0.971), edges it on no-think reasoning (0.786, also solving `regex_inversion`), and trails only on the cleanup `error_audit` track (0.865 vs 0.937, partly the 4bit-vs-4.5bit quant gap). Prefer stock unless you need uncensored outputs. See May 30 Baseline below.**

### New everyday pick: Qwen3.6-35B-A3B (MoE, 2026-05-30)

The dense 27B's MoE sibling (`mlx-community/Qwen3.6-35B-A3B-4bit`, 35B total / ~3B active) is the best all-rounder we've tested: **new cleanup leader (0.965 — beats the dense 27B and the abliterated 4.5bit)**, codegen 0.943 (within 0.03 of dense), reasoning 0.764 with `regex_inversion` solved (no R1 think-loop) — all at **~57–67 tok/s, ~5× the dense 27B's ~12–13**. Footprint ~19 GB. Reserve the dense 27B for the last ~0.03 of codegen accuracy; reserve abliterated for uncensored output or when one thinking pass must cover *both* arithmetic and constraint satisfaction. The MoE's own think-ON rescues chained arithmetic (`bid_arithmetic` 0→1.0) but **runs away to zero output on `regex_inversion`** — so enable its thinking only for arithmetic, never for constraint/regex tasks. Untested axis: multi-file/agentic/SWE-bench. See the May 30 MoE section below.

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

### May 29 Leaderboard Update #2: Gemma 4, Llama 3.3 70B, Kimi-Linear (MLX, 2026-05-29)

Evaluated three models against the existing Cleanup-Suite (7 tracks) and Reasoning-Suite (5 tasks) on MLX. Skipped as already-benchmarked: **Qwen2.5-Coder-32B** (`Qwen2.5-Coder-32B-Instruct-4bit`, cleanup) and **DeepSeek-R1 32B** (= `DeepSeek-R1-Distill-Qwen-32B-4bit`, reasoning). Llama 4 Scout 109B was deferred (≈55 GB resident is the OOM regime on 64 GB).

Model identity notes: "Gemma 4 26B" resolves to the official MoE **`gemma-4-26b-a4b-it-4bit`** (26B total / **4B active**). "Llama 3.3 70B" here is the **base instruct** `Llama-3.3-70B-Instruct-4bit` — distinct from the R1 *distill* tested above, and it loads/serves on MLX (~41 GB RSS) despite the Ollama OOM. **Kimi-Linear-48B-A3B-Instruct-4bit** (MoE 48B / 3B active, novel linear attention) is the only Kimi flagship-adjacent model that fits 64 GB; K2/K2.5/K2.6 (1T MoE) do not.

**Cleanup-Suite (MLX, 7 tracks, weighted) — new rows merged with May-29 baselines:**

| Rank | Model | Accuracy | JSON | Correct | Avg tok/s |
|---|---|---|---|---|---|
| **1** | Huihui-Qwen3.6-27B-abliterated-4.5bit | **0.937** | 7/7 | 6/7 | ~12 |
| **2** | **Kimi-Linear-48B-A3B-Instruct-4bit** | **0.900** | 7/7 | 6/7 | **~62** |
| 3 | Llama-3.3-70B-Instruct-4bit | 0.885 | 7/7 | 5/7 | ~5.5 |
| 4 | gemma-4-26b-a4b-it-4bit (no-think) | 0.865 | 7/7 | 5/7 | ~57 |
| 5 | Qwen3-Coder-30B-A3B-Instruct-4bit | 0.850 | 7/7 | 5/7 | ~62 |

**Reasoning-Suite (MLX, 5 tasks, weighted) — new rows merged with May-29 baselines:**

| Model | Accuracy | Correct | Avg tok/s | Notes |
|---|---|---|---|---|
| Huihui-Qwen3.6-27B-abliterated (think-ON) | 1.000 | 5/5 | ~11 | ~20 min total |
| Huihui-Qwen3.6-27B-abliterated (no-think) | 0.764 | 3/5 | ~11 | |
| gemma-4-26b-a4b-it (no-think) | 0.64–0.76 | 3/5 | ~54 | run-to-run variance; see below |
| Llama-3.3-70B-Instruct | 0.571 | 3/5 | ~5.3 | concise, no hang |
| Kimi-Linear-48B-A3B-Instruct | 0.529 | 2/5 | **~65** | fastest; whole suite in ~6 s |
| Qwen3-Coder-30B-A3B-Instruct | 0.464 | 2/5 | ~62 | |
| gemma-4-26b-a4b-it (**think-ON**) | 0.214 | 1/5 | ~52 | **pathological — avoid** |

**Reasoning prompt-parity caveat.** The runner's `_pick_system_prompt` hands the qwen3-family (including abliterated — `"qwen3.6"` matches the `"qwen3"` substring) the JSON-only `QWEN3_SYSTEM` ("/no_think … return ONLY a single JSON object"), while Gemma/Llama/Kimi fall through to the step-by-step `REASONING_SYSTEM` ("Think through the problem carefully…"). So the no-think rows are **not** strictly apples-to-apples on the system prompt — that prompt difference is exactly why Gemma solved `bid_arithmetic` (reasoning in-content) and abliterated did not. The headline (abliterated leads, none of the new models clear 0.764) survives because the step-by-step prompt, if anything, *favors* the new models on arithmetic and they still fall short overall; matched prompting would only widen the gap. max_tokens was held at parity (8192).

**Per-model verdicts:**

- **Kimi-Linear-48B-A3B — best new model; recommend for fast cleanup.** 0.900 cleanup at ~62 tok/s is near-abliterated accuracy (0.937) at ~5× the speed, matching Qwen3-Coder's throughput but +0.05 accuracy — and it is the only model that scored a perfect `error_audit` (the discriminating track Gemma and Llama both missed). Its only cleanup miss is slop detection (precision 0.18, recall 1.0 — extreme but *safe* over-flagging). Reasoning is weak (0.529): like other non-reasoning instruct models it fails chained arithmetic, but it handles `regex_inversion` partially (0.8) without the R1 hang and never rambles. Not a thinking model. **Setup gotchas:** custom arch requires `--trust-remote-code` (now passed by both runners) plus `tiktoken` + `blobfile` in the mlx-lm tool env (`uv tool install mlx-lm --with tiktoken --with blobfile`).
- **gemma-4-26b-a4b — usable for fast cleanup no-think; do NOT enable thinking.** No-think cleanup 0.865 at ~57 tok/s (beats Qwen3-Coder). It is a hybrid thinking model that **defaults to thinking ON** and honors `chat_template_kwargs={"enable_thinking": false}`. With thinking on, the 1024-token cleanup budget is consumed entirely by reasoning → zero JSON (first run scored 0.35, 5/7 prompts at 0 output tokens; the runners now disable thinking for `gemma-4`). Reasoning think-ON is worse: **0.214**, 4/5 prompts run away to the token cap (~160 s) with zero final answer. No-think reasoning is variable (0.64–0.76) and prone to a token-cap runaway on `off_by_one` under the step-by-step system prompt; it does uniquely solve `bid_arithmetic` no-think by reasoning in-content (where abliterated no-think scores 0.0). Cleanup `error_audit` miss (0.33) was **under-detection** (answered all-KEEP, so the two REMOVE-worthy handlers were missed) — pure false-negatives. By this doc's convention that is the *conservative/safe-but-ineffective* failure (it never proposes deleting a live handler, unlike codestral's unsafe REMOVE-on-live-code), so it costs cleanup coverage but is not a removal risk.
- **Llama-3.3-70B-Instruct (base) — strong cleanup accuracy, not worth the speed.** 0.885 cleanup (7/7 format) but ~5.5 tok/s — ~10× slower than Kimi-Linear/Qwen3-Coder for no accuracy gain. Reasoning 0.571 (weakest no-think), concise answers, no hang on `regex_inversion`. For short-prompt cleanup it is hard to justify over the 3B-active MoEs that match or beat it; the one use case it was earmarked for — high-quality RAG synthesis — is **not** what these suites measure, so this is not a verdict against it for that workload.

Two decisive takeaways: (1) **Kimi-Linear-48B-A3B is the new fast-cleanup pick** — promote it alongside Qwen3-Coder; it dominates Qwen3-Coder on the same speed tier. (2) **Reasoning ranking is unchanged** — abliterated still leads; none of the three new models clears its no-think 0.764, and all three (like every non-reasoning instruct model) fail chained arithmetic when answering bare.

**Scope of these verdicts:** both suites are short-prompt tests (cleanup judgment, 5 reasoning tasks). They do **not** measure the use cases the candidates were nominally for — RAG synthesis (Llama 70B), full-codebase / long-context (Llama 4 Scout), or Kimi-Linear's headline linear-attention long-context throughput. The Kimi-Linear recommendation here is for short-prompt cleanup specifically; its long-context advantage is untested. A long-context suite would be needed to evaluate those claims.

Result files: `benchmarks/results/cleanup-suite-mlx-20260529-{101302 (gemma no-think),103344 (llama),121941 (kimi)}.json`, `reasoning-suite-mlx-20260529-{101803 (gemma no-think 4096),104250 (gemma no-think 8192),103039 (gemma think-ON),103531 (llama),122014 (kimi)}.json`. Diagnostic (thinking-budget failure): `cleanup-suite-mlx-20260529-101006.json`.

### May 29 Codegen-Suite: execution-based, the first direct code-*generation* measurement (2026-05-29)

The cleanup and reasoning suites measure code *judgment* and reasoning — never code *writing* (hard routing line #1). This suite closes that gap: each model is asked to write/fix/refactor Python, and its output is **executed against a hidden test battery**. Score = fraction of cases passing (pass@1, greedy `temperature=0` for reproducibility). No human grading, no LLM-judge. Harness: `benchmarks/run_codegen_mlx.py` + `benchmarks/codegen_tasks.py`; prompts `benchmarks/prompts/code_*.txt`. Every task ships a known-good reference implementation that scores 1.0 against its own battery before any model is trusted (guards against a wrong gold mis-scoring everyone), and the scorer is negative-control verified (buggy code → 0.25, naive interval-sum → 0.60, infinite loop → timeout/0.0, no-Pydantic refactor capped at 0.70).

Five tasks (36 hidden cases total): `code_function` (synthesize `parse_dimension`, 7), `code_bugfix` (fix planted bugs in `calculate_takeoff`, 4), `code_refactor` (rewrite `validate_submittal` with Pydantic — behavior battery + AST check that `pydantic.BaseModel` is actually used, 7), `code_studs` (off-by-one on-center stud count, 8), `code_schedule_overlap` (inclusive interval union, 10). Run on the six candidates the proxy data flagged as possibly matching/beating Qwen3-Coder. **All no-think** (the only apples-to-apples basis vs Qwen3-Coder, which is not a thinking model); gemma-4 force-locked no-think.

**Codegen-Suite leaderboard (MLX, no-think, pass@1):**

| Rank | Model | Accuracy | Tests | Fully correct | tok/s | Total (s) |
|---|---|---|---|---|---|---|
| **1** | **gemma-4-26b-a4b-it (no-think)** | **0.971** | 35/36 | 4/5 | **~59** | 37 |
| **1** | **Huihui-Qwen3.6-27B-abliterated (no-think)** | **0.971** | 35/36 | 4/5 | ~13 | 140 |
| 3 | **Kimi-Linear-48B-A3B-Instruct** | **0.901** | 32/36 | 2/5 | **~72** | 20 |
| 4 | Qwen3-Coder-30B-A3B-Instruct *(baseline)* | 0.881 | 31/36 | 2/5 | ~70 | 19 |
| 5 | Qwen2.5-Coder-32B-Instruct *(current cleanup champ)* | 0.874 | 31/36 | 3/5 | ~11.5 | 82 |
| 6 | Llama-3.3-70B-Instruct | 0.871 | 30/36 | 3/5 | ~5.5 | 177 |

**Per-task matrix (passed/total):**

| Task | Qwen2.5-Coder | Qwen3-Coder | Kimi-Linear | abliterated | gemma-4 | Llama-70B |
|---|---|---|---|---|---|---|
| function (parse_dimension) | 4/7 | 6/7 | 6/7 | 6/7 | 6/7 | 6/7 |
| bugfix (calculate_takeoff) | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| refactor (→ Pydantic) | 5/7 | 5/7 | 6/7 | **7/7** | **7/7** | 2/7 |
| studs (off-by-one) | 8/8 | 6/8 | 6/8 | 8/8 | 8/8 | 8/8 |
| schedule_overlap | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |

**Discriminating-subset view (strip the 2 free tasks).** `bugfix` and `schedule_overlap` are aced by all six models — 14 of 36 cases are free and compress everyone toward the top. Recomputed on only the 22 discriminating cases (function + refactor + studs), the gap *widens*:

| Model | Discriminating score | |
|---|---|---|
| gemma-4-26b-a4b (no-think) | **21/22 = 0.955** | |
| Huihui-Qwen3.6-27B-abliterated (no-think) | **21/22 = 0.955** | |
| Kimi-Linear-48B-A3B | 18/22 = 0.818 | |
| Qwen3-Coder-30B *(baseline)* | 17/22 = 0.773 | |
| Qwen2.5-Coder-32B *(cleanup champ)* | 17/22 = 0.773 | **ties baseline — does not beat Qwen3-Coder on codegen** |
| Llama-3.3-70B | 16/22 = 0.727 | |

Decisive findings:

1. **gemma-4-26b-a4b (no-think) is the codegen pick — co-top accuracy at near-Qwen3-Coder speed.** It ties abliterated for #1 (0.971) but runs ~4.5× faster (59 vs 13 tok/s). This is the same model the routing guide warns to *never* run think-ON (0.214, token-cap runaway) — no-think it is excellent at code. Both it and Kimi-Linear (0.901) clearly beat the Qwen3-Coder baseline (0.881).
2. **Cleanup rank does NOT predict codegen rank — vindicating hard routing line #1.** Qwen2.5-Coder-32B (cleanup champion, 0.965) lands *5th* on codegen (0.874); gemma-4 jumped from mid-pack cleanup (0.865) to codegen co-leader. Judgment ≠ generation, now with direct evidence.
3. **`bugfix` and `schedule_overlap` are non-discriminating** (6/6 models perfect) — like the cleanup suite's tracks 3/4/6, these are shared skills. The spread comes entirely from `refactor`, `studs`, and one `function` case.
4. **A shared subtle unit bug:** 5 of 6 models mis-parse `6"` (six inches) as 6 *feet* → 72.0, lumping the `"` and `'` quote chars into one unit class — a 12× construction error, the exact bug class the Apr-24 godscodex fine-tune showed (mm/inch confusion). Only the reference handles it; no local model does. **Flag for any unit-parsing codegen: verify quote/unit handling by hand.**
5. **Qwen3-Coder and Kimi-Linear both flunk the off-by-one studs edge (6/8)** — they omit the terminating end stud on non-exact spans. abliterated, gemma-4, Qwen2.5-Coder, and Llama-70B all get it (8/8).
6. **Llama-3.3-70B is the worst codegen pick** — slowest (~5.5 tok/s) *and* lowest accuracy (0.871), dragged down by a broken Pydantic refactor (2/7 behavior despite importing Pydantic). Confirms "not a general workhorse."

**Production verdict (codegen specifically):**

- **Code generation / refactor → `gemma-4-26b-a4b-it` (no-think).** Highest accuracy in the fast tier, ~59 tok/s, perfect Pydantic refactor and off-by-one handling. Promote it from "fast cleanup fallback" to the codegen pick. **Hard guard unchanged: never enable its thinking mode.**
- **`Kimi-Linear-48B-A3B` is the throughput option** (0.901 @ ~72 tok/s) — fastest of all and still beats Qwen3-Coder; watch the off-by-one edge.
- **`Huihui-Qwen3.6-27B-abliterated` (no-think) when accuracy is paramount and ~13 tok/s is acceptable** — ties gemma-4 but 4.5× slower; reach for it only when you also need its reasoning/abliteration.
- **Qwen3-Coder-30B stays a fine default** but is no longer the top local codegen model — gemma-4 and Kimi both pass it.

**Abliterated think-ON regresses codegen — do NOT enable thinking for code.** Ran the ceiling row (`--think`, 8192 tokens): **0.800 in 32.8 min** (vs **0.971 in 2.3 min** no-think) — strictly worse on both axes. Per-task: bugfix 4/4, refactor 7/7, studs 8/8, schedule 10/10 all matched no-think, but `code_function` collapsed **6/7 → 0/7**: extended reasoning led it to a more elaborate regex that it then botched with a `SyntaxError` (unescaped `'` closing a single-quoted regex string, `(?:ft|')`). Thinking didn't fix the `6"` miss — it produced uncompilable code instead, at ~5–9 min *per prompt*. This mirrors the gemma-4 think-ON pathology (token-cap runaway): **thinking is for reasoning/arithmetic, not code generation.** Result file: `codegen-suite-mlx-20260529-154633.json`.

Caveats: pass@1 single-sample (temp=0) — robust to ranking flips but doesn't measure best-of-n. Tasks are small self-contained functions (synthesis, bugfix, refactor, two algorithmic) — not multi-file edits, long-context, or agentic tool-use codegen. Result file: `benchmarks/results/codegen-suite-mlx-20260529-140024.json` (no-think board) and `...-154633.json` (abliterated think-ON); raw model output is persisted per-row.

### May 30 Baseline: stock Qwen3.6-27B-4bit ≈ abliterated 4.5bit — abliteration buys almost nothing (2026-05-30)

Ran the **stock** (non-abliterated) `mlx-community/Qwen3.6-27B-4bit` across all three suites, no-think, to baseline what the Huihui abliteration actually adds. Headline: **stock lands essentially on top of the abliterated model** — tied on codegen, marginally *ahead* on no-think reasoning, and only behind on cleanup, where the entire gap is one track.

| Suite (no-think) | Stock 4bit | Abliterated 4.5bit | Δ |
|---|---|---|---|
| Codegen (pass@1) | **0.971** (35/36) | 0.971 (35/36) | **tie** |
| Reasoning | **0.786** (4/5) | 0.764 (3/5) | **stock +0.022** |
| Cleanup | 0.865 (5/7) | **0.937** (6/7) | abliterated +0.072 |

Throughput is identical (~12–13 tok/s MLX — same dense-27B tier). Result files: `codegen-suite-mlx-20260530-143558.json`, `cleanup-suite-mlx-20260530-143732.json`, `reasoning-suite-mlx-20260530-143823.json`.

**Where they actually differ:**
- **Codegen — bit-for-bit identical profile.** Stock per-task: function 6/7, bugfix 4/4, refactor 7/7, studs 8/8, schedule 10/10 — the same rows as abliterated, including the *same* `6"`-as-feet `function` miss. Abliteration adds zero codegen capability.
- **Reasoning — stock is slightly better no-think.** Stock fully solves `regex_inversion` (**1.0** vs abliterated's 0.90) and `off_by_one` (1.0); its only miss is `bid_arithmetic` (0.0) — the chained-arithmetic task *every* no-think instruct model fails. So stock *also* cracks the constraint-satisfaction task that hung every R1 model — that capability is **inherent to Qwen3.6-27B, not the abliteration.** (Think-ON not tested here; abliterated's 1.00 think-ON ceiling remains the only measured arithmetic-capable row.)
- **Cleanup — the only real gap, and it's one track.** Stock misses `error_audit` (**0.33**, under-detection — answered all-KEEP, same conservative false-negative failure gemma-4 and Llama-70B show) where abliterated passes it. Conversely stock *beats* abliterated on slop detection (0.65 vs 0.37). Net of those two offsetting tracks, abliterated's +0.072 edge is almost entirely `error_audit`.

**Quant confound — read the delta carefully.** Stock is 4bit; abliterated is 4.5bit-msq. Every delta above mixes *abliteration* with *~0.5 bits of quant*, and they can't be separated here. The honest read: the abliterated build's reputation as "leader of both suites" is **not a broad capability moat** — at equal-ish footing a plain 4bit checkpoint matches it on codegen, edges it on no-think reasoning, and trails only on a single discriminating cleanup track that may itself be the extra 0.5 bits. If you don't need uncensored outputs, **stock Qwen3.6-27B-4bit is the better-value pick** (standard quant, 15 GB, same speed) for everything except cleanup `error_audit`-style dead-code judgment. To fully isolate abliteration, re-run stock at 5bit (brackets the 4.5bit from above) — left as a follow-up.

### May 30: Qwen3.6-35B-A3B (MoE) is the new all-rounder — near-dense accuracy at ~5× the speed (2026-05-30)

Benchmarked `mlx-community/Qwen3.6-35B-A3B-4bit` (the dense 27B's MoE sibling — 35B total, ~3B active) on all three suites, no-think, to test the widely-repeated claim that this MoE gives "massive-model coding intelligence at tiny-model speed." **The claim largely holds for this generation** — and it overturns our prior A3B skepticism (older A3B models like Qwen3-Coder-30B traded real accuracy for speed; this one mostly doesn't).

| Suite (no-think) | **35B-A3B MoE 4bit** | Dense 27B 4bit | Qwen3-Coder-30B-A3B | tok/s (MoE vs dense) |
|---|---|---|---|---|
| Cleanup | **0.965** (6/7) | 0.865 (5/7) | 0.850 | **~57** vs ~12 |
| Codegen (pass@1) | 0.943 (34/36) | **0.971** (35/36) | 0.881 | **~67** vs ~13 |
| Reasoning | 0.764 (3/5) | **0.786** (4/5) | — | **~57** vs ~12 |

Result files: `cleanup-suite-mlx-20260530-145443.json`, `codegen-suite-mlx-20260530-145413.json`, `reasoning-suite-mlx-20260530-145506.json`.

**What the numbers say:**
- **New cleanup leader (0.965), and it's fast.** Beats both the dense 27B (0.865) *and* the abliterated 4.5bit (0.937), ties the all-time champ Qwen2.5-Coder-32B (0.965) — at ~5× Qwen2.5-Coder's speed. Critically it **passes `error_audit` (1.0)**, the discriminating dead-code track the stock dense 27B *failed* (0.33). Only miss is slop detection (0.65, the same safe over-flag everything shows).
- **Codegen within a whisker of dense (0.943 vs 0.971) at ~5× the speed.** Same per-task profile except `code_function` 5/7 (vs dense 6/7 — one extra `parse_dimension` synthesis miss); refactor 7/7, studs 8/8 (beats the 6/8 that Qwen3-Coder and Kimi-Linear flunk), bugfix and schedule perfect. Clearly above the old Qwen3-Coder-30B-A3B baseline (0.881).
- **Reasoning: retains constraint-satisfaction — no R1 pathology.** It **solves `regex_inversion` (0.90, 5/6 positive matches, no think-loop hang)** — matching abliterated no-think exactly, just shy of the dense stock's 1.0. So the capability that hangs every R1-distill is **inherent to the whole Qwen3.6 family, MoE included**, not a dense-only or abliteration-only trait. Its only reasoning miss is `bid_arithmetic` (0.0) — the bare chained-arithmetic task every no-think instruct model fails.

**Think-ON (8192, `--think`) is a task-dependent trade, NOT an upgrade — and it has a sharper guard than abliterated.** Ran the ceiling row: aggregate barely moves (0.786 think-ON vs 0.764 no-think) because thinking **swaps which task it fails** rather than adding net capability:

| Task | no-think | think-ON | |
|---|---|---|---|
| `bid_arithmetic` (chained math) | 0.00 | **1.00** | thinking rescues it — efficiently (19 s, 11 output tokens after a short think) |
| `regex_inversion` (constraint) | **0.90** | **0.00** | **runaway** — thought 145.8 s, consumed the full 8192 budget, emitted **zero final JSON** |
| stack_trace / off_by_one / code_path | 1.0 | 1.0 | unchanged |

So for the MoE: **enable thinking only for chained arithmetic** (bid math, load rollups — the 0→1 jump justifies the ~19 s). On constraint-satisfaction / regex tasks, **think-ON is actively harmful** — it triggers the gemma-4-style token-cap runaway to zero output on exactly the task no-think solves (0.90). This is a tighter rule than abliterated, whose think-ON cleared *both* arithmetic and `regex_inversion` (1.00) without runaway — the MoE's smaller active-parameter budget appears to lose the thread on the harder constraint search once it starts thinking. Guard mandatory: per-prompt wall-clock ceiling + treat zero-output as failure. Result file: `reasoning-suite-mlx-20260530-150459.json`.

**Raising `--max-tokens` does NOT rescue the runaway — it feeds it (cap sweep, diagnostic).** Swept the think-ON budget on `regex_inversion` to test whether 8 K was just "too small to finish." It isn't a budget shortfall — it's a non-converging think-loop that runs to `finish_reason=length` at *every* cap:

| `--max-tokens` | `regex_inversion` wall-clock | output | score |
|---|---|---|---|
| 8 192 | 145.8 s | no JSON | 0.00 |
| 16 384 | 299.2 s | no JSON | 0.00 |
| 32 768 | **639.2 s** | degenerate regex (0/6 positives) | 0.40 |
| *no-think* | *1.5 s* | *valid regex (5/6 positives)* | *0.90* |

Wall-clock is **dead-linear in the cap** (≈2× per doubling); the four healthy tasks are unchanged across all caps (they finish in <50 tokens regardless). At 32 K it burns the *entire* budget (~10.6 min for one prompt) only to emit an over-restrictive regex that matches nothing — still far below the 0.90 no-think gets in 1.5 s, ~426× slower. **Takeaway: for the runaway failure mode, more budget is strictly worse; the correct lever is a *tighter* cap + zero-output guard, not a looser one. The healthy tasks never approach 8 K, so there is no benchmark-parity reason to raise the default either.** Diagnostic runs (not leaderboard parity): `reasoning-suite-mlx-20260530-{151...}` (16 K) and `153241` (32 K).

**Verdict — this is the new everyday local pick.** It's within 0.03 of the dense 27B on the two suites the dense leads, *wins* cleanup outright, keeps the constraint-satisfaction reasoning, and runs **~5× faster (~57–67 vs ~12–13 tok/s)** at a similar footprint (~19 GB). The MoE-vs-dense trade we measured on *older* A3B models (Qwen3-Coder-30B: −0.09 codegen, −0.09 cleanup vs dense) **does not reproduce here** — Qwen3.6-35B-A3B closed that gap. Reserve the dense 27B only for the last ~0.03 of codegen accuracy or the cleaner `regex_inversion` solve; reach for abliterated only for uncensored output or when you need **both** chained arithmetic *and* constraint satisfaction in one thinking pass (its think-ON clears both; the MoE's think-ON gets arithmetic but runs away on `regex_inversion` — see below). For chained arithmetic alone the MoE's own think-ON now suffices (`bid_arithmetic` 0→1.0). Caveats unchanged: all no-think, pass@1, and these suites don't touch the multi-file/agentic/SWE-bench axis the MoE is often recommended *for* — that claim remains untested here.

### August 12: Nemotron 3.5 Lightning 30B-A3B — fast, promising tools/reasoning, but not the Qwen coding replacement (2026-08-12)

Pulled and tested the brand-new MLX conversions of NVIDIA Nemotron 3.5 Lightning
(30B total / 3B active, hybrid Mamba-2 + MoE + attention) on this 64 GB base-M4 Mini:

- `mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit` — 17.8 GB weights,
  **17.9 GB peak**, 102.5 tok/s on the short smoke prompt.
- `Vontra/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-6bit` — 25.7 GB weights,
  **25.8 GB peak**, 78.6 tok/s on the same smoke prompt.

Both load successfully with the installed `mlx-lm 0.31.3`. They fit comfortably as a
single warm model, but the 6-bit build is a third-party conversion rather than an
`mlx-community` checkpoint.

| Suite | 4-bit | 6-bit | Existing Qwen3.6-35B-A3B 4-bit |
|---|---:|---:|---:|
| Cleanup, no-think | 0.635 (4/7), 74.6 tok/s | 0.665 (4/7), 57.2 tok/s | **0.965**, ~57 tok/s |
| Codegen, no-think | **0.837 (30/36)**, 77.6 tok/s | 0.787 (28/36), 59.6 tok/s | **0.943 (34/36)**, ~67 tok/s |
| Reasoning, no-think | **0.600 (2/5)**, 7.1 s | 0.214 (1/5), 8.1 s | **0.764 (3/5)**, 6.5 s |
| Reasoning, think-ON | **1.000 (5/5)**, 247.7 s | 0.786 (4/5), 307.8 s | 0.786 in the parity run; regex runaway |

The precision ladder did **not** improve quality in this pass: 6-bit was marginally
better only on cleanup and regressed codegen and reasoning. These are single-sample,
small local suites, so do not infer that quantization itself caused the delta. The
practical conclusion is simply that the faster/smaller 4-bit checkpoint is the one worth
keeping and evaluating further.

**Joist bid extraction (15 olmOCR documents, no-think):** the 4-bit model produced valid
gated output on 14/15 documents and passed all critical truth checks on **11/15** without
the vendor-attribution prompt fix, rising to **12/15** with it. Wall time was 181–185 s.
The established Qwen3-30B-A3B extraction model scored 13/15 in 181 s on the comparable
no-fix run; Qwen3-32B scored 14/15 but took 845 s. Nemotron is therefore competitive on
latency and structured extraction, but not the accuracy leader.

**Direct OpenAI-compatible tool-call probe (4-bit, no-think, temperature 0):** across
three repetitions each, it emitted one valid `write` call for a tiny file (3/3), one
valid `write` call carrying the complete 80-function payload (3/3; it normalized away
only the final newline), and one schema-complete `bash` call including `description`
(3/3). This is encouraging, especially relative to earlier Qwen prose drift, but it is a
direct API probe—not the full OpenCode injected-context/whole-agent reliability test—so
it does not justify unattended-agent promotion yet.

**Verdict:** Nemotron 3.5 is real, mature enough to run on MLX, and unusually strong with
thinking enabled. It is **not** the new local coding/cleanup champion: Qwen3.6-35B-A3B
wins both no-think suites decisively. Keep the 4-bit Nemotron as a promising specialist
for think-ON reasoning, structured extraction, and a full OpenCode tool-use follow-up;
skip the 6-bit build unless a larger evaluation later reveals a precision-sensitive win.

Result artifacts (local/ignored): `cleanup-suite-mlx-20260812-084048.json`,
`codegen-suite-mlx-20260812-084122.json`, `reasoning-suite-mlx-20260812-084142.json`,
`reasoning-suite-mlx-20260812-084601.json`, and the corresponding 6-bit files ending
`085940`, `090012`, `090037`, and `090556`; bid directories start with
`bid-nemotron35-4bit-olmocr-20260812`.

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

### Kimi-VL-A3B-Thinking-2506 (MLX vision, 2026-05-29)

First MLX vision model benchmarked. `mlx-community/Kimi-VL-A3B-Thinking-2506-6bit` (13 GB on disk, MoE 16B/3B-active vision-language, **thinking model** — only Thinking variants exist, no Instruct). Served via **mlx-vlm** (`mlx_vlm` 0.5.0), not Ollama — required a new runner (`benchmarks/run_vision_mlx.py` + `_mlx_vlm_worker.py`). Run: `vision-suite-mlx-20260529-130043.json`.

**Verdict: do not adopt for blueprint QA. gemma3:12b stays the vision pick.** Kimi-VL runs cleanly and fast (35 tok/s, **18 GB peak — no OOM**, 10–40 s/cell — far better than qwen2.5vl's 52 GB / 30-min hang), and it correctly identifies drawing *types* and reads text-heavy sheets (title/specs panels accurate). But on the **pointed spatial/material QA — the tasks that actually discriminate vision models — it abandons the image and answers from floor-plan priors:**

- **Spatial discriminator (the gemma3:12b head-to-head): FAIL.** "What room is adjacent to the garage?" → answered **"LIVING"** ("*Assuming* the garage is positioned next to the living area"); a bare-prompt run answered "utility room" ("*Since I can't see the image,* I'll think about typical layouts"). Gold = Laundry. **gemma3:12b gets this right; Kimi-VL does not.**
- **Exterior materials: FAIL.** → "brick and stucco" ("*typical*… *standard*"). Gold = masonry/stone/shingle.
- Both failures explicitly reason from priors ("assuming", "typical", "standard"), not from pixels — even though the *describe* prompts prove the model can see (it read real specification/area text). The pathology is pointed-QA-specific, not blindness.

**QA tally 4/6 is an optimistic upper bound** — the scorer is `any(expected_substring in answer)`, so partial/loose matches pass: the "floor plan + A.2" question matched only "floor plan" while giving the wrong sheet number ("2", not "A.2"); the dimension-strings answer matched "dimension" but invented the values and omitted feet/inches. Of the True cells the elevation-count (named N/S/E/W = four) is the most likely grounded — though "four elevations" is also the prior-default answer, so even that isn't provable; the two image-dependent spatial questions are the clean Falses.

**Extract/schedule: 0.0** — same JSON/fence failure as every other vision model (see Known Limitations), plus the thinking block makes it worse: `floor_plan_level1:extract` **ran away past the 300 s wall-clock ceiling** without closing `◁/think▷` (timed out → failure). Thinking adds latency to every cell for no QA benefit here.

**Caveats:** images were downscaled to 1568 px long-side to bound memory (native up to 7200×4800 is the qwen2.5vl OOM path) — fine for the laundry discriminator, but may understate fine-detail reads (schedule marks, dimension text) vs the Ollama-resolution baselines. Kimi-VL uses Moonshot's `◁think▷`/`◁/think▷` delimiters (not `<think>`); the runner scores only the post-think answer. Setup: `uv tool install mlx-vlm`; serving must run on the main thread (MLX/Metal crashes off-thread), so the runner uses subprocess-per-cell under an OS `timeout`.

## Architecture Decisions

### Model Routing Guide (2026-05-29)

Consolidated routing recommendation across all benchmarks to date. Supersedes the original two-tier note below where they conflict.

| Task | Primary | Why | Fallback / when |
|---|---|---|---|
| User chat & NL queries | `qwen2.5:7b` | 629 ms TTFT, 49.7 tok/s, bare JSON — latency wins, 7B quality fine for conversational NL | `gemma3:4b` for max throughput on bulk/low-stakes |
| Cleanup / code *judgment* (flag, classify, dedup, dead-code) | **`Kimi-Linear-48B-A3B-Instruct-4bit`** (MLX) | 0.900 @ ~62 tok/s — near-abliterated accuracy at ~5× the speed; only model with a perfect `error_audit` | `Qwen3-Coder-30B-A3B` (0.850, same speed) |
| Code *generation* / refactor | **`gemma-4-26b-a4b-it` (MLX, no-think)** | Benchmarked directly on **small self-contained functions** (synth/bugfix/refactor/algorithmic — *not* multi-file or agentic): **0.971 pass@1** (0.955 on discriminating cases), co-top at ~59 tok/s, beats Qwen3-Coder. **Never enable its thinking mode.** Leading candidate, not settled — re-test for large/agentic codegen. | `Kimi-Linear` (0.901 @ ~72 tok/s, throughput pick) or `Qwen3-Coder-30B` (0.881) |
| Background doc parsing / data transform (batch structured JSON) | **`Kimi-Linear-48B-A3B`** or `mistral-small:24b` | Kimi: 7/7 JSON format at ~62 tok/s — ~4× faster than mistral-small (16 tok/s) at equal compliance | `qwen2.5:32b` (cleanest JSON, slower) |
| Hard reasoning (constraint satisfaction, chained arithmetic) | `Huihui-Qwen3.6-27B-abliterated` | Only model that solves `regex_inversion` + arithmetic. No-think (~0.76, ~40 s) interactive; think-ON (1.0) for chained arithmetic | none of the fast MoEs clear it |
| Fast "good-enough" reasoning (no arithmetic/constraints) | `Kimi-Linear` / `gemma-4-26b-a4b` no-think | Sub-10 s, ~0.53–0.76 — stack-trace, code-path, root-cause | abliterated no-think when accuracy matters |
| Vision / blueprints | `gemma3:12b` (accuracy), `gemma3:4b` (bulk) | Only models with correct spatial Q&A | `Kimi-VL-A3B` tested + rejected — fails the laundry spatial QA (guesses from priors); fast/safe on MLX but not accurate. See Vision section |
| Overnight / offline peak accuracy | `Huihui-Qwen3.6-27B-abliterated` | 0.937 cleanup, 1.0 reasoning — eat the ~12 tok/s when wall-clock is free | — |

**Fixed working set on 64 GB:** keep `qwen2.5:7b` (8 GB, chat, always warm) + `Kimi-Linear-48B-A3B` (27 GB) = ~35 GB; covers most day-to-day. Swap `abliterated` (27 GB) *in place of* Kimi for reasoning-heavy tasks. Never run two large models concurrently (and never three — see the 20–100× contention warning).

**Hard routing lines (not preferences):**
1. **Cleanup ≠ codegen — now proven, not assumed.** The cleanup/reasoning suites measure judgment; the May 29 Codegen-Suite measures generation directly and the rankings diverge sharply (Qwen2.5-Coder: cleanup #1, codegen #5; gemma-4: cleanup mid-pack, codegen co-#1). **Codegen pick is `gemma-4-26b-a4b` (no-think), not the cleanup winner.** Still distinct workloads — keep scoring them separately.
2. **Every fast MoE fails bare arithmetic.** Gemma-4, Kimi-Linear, and Llama-70B all miss `bid_arithmetic` answering directly. Anything touching bid math / load rollups → route to abliterated (think-ON) or expect wrong answers.
3. **Llama-3.3-70B: not a general workhorse.** 0.885 cleanup but ~10× slower than Kimi for no gain. Only justified for long-context RAG synthesis (untested).
4. **Guards mandatory for slow/hybrid models** (abliterated, anything think-ON): per-prompt wall-clock ceiling, treat zero-output as failure + retry (flaky cold-start is real), and **never enable Gemma-4 thinking mode** (0.214, runs away to the token cap).

One-line version: **Kimi-Linear for fast structured work and cleanup; abliterated for real reasoning or peak accuracy; qwen2.5:7b for chat; gemma3:12b for vision.** Everything else is a fallback or specialist.

**Two-tier routing (original):** Route user-facing chat and NL queries to qwen2.5:7b (fast TTFT, good quality). Route background jobs like document parsing and data transformation to mistral-small:24b or qwen2.5:32b.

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
- 70B models on Ollama OOM on this hardware (llama3.3:70b), but on MLX they are **viable, just not worth it**: `Llama-3.3-70B-Instruct-4bit` runs at ~41 GB RSS / ~5.5 tok/s (see May 29 Leaderboard Update #2), ~10× slower than the 3B-active MoEs that match or beat it on cleanup. Cloud fallback is still the right call when wall-clock matters or for tasks needing a larger model than fits.
- deepseek-r1 models are only useful for offline/async jobs where latency doesn't matter and reasoning quality justifies the wait.
- Throughput numbers reflect single-request load. Concurrent request behavior under API server load is not characterized.

## Next Steps

1. Add JSON fence-stripping preprocessor to vision extraction scoring for more accurate quality metrics.
2. Validate qwen2.5:7b and mistral-small:24b on real Joist domain prompts (RFIs, submittals, daily reports).
3. Implement the two-tier routing layer in the FastAPI service (text: qwen2.5:7b, vision: gemma3:12b).
4. Add a model warm-up call at service startup to eliminate cold-start latency.
5. Define a cloud fallback policy for tasks that exceed local model capability.
6. Test vision models with lower-resolution images (100 DPI) to reduce TTFT for real-time use cases.
