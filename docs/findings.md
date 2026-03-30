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

### 70B

llama3.3:70b: OOM crash — 42GB model exceeds available memory when KV cache is allocated. Cannot run on this hardware.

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

**Avoid reasoning models for real-time paths:** deepseek-r1 variants produce `<think>...</think>` blocks before JSON output, inflating TTFT to 13-103 seconds. Not viable where users are waiting.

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
