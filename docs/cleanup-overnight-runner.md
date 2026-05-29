# Overnight Cleanup Assessment Runner

Read-only 7-track analysis of `mccully-construction-suite`. Default runtime is **MLX** with `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit` — ties the Ollama `qwen2.5-coder:32b` winner on accuracy (0.965) with 7/7 JSON-format compliance, and runs ~5-6× faster on M-series Apple Silicon (11.8 s vs 68 s on the cleanup-suite benchmark). `--runtime ollama` falls back to `qwen2.5-coder:32b`. Produces `.cleanup/<run-tag>/track-N-*-assessment.md` and `track-N-*-flagged.md` artifacts consumed by `docs/cleanup-weekend-handoff.md`.

**Never commits code changes.** Only writes to `.cleanup/<run-tag>/`.

## Launch command (end of day)

Before launching, stop any running `mlx_lm.server` on port 8765 — the overnight runner spins up its own.

```bash
cd /Users/mccully/projects/joist-llm
nohup python benchmarks/run_cleanup_overnight.py \
  > /tmp/overnight-$(date +%F).log 2>&1 &
echo "PID: $!"
```

Ollama fallback (if MLX is unavailable):
```bash
nohup python benchmarks/run_cleanup_overnight.py --runtime ollama \
  > /tmp/overnight-$(date +%F).log 2>&1 &
```

Monitor:
```bash
tail -f /tmp/overnight-*.log
ls -lh /Users/mccully/projects/mccully-construction-suite/.cleanup/$(date +%F)-overnight/
# MLX-only: watch the per-run server log for load/inference issues
tail -f /Users/mccully/projects/mccully-construction-suite/.cleanup/$(date +%F)-overnight/mlx-server-logs/*.log
```

Stop if needed: `kill <PID>` — partial artifacts are safe to inspect, nothing is committed. The parent's SIGTERM handler tears down `mlx_lm.server` via a `finally` block.

## What the runner does

1. (MLX runtime only) Spins up `mlx_lm.server` via `benchmarks/_mlx_server_no_mpi.py` on port 8765. Server process persists for the whole run and is torn down in a `finally` block.
2. Writes baseline captures to `<repo>/.cleanup/<run-tag>/baseline/` — vulture, ruff, pyflakes, mypy (informational), and an AST-derived cycles.json.
3. Iterates tracks 1 → 7 sequentially (do not reorder; later tracks read earlier outputs). Per track:
   - Enumerates findings from static-analysis output + AST scans.
   - Calls the configured model once per finding — MLX via OpenAI-compat `/v1/chat/completions` streaming, Ollama via native `/api/chat` streaming.
   - Parses JSON, classifies as HIGH / flagged.
   - Writes `track-N-<name>-assessment.md` (HIGH items), `track-N-<name>-flagged.md` (everything else including raw responses for parse failures), and `track-N-<name>-raw.json`.
4. Writes `SUMMARY.md` with runtime, model, per-track counts, and elapsed time.

## Finding enumeration per track

| Track | Source | Strategy |
|---|---|---|
| 1. Dead code | `vulture --min-confidence 70` | Parse each finding → read function body + ripgrep for callers → prompt |
| 2. Slop | File scan with marker keywords | Files containing `TODO/FIXME/Previously/NotImplementedError/bare except` get chunked into ≤250-line blocks, line-numbered |
| 3. Dedup | AST walk grouped by function name | Pairs with identical function names across different files |
| 4. Type consolidation | AST walk for Pydantic/dataclass/TypedDict/NamedTuple | Pairs with identical class names across different files |
| 5. Type strengthening | Regex on function signatures | Functions with `dict[str, Any]` / `: Any` / `-> dict[str, Any]` + their top grep hits |
| 6. Cycles | Self-contained AST import graph per service-`src/` tree (no pydeps dependency) | 2-module cycles first (simplest to break) |
| 7. Error handling | AST walk for `try:` blocks | One prompt per file with all its handlers |

## Tunable knobs

- `--runtime mlx|ollama` — inference backend. Default `mlx`.
- `--limit N` — cap findings per track. Use for smoke tests (verified with `--limit 1`).
- `--tracks 1,2,5,7` — subset. Default: all 7.
- `--model <id>` — override. Defaults to `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit` for MLX, `qwen2.5-coder:32b` for Ollama. Other MLX candidates: `mlx-community/Qwen2.5-Coder-32B-Instruct-4bit` (same accuracy, ~6× slower). Other Ollama candidates in `CLEANUP_CANDIDATES` in `run_benchmarks.py`.
- `--port N` — `mlx_lm.server` port (MLX runtime only). Default 8765.
- `--max-tokens N` — per-finding response cap (MLX runtime only). Default 1024 — enough for all 7 track prompt shapes.
- `--run-tag <name>` — subdir under `.cleanup/`. Defaults to `<YYYY-MM-DD>-overnight`.
- `--skip-baseline` — reuse an existing baseline from a prior run (saves ~30-60s of static-analysis time).

## Expected runtime

- **MLX (default):** per-call inference ~1-3 s on most prompts (Qwen3-30B-A3B at ~61 tok/s, TTFT 300-1500 ms). Full run on a ~350-finding corpus: **~15-25 min** of inference.
- **Ollama fallback:** per-call ~10-20s (qwen2.5-coder:32b at ~11 tok/s on ~200 output tokens). Full run: 1-4 hours.

## Excluded directories

`.venv, venv, node_modules, __pycache__, .git, .claude, worktrees, archive, graphify-out, .cleanup, .playwright-mcp, data, docs, tests`

Tests are excluded from slop/dead-code to avoid noise — track 7 error handling still covers test files if needed via a separate invocation.

## Guards baked in

- **Format failure handling.** Any non-parseable response → auto-routed to the flagged file with raw response captured.
- **Per-track exception isolation.** Track N's failure doesn't stop N+1.
- **Enumeration resilience.** If a static-analysis tool is missing (`pydeps` is not installed — cycle detection uses a built-in AST fallback), the track logs and continues.
- **Safety-critical tier.** Track 1 classifies `HIGH_REMOVE` only; `MEDIUM_REMOVE` / `LOW_KEEP` / `KEEP` verdicts go to the flagged file. Weekend session's TDD contract prevents acting on HIGH without test evidence anyway.

## Why Qwen3-30B-A3B on MLX (default)

Per `docs/findings.md` "Cleanup-Suite Benchmark (2026-04-24)" — on MLX, `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit` matches `qwen2.5-coder:32b` on accuracy (0.965, 6/7 fully correct) with 7/7 JSON-format compliance, at 11.8 s total vs 68 s — ~6× faster wall-clock.

Critically: Ollama Qwen3 failed format compliance on 3/7 prompts because `think:false` doesn't fully suppress inline reasoning; MLX's OpenAI-compat endpoint with the `/no_think` system prompt works correctly and emits clean JSON. That's the reason the same model family fails on Ollama and wins on MLX.

`codestral:22b` remains rejected across both runtimes — declared a live function `HIGH_REMOVE` despite grep showing an active caller, unsafe for this workload.
