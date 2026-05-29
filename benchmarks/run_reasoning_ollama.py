"""Reasoning-suite benchmark runner for Ollama models.

Ollama counterpart to run_reasoning_mlx.py. Reuses the same 5-prompt reasoning
suite, gold file, and scorers from run_benchmarks.py so results are directly
comparable to the MLX reasoning leaderboard (same prompts/scoring; tok/s is not
comparable across runtimes, and the native Ollama path runs at temp 0.1).

For qwen3-family models we send think=false + a no_think system prompt, matching
how qwen3:30b-a3b was run in the MLX baseline.

Usage:
    python benchmarks/run_reasoning_ollama.py --model huihui_ai/Qwen3.6-abliterated:27b
    python benchmarks/run_reasoning_ollama.py  # all REASONING_CANDIDATES
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmarks.run_benchmarks import (
    OLLAMA_BASE_URL,
    PROMPTS_DIR,
    REASONING_PROMPTS,
    REASONING_SCORERS,
    RESULTS_DIR,
    _extract_json_object,
    get_available_models,
    load_prompt,
    run_single_benchmark_native,
)

REASONING_CANDIDATES = [
    "huihui_ai/Qwen3.6-abliterated:27b",
]

NO_THINK_SYSTEM = (
    "/no_think You must return ONLY a single JSON object. No explanation, no markdown."
)
REASONING_SYSTEM = (
    "You are solving a problem that requires step-by-step reasoning. "
    "Think through the problem carefully, then return ONLY a single JSON object "
    "as the final answer. Do NOT wrap the JSON in markdown fences. "
    "The JSON object must be the LAST thing in your response."
)


def run_reasoning_benchmarks(models: list[str] | None = None) -> dict:
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
    available = get_available_models(client)

    target_models = models or REASONING_CANDIDATES
    target_models = [m for m in target_models if m in available]
    if not target_models:
        print(f"No reasoning candidates available. Have: {available}")
        return {"results": [], "leaderboard": []}

    gold_data = json.loads((PROMPTS_DIR / "reasoning_gold.json").read_text())

    print(f"Reasoning-suite models: {target_models}")
    print(f"Prompts: {REASONING_PROMPTS}")

    all_results: list[dict] = []

    for model in target_models:
        print(f"\n{'=' * 60}\nModel: {model}\n{'=' * 60}")
        uses_think = "qwen3" in model.lower()
        system = NO_THINK_SYSTEM if uses_think else REASONING_SYSTEM

        for prompt_name in REASONING_PROMPTS:
            print(f"  {prompt_name}...", end=" ", flush=True)
            prompt_text = load_prompt(prompt_name)
            result = run_single_benchmark_native(
                model,
                prompt_name,
                prompt_text,
                think=False if uses_think else None,
                system_prompt=system,
            )
            parsed = _extract_json_object(result.response)
            scorer = REASONING_SCORERS[prompt_name]
            score_info = scorer(parsed, gold_data[prompt_name])
            weight = gold_data[prompt_name]["scoring"].get("weight", 1.0)

            all_results.append(
                {
                    "model": model,
                    "prompt": prompt_name,
                    "ttft_ms": result.time_to_first_token_ms,
                    "total_ms": result.total_time_ms,
                    "tok_per_sec": result.tokens_per_sec,
                    "tokens": result.total_tokens,
                    "format_ok": score_info["format_ok"],
                    "correct": score_info["correct"],
                    "raw_score": round(score_info["score"], 3),
                    "weighted": round(score_info["score"] * weight, 3),
                    "weight": weight,
                    "detail": {
                        k: v for k, v in score_info.items()
                        if k not in ("score", "format_ok", "correct")
                    },
                    "error": result.error,
                }
            )

            status = "OK" if score_info["correct"] else (
                "PARTIAL" if score_info["score"] > 0 else "WRONG"
            )
            fmt = "json" if score_info["format_ok"] else "!json"
            print(
                f"{status} score={score_info['score']:.2f} [{fmt}] "
                f"tok_out={result.total_tokens} tps={result.tokens_per_sec:.1f} "
                f"tot={result.total_time_ms/1000:.1f}s"
            )

    totals: dict[str, dict] = {}
    for r in all_results:
        b = totals.setdefault(
            r["model"],
            {
                "model": r["model"], "total_weighted": 0.0, "max_weighted": 0.0,
                "format_ok_count": 0, "correct_count": 0, "total_ms_sum": 0.0,
                "tps_samples": [], "tokens_sum": 0, "prompts": 0,
            },
        )
        b["total_weighted"] += r["weighted"]
        b["max_weighted"] += r["weight"]
        b["format_ok_count"] += int(r["format_ok"])
        b["correct_count"] += int(r["correct"])
        b["total_ms_sum"] += r["total_ms"]
        if r["tok_per_sec"] > 0:
            b["tps_samples"].append(r["tok_per_sec"])
        b["tokens_sum"] += r.get("tokens", 0) or 0
        b["prompts"] += 1

    leaderboard = []
    for m, b in totals.items():
        accuracy = b["total_weighted"] / b["max_weighted"] if b["max_weighted"] else 0.0
        avg_tps = sum(b["tps_samples"]) / len(b["tps_samples"]) if b["tps_samples"] else 0.0
        avg_tokens = b["tokens_sum"] / b["prompts"] if b["prompts"] else 0
        leaderboard.append(
            {
                "model": m,
                "accuracy": round(accuracy, 3),
                "format_ok": f"{b['format_ok_count']}/{b['prompts']}",
                "fully_correct": f"{b['correct_count']}/{b['prompts']}",
                "total_ms": round(b["total_ms_sum"], 0),
                "avg_tok_per_sec": round(avg_tps, 1),
                "avg_tokens_out": round(avg_tokens, 0),
            }
        )
    leaderboard.sort(key=lambda r: (-r["accuracy"], r["total_ms"]))

    return {"results": all_results, "leaderboard": leaderboard}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", help="Override model list (repeatable)")
    args = ap.parse_args()

    data = run_reasoning_benchmarks(models=args.model)
    if not data["results"]:
        print("No reasoning results generated.")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = RESULTS_DIR / f"reasoning-suite-ollama-{ts}.json"
    out_path.write_text(json.dumps(
        {"runtime": "ollama", "suite": "reasoning", **data}, indent=2
    ))

    board = data["leaderboard"]
    print(f"\n{'=' * 100}\nREASONING-SUITE LEADERBOARD — OLLAMA\n{'=' * 100}")
    print(f"{'Rank':<5} {'Model':<45} {'Accuracy':>9} {'Format':>8} {'Correct':>8} {'Total(s)':>10} {'Avg tok/s':>10}")
    print("-" * 100)
    for i, row in enumerate(board, 1):
        print(
            f"{i:<5} {row['model']:<45} {row['accuracy']:>9.3f} "
            f"{row['format_ok']:>8} {row['fully_correct']:>8} "
            f"{row['total_ms']/1000:>10.1f} {row['avg_tok_per_sec']:>10.1f}"
        )
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
