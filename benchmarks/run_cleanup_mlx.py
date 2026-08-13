"""Cleanup-suite benchmark runner for MLX models (mirrors --cleanup-suite for Ollama).

Spins up `mlx_lm.server` per model, runs the same 7 cleanup prompts via the
OpenAI-compat `/v1/chat/completions` endpoint, scores with the existing
CLEANUP_SCORERS, and emits a leaderboard in the same shape as the Ollama
`cleanup-suite-<ts>.json` so the two are directly comparable.

Usage:
    python benchmarks/run_cleanup_mlx.py
    python benchmarks/run_cleanup_mlx.py --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit
    python benchmarks/run_cleanup_mlx.py --port 8765 --warmup
"""
from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmarks.run_benchmarks import (
    CLEANUP_PROMPTS,
    CLEANUP_SCORERS,
    PROMPTS_DIR,
    RESULTS_DIR,
    _extract_json_object,
    load_prompt,
)

MLX_CANDIDATES = [
    "mlx-community/Qwen2.5-Coder-32B-Instruct-4bit",
    "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit",
    "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit",
]

QWEN3_SYSTEM = (
    "/no_think You must return ONLY a single JSON object. No explanation, no markdown."
)


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def wait_for_server(port: int, timeout_s: int = 180) -> bool:
    url = f"http://127.0.0.1:{port}/v1/models"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(1)
    return False


MLX_TOOL_PYTHON = Path.home() / ".local/share/uv/tools/mlx-lm/bin/python"
MLX_SERVER_WRAPPER = Path(__file__).parent / "_mlx_server_no_mpi.py"


def start_server(model: str, port: int, log_path: Path) -> subprocess.Popen:
    """Launch mlx_lm.server via wrapper that forces distributed backend='ring'.

    Direct `mlx_lm.server` invocation fails on this box because conda ships
    MPICH at /opt/homebrew/anaconda3/lib/libmpi.dylib and MLX's auto-probe
    rejects it. The wrapper monkey-patches mx.distributed.init before import.
    """
    if not MLX_TOOL_PYTHON.exists():
        sys.exit(f"mlx-lm tool python not found at {MLX_TOOL_PYTHON}. Install with `uv tool install mlx-lm`.")
    if not MLX_SERVER_WRAPPER.exists():
        sys.exit(f"Wrapper not found at {MLX_SERVER_WRAPPER}.")
    log_fp = open(log_path, "w")
    proc = subprocess.Popen(
        [
            str(MLX_TOOL_PYTHON),
            str(MLX_SERVER_WRAPPER),
            "--model", model,
            "--port", str(port),
            "--host", "127.0.0.1",
            "--log-level", "WARNING",
            # Kimi-Linear and other custom-arch models ship a modeling file that
            # the loader refuses without this; harmless for standard models.
            "--trust-remote-code",
        ],
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN),
    )
    return proc


def stop_server(proc: subprocess.Popen, grace_s: int = 10) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def run_prompt_streaming(
    model: str,
    prompt_name: str,
    prompt_text: str,
    *,
    port: int,
    system_prompt: str | None,
    max_tokens: int = 1024,
    temperature: float = 0.1,
    disable_thinking: bool = False,
) -> dict:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt_text})

    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    # Qwen3.x hybrid-thinking models stream reasoning in delta.reasoning and only
    # the final answer in delta.content. The "/no_think" string is NOT honored by
    # all builds (e.g. the 3.6 msq quant), so disable thinking via the template
    # kwarg — otherwise the model burns the whole max_tokens budget on reasoning
    # and never emits content.
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    first_token_time = None
    chunks: list[str] = []
    reasoning_chunks: list[str] = []
    start = time.perf_counter()
    error = ""

    try:
        with requests.post(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json=payload,
            stream=True,
            timeout=600,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
                if not line.startswith("data:"):
                    continue
                data_str = line[len("data:"):].strip()
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = data.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content") or ""
                if content:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                    chunks.append(content)
                reasoning = delta.get("reasoning") or delta.get("reasoning_content") or ""
                if reasoning:
                    reasoning_chunks.append(reasoning)
    except Exception as e:
        error = str(e)

    end = time.perf_counter()
    total_ms = (end - start) * 1000
    ttft_ms = (first_token_time - start) * 1000 if first_token_time else total_ms
    # Fallback: if a thinking model emitted only reasoning (no final content), use
    # the reasoning text so the JSON extractor has something to work with rather
    # than silently scoring 0 on an empty response.
    response_text = "".join(chunks) or "".join(reasoning_chunks)
    total_tokens = len(chunks)
    tps = (
        total_tokens / (end - first_token_time)
        if first_token_time and (end - first_token_time) > 0
        else 0.0
    )

    return {
        "model": model,
        "prompt_name": prompt_name,
        "ttft_ms": round(ttft_ms, 1),
        "total_ms": round(total_ms, 1),
        "tokens": total_tokens,
        "tok_per_sec": round(tps, 1),
        "response": response_text,
        "error": error,
    }


def run_one_model(
    model: str,
    *,
    port: int,
    gold_data: dict,
    warmup: bool,
    server_log_dir: Path,
    max_tokens: int = 1024,
) -> list[dict]:
    log(f"Starting mlx_lm.server for {model} on :{port}")
    server_log = server_log_dir / f"server-{model.split('/')[-1]}.log"
    proc = start_server(model, port, server_log)

    try:
        if not wait_for_server(port, timeout_s=240):
            log(f"  server failed to come up — see {server_log}")
            return [
                {
                    "model": model,
                    "prompt": p,
                    "ttft_ms": 0,
                    "total_ms": 0,
                    "tok_per_sec": 0,
                    "tokens": 0,
                    "format_ok": False,
                    "correct": False,
                    "raw_score": 0.0,
                    "weighted": 0.0,
                    "weight": gold_data[p]["scoring"].get("weight", 1.0),
                    "detail": {},
                    "error": "server did not become ready",
                }
                for p in CLEANUP_PROMPTS
            ]
        log("  server up")

        ml = model.lower()
        # Hybrid-thinking models default to emitting a reasoning block that burns
        # the max_tokens budget before any JSON. Disable thinking for this structured
        # output suite. Nemotron 3.5 uses the same enable_thinking chat-template flag.
        uses_think = any(
            k in ml for k in ("qwen3", "qwen-3", "gemma-4", "gemma4", "nemotron-3.5")
        )
        system = QWEN3_SYSTEM if uses_think else None

        if warmup:
            log("  warmup (small prompt to load weights into KV cache)")
            run_prompt_streaming(
                model,
                "_warmup",
                "Reply with the single word: OK",
                port=port,
                system_prompt=None,
                max_tokens=8,
                temperature=0.0,
            )

        results: list[dict] = []
        for prompt_name in CLEANUP_PROMPTS:
            print(f"  {prompt_name}...", end=" ", flush=True)
            prompt_text = load_prompt(prompt_name)
            r = run_prompt_streaming(
                model,
                prompt_name,
                prompt_text,
                port=port,
                system_prompt=system,
                max_tokens=max_tokens,
                disable_thinking=uses_think,
            )
            parsed = _extract_json_object(r["response"])
            scorer = CLEANUP_SCORERS[prompt_name]
            score_info = scorer(parsed, gold_data[prompt_name])
            weight = gold_data[prompt_name]["scoring"].get("weight", 1.0)
            row = {
                "model": model,
                "prompt": prompt_name,
                "ttft_ms": r["ttft_ms"],
                "total_ms": r["total_ms"],
                "tok_per_sec": r["tok_per_sec"],
                "tokens": r["tokens"],
                "format_ok": score_info["format_ok"],
                "correct": score_info["correct"],
                "raw_score": round(score_info["score"], 3),
                "weighted": round(score_info["score"] * weight, 3),
                "weight": weight,
                "detail": {
                    k: v for k, v in score_info.items()
                    if k not in ("score", "format_ok", "correct")
                },
                "error": r["error"],
            }
            results.append(row)
            status = "OK" if score_info["correct"] else (
                "PARTIAL" if score_info["score"] > 0 else "WRONG"
            )
            fmt = "json" if score_info["format_ok"] else "!json"
            print(
                f"{status} score={score_info['score']:.2f} [{fmt}] "
                f"TTFT={r['ttft_ms']:.0f}ms tps={r['tok_per_sec']:.1f}"
            )
        return results
    finally:
        log("  stopping server")
        stop_server(proc)


def build_leaderboard(all_results: list[dict]) -> list[dict]:
    totals: dict[str, dict] = {}
    for r in all_results:
        m = r["model"]
        b = totals.setdefault(
            m,
            {
                "model": m,
                "total_weighted": 0.0,
                "max_weighted": 0.0,
                "format_ok_count": 0,
                "correct_count": 0,
                "total_ms_sum": 0.0,
                "tps_samples": [],
                "tokens_sum": 0,
                "prompts": 0,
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

    board = []
    for m, b in totals.items():
        accuracy = b["total_weighted"] / b["max_weighted"] if b["max_weighted"] else 0.0
        avg_tps = sum(b["tps_samples"]) / len(b["tps_samples"]) if b["tps_samples"] else 0.0
        avg_tokens = b["tokens_sum"] / b["prompts"] if b["prompts"] else 0
        board.append(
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
    board.sort(key=lambda r: (-r["accuracy"], r["total_ms"]))
    return board


def print_board(title: str, board: list[dict]) -> None:
    print(f"\n{'=' * 115}\n{title}\n{'=' * 115}")
    print(
        f"{'Rank':<5} {'Model':<55} {'Accuracy':>9} {'Format':>8} "
        f"{'Correct':>8} {'Total(s)':>10} {'Avg tok/s':>10} {'Avg out tok':>12}"
    )
    print("-" * 115)
    for i, row in enumerate(board, 1):
        print(
            f"{i:<5} {row['model']:<55} {row['accuracy']:>9.3f} "
            f"{row['format_ok']:>8} {row['fully_correct']:>8} "
            f"{row['total_ms'] / 1000:>10.1f} {row['avg_tok_per_sec']:>10.1f} "
            f"{row.get('avg_tokens_out', 0):>12.0f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", help="Override model list (repeatable)")
    ap.add_argument("--port", type=int, default=8765, help="mlx_lm.server port")
    ap.add_argument("--warmup", action="store_true", help="Send a tiny warmup prompt before timing")
    ap.add_argument("--max-tokens", type=int, default=1024, help="Per-prompt max tokens (raise for reasoning models)")
    ap.add_argument(
        "--compare", default="benchmarks/results/cleanup-suite-20260424-090055.json",
        help="Path to Ollama cleanup-suite results JSON for side-by-side print",
    )
    args = ap.parse_args()

    models = args.model or MLX_CANDIDATES
    gold_path = PROMPTS_DIR / "cleanup_gold.json"
    gold_data = json.loads(gold_path.read_text())

    log(f"MLX models: {models}")
    log(f"Prompts: {CLEANUP_PROMPTS}")

    server_log_dir = RESULTS_DIR / "mlx-server-logs"
    server_log_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []
    t_start = time.time()
    for model in models:
        print(f"\n{'=' * 60}\nModel: {model}\n{'=' * 60}")
        try:
            all_results.extend(
                run_one_model(
                    model, port=args.port, gold_data=gold_data,
                    warmup=args.warmup, server_log_dir=server_log_dir,
                    max_tokens=args.max_tokens,
                )
            )
        except Exception as e:
            log(f"  fatal error: {e}")
            for p in CLEANUP_PROMPTS:
                all_results.append({
                    "model": model, "prompt": p, "ttft_ms": 0, "total_ms": 0,
                    "tok_per_sec": 0, "tokens": 0, "format_ok": False, "correct": False,
                    "raw_score": 0.0, "weighted": 0.0,
                    "weight": gold_data[p]["scoring"].get("weight", 1.0),
                    "detail": {}, "error": f"fatal: {e}",
                })

    elapsed = time.time() - t_start
    board = build_leaderboard(all_results)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = RESULTS_DIR / f"cleanup-suite-mlx-{ts}.json"
    out_path.write_text(json.dumps(
        {"runtime": "mlx", "results": all_results, "leaderboard": board, "elapsed_s": round(elapsed, 1)},
        indent=2,
    ))
    print_board(f"CLEANUP-SUITE LEADERBOARD — MLX  (elapsed {elapsed/60:.1f} min)", board)
    print(f"\nMLX results saved to: {out_path}")

    cmp_path = Path(args.compare)
    if cmp_path.exists():
        try:
            ollama_data = json.loads(cmp_path.read_text())
            print_board(
                f"CLEANUP-SUITE LEADERBOARD — OLLAMA  ({cmp_path.name})",
                ollama_data.get("leaderboard", []),
            )
        except Exception as e:
            log(f"Could not load Ollama compare file: {e}")


if __name__ == "__main__":
    main()
