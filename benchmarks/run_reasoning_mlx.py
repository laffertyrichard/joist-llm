"""Reasoning-suite benchmark runner for MLX models.

Parallel to run_cleanup_mlx.py but targets the 5-prompt reasoning suite.
Reasoning models (QwQ, DeepSeek-R1 distills) emit long chain-of-thought,
so max_tokens defaults are much higher here.

Usage:
    python benchmarks/run_reasoning_mlx.py
    python benchmarks/run_reasoning_mlx.py --model mlx-community/QwQ-32B-4bit
    python benchmarks/run_reasoning_mlx.py --warmup --max-tokens 8192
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
    PROMPTS_DIR,
    REASONING_PROMPTS,
    REASONING_SCORERS,
    RESULTS_DIR,
    _extract_json_object,
    load_prompt,
)

MLX_CANDIDATES = [
    "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit",
    "mlx-community/QwQ-32B-4bit",
    "mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit",
    "mlx-community/DeepSeek-R1-Distill-Llama-70B-4bit",
]

QWEN3_SYSTEM = (
    "/no_think You must return ONLY a single JSON object. No explanation, no markdown."
)

REASONING_SYSTEM = (
    "You are solving a problem that requires step-by-step reasoning. "
    "Think through the problem carefully, then return ONLY a single JSON object "
    "as the final answer. Do NOT wrap the JSON in markdown fences. "
    "The JSON object must be the LAST thing in your response."
)


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def wait_for_server(port: int, timeout_s: int = 300) -> bool:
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
    """Launch mlx_lm.server via the no-MPI wrapper. See run_cleanup_mlx.py for rationale."""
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


def _pick_system_prompt(model: str) -> str | None:
    m = model.lower()
    if "qwen3" in m:
        return QWEN3_SYSTEM
    if "qwq" in m or "deepseek-r1" in m or "deepseek_r1" in m:
        return REASONING_SYSTEM
    return REASONING_SYSTEM


def run_prompt_streaming(
    model: str,
    prompt_name: str,
    prompt_text: str,
    *,
    port: int,
    system_prompt: str | None,
    max_tokens: int,
    temperature: float = 0.3,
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
    # See run_cleanup_mlx.py: Qwen3.x hybrid models need the template kwarg to
    # actually disable thinking ("/no_think" string is not honored by all builds).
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
            timeout=1800,  # reasoning models can take a while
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
    # Fallback to reasoning text if a thinking model emitted no final content.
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
    max_tokens: int,
    force_think: bool = False,
) -> list[dict]:
    log(f"Starting mlx_lm.server for {model} on :{port}")
    server_log = server_log_dir / f"server-{model.split('/')[-1]}.log"
    proc = start_server(model, port, server_log)

    try:
        if not wait_for_server(port, timeout_s=360):
            log(f"  server failed to come up — see {server_log}")
            return [
                {
                    "model": model,
                    "prompt": p,
                    "ttft_ms": 0, "total_ms": 0, "tok_per_sec": 0, "tokens": 0,
                    "format_ok": False, "correct": False,
                    "raw_score": 0.0, "weighted": 0.0,
                    "weight": gold_data[p]["scoring"].get("weight", 1.0),
                    "detail": {}, "error": "server did not become ready",
                }
                for p in REASONING_PROMPTS
            ]
        log("  server up")

        ml = model.lower()
        _hybrid = any(
            k in ml for k in ("qwen3", "qwen-3", "gemma-4", "gemma4", "nemotron-3.5")
        )
        uses_think = _hybrid and not force_think
        system = REASONING_SYSTEM if force_think else _pick_system_prompt(model)

        if warmup:
            log("  warmup (small prompt to load weights into KV cache)")
            run_prompt_streaming(
                model, "_warmup", "Reply with the single word: OK",
                port=port, system_prompt=None, max_tokens=8, temperature=0.0,
            )

        results: list[dict] = []
        for prompt_name in REASONING_PROMPTS:
            print(f"  {prompt_name}...", end=" ", flush=True)
            prompt_text = load_prompt(prompt_name)
            r = run_prompt_streaming(
                model, prompt_name, prompt_text,
                port=port, system_prompt=system, max_tokens=max_tokens,
                disable_thinking=uses_think,
            )
            parsed = _extract_json_object(r["response"])
            scorer = REASONING_SCORERS[prompt_name]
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
                f"tok_out={r['tokens']} tps={r['tok_per_sec']:.1f} "
                f"tot={r['total_ms']/1000:.1f}s"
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
    ap.add_argument("--warmup", action="store_true", help="Tiny warmup prompt before timing")
    ap.add_argument(
        "--max-tokens", type=int, default=8192,
        help="Per-prompt max tokens — reasoning models need headroom (default 8192)",
    )
    ap.add_argument(
        "--think", action="store_true",
        help="Allow qwen3.x hybrid models to think (do not force enable_thinking=false). "
             "Measures the reasoning ceiling; not comparable to the no_think baselines.",
    )
    args = ap.parse_args()

    models = args.model or MLX_CANDIDATES
    gold_path = PROMPTS_DIR / "reasoning_gold.json"
    gold_data = json.loads(gold_path.read_text())

    log(f"MLX models: {models}")
    log(f"Prompts: {REASONING_PROMPTS}")
    log(f"max_tokens per prompt: {args.max_tokens}")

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
                    force_think=args.think,
                )
            )
        except Exception as e:
            log(f"  fatal error: {e}")
            for p in REASONING_PROMPTS:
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
    out_path = RESULTS_DIR / f"reasoning-suite-mlx-{ts}.json"
    out_path.write_text(json.dumps(
        {"runtime": "mlx", "suite": "reasoning", "results": all_results,
         "leaderboard": board, "elapsed_s": round(elapsed, 1)},
        indent=2,
    ))
    print_board(f"REASONING-SUITE LEADERBOARD — MLX  (elapsed {elapsed/60:.1f} min)", board)
    print(f"\nMLX results saved to: {out_path}")


if __name__ == "__main__":
    main()
