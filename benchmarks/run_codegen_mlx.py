"""Codegen-suite benchmark runner for MLX models.

Execution-based: each prompt's response is run against a hidden test battery
(see codegen_tasks.py) and scored by fraction of cases passing. This is the
direct code-*generation* measurement the cleanup/reasoning suites never made.

Design decisions (see docs/findings.md + advisor notes):
  - temperature=0 (greedy) for reproducible pass@1 — single-sample at temp>0
    gives run-to-run variance that can swap rankings.
  - PRIMARY leaderboard is NO-THINK for every model (the only apples-to-apples
    comparison vs Qwen3-Coder, which is not a thinking model).
  - gemma-4 is ALWAYS forced no-think — even under --think — because think-ON
    runs away to the token cap (findings hard line #4).
  - --think measures the reasoning ceiling and is intended for a SINGLE-model
    invocation (abliterated), never the mixed default list.
  - Guards: zero-output → one retry (flaky abliterated cold-start), per-battery
    subprocess timeout lives in the scorer.

Usage:
    # primary no-think leaderboard across all candidates
    python benchmarks/run_codegen_mlx.py --warmup

    # the one extra row: abliterated with thinking on
    python benchmarks/run_codegen_mlx.py --warmup --think --max-tokens 8192 \\
        --model mlx-community/Huihui-Qwen3.6-27B-abliterated-4.5bit-msq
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
from benchmarks.codegen_tasks import CODE_PROMPTS, TASKS, score_codegen  # noqa: E402
from benchmarks.run_benchmarks import RESULTS_DIR, load_prompt  # noqa: E402

# No-think primary leaderboard. Anchor first (current champion), then the
# baseline-to-beat, then the challengers the proxy data flagged.
MLX_CANDIDATES = [
    "mlx-community/Qwen2.5-Coder-32B-Instruct-4bit",       # anchor / reference
    "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit",     # baseline to beat
    "mlx-community/Kimi-Linear-48B-A3B-Instruct-4bit",     # top cleanup challenger
    "mlx-community/Huihui-Qwen3.6-27B-abliterated-4.5bit-msq",  # accuracy ceiling
    "mlx-community/gemma-4-26b-a4b-it-4bit",               # fast (forced no-think)
    "mlx-community/Llama-3.3-70B-Instruct-4bit",           # slow, one row
]

CODEGEN_SYSTEM = (
    "You are an expert Python programmer. Return ONLY the requested Python code: "
    "no explanation, no commentary, no markdown code fences. The code must be "
    "directly executable as written."
)

MLX_TOOL_PYTHON = Path.home() / ".local/share/uv/tools/mlx-lm/bin/python"
MLX_SERVER_WRAPPER = Path(__file__).parent / "_mlx_server_no_mpi.py"


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def wait_for_server(port: int, timeout_s: int = 360) -> bool:
    url = f"http://127.0.0.1:{port}/v1/models"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(1)
    return False


def start_server(model: str, port: int, log_path: Path) -> subprocess.Popen:
    if not MLX_TOOL_PYTHON.exists():
        sys.exit(f"mlx-lm tool python not found at {MLX_TOOL_PYTHON}.")
    if not MLX_SERVER_WRAPPER.exists():
        sys.exit(f"Wrapper not found at {MLX_SERVER_WRAPPER}.")
    log_fp = open(log_path, "w")
    return subprocess.Popen(
        [
            str(MLX_TOOL_PYTHON), str(MLX_SERVER_WRAPPER),
            "--model", model, "--port", str(port), "--host", "127.0.0.1",
            "--log-level", "WARNING",
            "--trust-remote-code",  # Kimi-Linear / custom-arch models need this
        ],
        stdout=log_fp, stderr=subprocess.STDOUT,
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN),
    )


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
    model: str, prompt_text: str, *, port: int, system_prompt: str,
    max_tokens: int, disable_thinking: bool,
) -> dict:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt_text},
    ]
    payload = {
        "model": model, "messages": messages, "stream": True,
        "temperature": 0.0, "max_tokens": max_tokens,
    }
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
            json=payload, stream=True, timeout=1800,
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
    # Fall back to reasoning text only if the model emitted no final content
    # (e.g. thinking-on run where the answer is inside the reasoning stream).
    response_text = "".join(chunks) or "".join(reasoning_chunks)
    n_tokens = len(chunks)
    tps = (
        n_tokens / (end - first_token_time)
        if first_token_time and (end - first_token_time) > 0 else 0.0
    )
    return {
        "ttft_ms": round(ttft_ms, 1), "total_ms": round(total_ms, 1),
        "tokens": n_tokens, "tok_per_sec": round(tps, 1),
        "response": response_text, "error": error,
    }


def _thinking_disabled(model: str, force_think: bool) -> bool:
    """True => send enable_thinking=False. Gemma-4 is always disabled."""
    ml = model.lower()
    is_gemma = "gemma-4" in ml or "gemma4" in ml
    is_hybrid = (
        is_gemma
        or "qwen3" in ml
        or "qwen-3" in ml
        or "nemotron-3.5" in ml
    )
    if not is_hybrid:
        return False  # Kimi-Linear / Qwen2.5-Coder / Llama: not thinking models
    return is_gemma or not force_think


def run_one_model(
    model: str, *, port: int, warmup: bool, server_log_dir: Path,
    max_tokens: int, force_think: bool,
) -> list[dict]:
    log(f"Starting mlx_lm.server for {model} on :{port}")
    server_log = server_log_dir / f"server-{model.split('/')[-1]}.log"
    proc = start_server(model, port, server_log)
    disable_thinking = _thinking_disabled(model, force_think)
    mode = "think-ON" if (not disable_thinking and ("qwen3" in model.lower() or "gemma" in model.lower())) else "no-think"
    try:
        if not wait_for_server(port):
            log(f"  server failed to come up — see {server_log}")
            return [_blank_row(model, p, "server did not become ready") for p in CODE_PROMPTS]
        log(f"  server up — mode={mode}, max_tokens={max_tokens}, temp=0")

        if warmup:
            log("  warmup")
            run_prompt_streaming(
                model, "Reply with the single word: OK", port=port,
                system_prompt="You are helpful.", max_tokens=8,
                disable_thinking=disable_thinking,
            )

        results: list[dict] = []
        for prompt_name in CODE_PROMPTS:
            print(f"  {prompt_name}...", end=" ", flush=True)
            prompt_text = load_prompt(prompt_name)
            r = run_prompt_streaming(
                model, prompt_text, port=port, system_prompt=CODEGEN_SYSTEM,
                max_tokens=max_tokens, disable_thinking=disable_thinking,
            )
            # Guard: flaky zero-output cold start — retry once.
            if r["tokens"] == 0 and not r["error"]:
                print("(0 tokens, retry)", end=" ", flush=True)
                r = run_prompt_streaming(
                    model, prompt_text, port=port, system_prompt=CODEGEN_SYSTEM,
                    max_tokens=max_tokens, disable_thinking=disable_thinking,
                )
            sc = score_codegen(prompt_name, r["response"])
            row = {
                "model": model, "prompt": prompt_name, "mode": mode,
                "ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"],
                "tok_per_sec": r["tok_per_sec"], "tokens": r["tokens"],
                "format_ok": sc["format_ok"], "correct": sc["correct"],
                "raw_score": round(sc["score"], 3), "weighted": round(sc["score"], 3),
                "weight": 1.0,
                "detail": {k: v for k, v in sc.items()
                           if k not in ("score", "format_ok", "correct")},
                "error": r["error"],
                # Persist raw output for audit — codegen scores are only as
                # trustworthy as the code that produced them.
                "response": r["response"][:8000],
            }
            results.append(row)
            status = "OK" if sc["correct"] else ("PARTIAL" if sc["score"] > 0 else "FAIL")
            print(f"{status} {sc.get('passed', 0)}/{sc.get('total', TASKS[prompt_name]['total'])} "
                  f"score={sc['score']:.2f} tok={r['tokens']} tps={r['tok_per_sec']:.1f} "
                  f"t={r['total_ms']/1000:.1f}s")
        return results
    finally:
        log("  stopping server")
        stop_server(proc)


def _blank_row(model: str, prompt: str, err: str) -> dict:
    return {
        "model": model, "prompt": prompt, "mode": "n/a", "ttft_ms": 0,
        "total_ms": 0, "tok_per_sec": 0, "tokens": 0, "format_ok": False,
        "correct": False, "raw_score": 0.0, "weighted": 0.0, "weight": 1.0,
        "detail": {}, "error": err,
    }


def build_leaderboard(all_results: list[dict]) -> list[dict]:
    totals: dict[str, dict] = {}
    for r in all_results:
        # Distinguish a model's think-ON row from its no-think row.
        key = f"{r['model']} [{r.get('mode', 'no-think')}]"
        b = totals.setdefault(key, {
            "model": key, "score_sum": 0.0, "n": 0, "format_ok": 0,
            "correct": 0, "total_ms": 0.0, "tps": [], "passed": 0, "cases": 0,
        })
        b["score_sum"] += r["raw_score"]
        b["n"] += 1
        b["format_ok"] += int(r["format_ok"])
        b["correct"] += int(r["correct"])
        b["total_ms"] += r["total_ms"]
        if r["tok_per_sec"] > 0:
            b["tps"].append(r["tok_per_sec"])
        b["passed"] += r["detail"].get("passed", 0) or 0
        b["cases"] += r["detail"].get("total", 0) or 0

    board = []
    for key, b in totals.items():
        board.append({
            "model": key,
            "accuracy": round(b["score_sum"] / b["n"], 3) if b["n"] else 0.0,
            "tests_passed": f"{b['passed']}/{b['cases']}",
            "format_ok": f"{b['format_ok']}/{b['n']}",
            "fully_correct": f"{b['correct']}/{b['n']}",
            "total_ms": round(b["total_ms"], 0),
            "avg_tok_per_sec": round(sum(b["tps"]) / len(b["tps"]), 1) if b["tps"] else 0.0,
        })
    board.sort(key=lambda r: (-r["accuracy"], r["total_ms"]))
    return board


def print_board(title: str, board: list[dict]) -> None:
    print(f"\n{'=' * 120}\n{title}\n{'=' * 120}")
    print(f"{'Rank':<5}{'Model':<60}{'Acc':>7}{'Tests':>10}{'Fmt':>7}{'Correct':>9}{'Total(s)':>10}{'tok/s':>8}")
    print("-" * 120)
    for i, row in enumerate(board, 1):
        print(f"{i:<5}{row['model']:<60}{row['accuracy']:>7.3f}{row['tests_passed']:>10}"
              f"{row['format_ok']:>7}{row['fully_correct']:>9}{row['total_ms']/1000:>10.1f}"
              f"{row['avg_tok_per_sec']:>8.1f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", help="Override model list (repeatable)")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=2048,
                    help="Per-prompt cap. Functions are short; bump to 8192 for --think.")
    ap.add_argument("--think", action="store_true",
                    help="Allow qwen3.x hybrids to think (gemma-4 stays no-think regardless). "
                         "Intended for a single-model invocation; not comparable to the no-think board.")
    args = ap.parse_args()

    models = args.model or MLX_CANDIDATES
    log(f"Codegen models: {models}")
    log(f"Prompts: {CODE_PROMPTS}")
    log(f"max_tokens={args.max_tokens}  think={args.think}  temp=0")

    server_log_dir = RESULTS_DIR / "mlx-server-logs"
    server_log_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []
    t_start = time.time()
    for model in models:
        print(f"\n{'=' * 60}\nModel: {model}\n{'=' * 60}")
        try:
            all_results.extend(run_one_model(
                model, port=args.port, warmup=args.warmup,
                server_log_dir=server_log_dir, max_tokens=args.max_tokens,
                force_think=args.think,
            ))
        except Exception as e:
            log(f"  fatal error: {e}")
            all_results.extend(_blank_row(model, p, f"fatal: {e}") for p in CODE_PROMPTS)

    elapsed = time.time() - t_start
    board = build_leaderboard(all_results)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = RESULTS_DIR / f"codegen-suite-mlx-{ts}.json"
    out_path.write_text(json.dumps(
        {"runtime": "mlx", "suite": "codegen", "scoring": "execution (hidden tests)",
         "results": all_results, "leaderboard": board, "elapsed_s": round(elapsed, 1)},
        indent=2,
    ))
    print_board(f"CODEGEN-SUITE LEADERBOARD — MLX  (elapsed {elapsed/60:.1f} min)", board)
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
