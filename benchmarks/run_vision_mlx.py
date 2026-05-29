"""Vision-suite benchmark runner for MLX vision-language models (mlx-vlm).

Mirrors the Ollama `--vision` path in run_benchmarks.py, but serves the model
through mlx-vlm instead of Ollama. Each (image, prompt) is run in its own
subprocess (`_mlx_vlm_worker.py`) under an OS-level timeout because:
  - MLX/Metal generation must run on the main thread (a worker thread crashes
    with a fatal GIL error), so an in-process thread timeout is impossible; and
  - a per-call subprocess kill contains a hang/OOM to that one cell instead of
    corrupting a shared model object.

Thinking-model handling: Kimi-VL-A3B-Thinking emits a `◁think▷ … ◁/think▷`
reasoning block. We score only the post-think answer (the text after the closing
delimiter). A response with no closing delimiter = truncated mid-think = no
answer = failure (same rule as the text reasoning suite).

Large blueprints are pre-downscaled (long side -> --max-side, default 1568) to
bound memory/time — native resolution (up to 7200x4800) is what hung qwen2.5vl.

Usage:
    python benchmarks/run_vision_mlx.py
    python benchmarks/run_vision_mlx.py --model mlx-community/Kimi-VL-A3B-Thinking-2506-6bit
    python benchmarks/run_vision_mlx.py --prompt qa        # one prompt type
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmarks.run_benchmarks import (
    IMAGES_DIR,
    RESULTS_DIR,
    load_manifest,
    load_prompt,
    score_extraction,
)

MLX_VLM_PYTHON = Path("/Users/mccully/.local/share/uv/tools/mlx-vlm/bin/python")
WORKER = Path(__file__).parent / "_mlx_vlm_worker.py"
DEFAULT_MODEL = "mlx-community/Kimi-VL-A3B-Thinking-2506-6bit"
THINK_CLOSE = "◁/think▷"  # ◁/think▷  (Moonshot Kimi delimiter)
RESULT_MARKER = "__RESULT__"


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def resize_image(path: Path, max_side: int) -> Path:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    scale = min(1.0, max_side / max(w, h))
    if scale >= 1.0:
        return path
    im = im.resize((int(w * scale), int(h * scale)))
    out = Path(f"/tmp/_vlm_rsz_{path.stem}.png")
    im.save(out)
    return out


def split_think(text: str) -> tuple[str, bool]:
    """Return (post-think answer, had_closing_delimiter)."""
    if THINK_CLOSE in text:
        return text.split(THINK_CLOSE, 1)[1].strip(), True
    return text.strip(), False


def strip_special(text: str) -> str:
    for tok in ("<|im_assistant|>", "<|im_end|>", "<|im_middle|>", "<|media_pad|>"):
        text = text.replace(tok, "")
    return text.strip()


def run_one(model: str, image: Path, prompt_text: str, *, max_tokens: int,
            timeout_s: int) -> dict:
    """Spawn the worker for a single image+prompt. Timeout => failure cell."""
    cmd = [
        str(MLX_VLM_PYTHON), str(WORKER),
        "--model", model,
        "--image", str(image),
        "--prompt", prompt_text,
        "--max-tokens", str(max_tokens),
        "--temperature", "0.0",
    ]
    start = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"error": "TIMEOUT", "wall_s": round(time.perf_counter() - start, 1),
                "raw": "", "answer": "", "had_think_close": False, "stats": {}}
    wall = round(time.perf_counter() - start, 1)
    if proc.returncode != 0:
        return {"error": f"exit {proc.returncode}", "wall_s": wall, "raw": "",
                "answer": "", "had_think_close": False,
                "stderr": proc.stderr[-400:], "stats": {}}
    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith(RESULT_MARKER):
            payload = json.loads(line[len(RESULT_MARKER):])
            break
    if payload is None:
        return {"error": "no result line", "wall_s": wall, "raw": proc.stdout[-400:],
                "answer": "", "had_think_close": False, "stats": {}}
    raw = payload.get("text", "") or ""
    answer, had_close = split_think(raw)
    answer = strip_special(answer)
    return {
        "error": "", "wall_s": wall, "raw": raw, "answer": answer,
        "had_think_close": had_close,
        "stats": {k: payload.get(k) for k in
                  ("prompt_tokens", "gen_tokens", "gen_tps", "prompt_tps", "peak_gb")},
    }


def score_qa(answer: str, expected_contains: list[str]) -> dict:
    """Substring match on the POST-THINK answer only."""
    a = answer.lower()
    hit = any(exp.lower() in a for exp in expected_contains)
    return {"correct": hit, "expected_contains": expected_contains}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", help="Filter to a single prompt type (describe/extract/qa/schedule)")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-side", type=int, default=1568)
    ap.add_argument("--timeout", type=int, default=300, help="Per-call wall-clock ceiling (s)")
    args = ap.parse_args()

    if not MLX_VLM_PYTHON.exists():
        sys.exit(f"mlx-vlm python not found at {MLX_VLM_PYTHON}. `uv tool install mlx-vlm`.")

    manifest = load_manifest()
    results: list[dict] = []
    log(f"Model: {args.model}  max_tokens={args.max_tokens}  max_side={args.max_side}  timeout={args.timeout}s")

    for entry in manifest:
        src = IMAGES_DIR / entry["file"]
        if not src.exists():
            log(f"SKIP {entry['file']} (missing)")
            continue
        image = resize_image(src, args.max_side)
        ptypes = entry.get("prompt_types", ["describe"])
        if args.prompt:
            ptypes = [p for p in ptypes if p == args.prompt]

        for ptype in ptypes:
            if ptype == "qa":
                qtmpl = load_prompt("vision_qa")
                for q in entry.get("qa_questions", []):
                    prompt_text = qtmpl.replace("{question}", q["question"])
                    print(f"  {entry['file']}:qa  {q['question'][:50]}...", end=" ", flush=True)
                    r = run_one(args.model, image, prompt_text,
                                max_tokens=args.max_tokens, timeout_s=args.timeout)
                    sc = score_qa(r["answer"], q.get("expected_contains", []))
                    row = {"model": args.model, "image": entry["file"], "ptype": "qa",
                           "question": q["question"], "correct": sc["correct"],
                           "expected_contains": sc["expected_contains"], **r}
                    results.append(row)
                    print("OK" if not r["error"] else r["error"],
                          f"correct={sc['correct']} {r['wall_s']}s think_closed={r['had_think_close']}")
                continue

            if ptype == "describe":
                prompt_text = load_prompt("vision_describe")
            elif ptype == "extract":
                pf = entry.get("extract_prompt_file", "vision_extract_floor.txt")
                prompt_text = load_prompt(pf.replace(".txt", ""))
            elif ptype == "schedule":
                prompt_text = load_prompt("vision_schedule")
            else:
                continue

            print(f"  {entry['file']}:{ptype}...", end=" ", flush=True)
            r = run_one(args.model, image, prompt_text,
                        max_tokens=args.max_tokens, timeout_s=args.timeout)
            row = {"model": args.model, "image": entry["file"], "ptype": ptype, **r}
            if ptype in ("extract", "schedule"):
                key = "extract_expected" if ptype == "extract" else "schedule_expected"
                if key in entry:
                    sc = score_extraction(r["answer"], entry[key])
                    row["extract_score"] = sc["score"]
                    row["valid_json"] = sc["valid_json"]
            results.append(row)
            msg = r["error"] or "OK"
            extra = f" score={row.get('extract_score')}" if "extract_score" in row else ""
            print(f"{msg} {r['wall_s']}s think_closed={r['had_think_close']}{extra}")

    # summary
    qa = [r for r in results if r["ptype"] == "qa"]
    qa_correct = sum(1 for r in qa if r["correct"])
    ok = [r for r in results if not r["error"]]
    tps = [r["stats"].get("gen_tps") for r in ok if r["stats"].get("gen_tps")]
    peak = [r["stats"].get("peak_gb") for r in ok if r["stats"].get("peak_gb")]
    print("\n" + "=" * 70)
    print(f"VISION-SUITE (MLX) — {args.model}")
    print(f"  cells: {len(results)}  ok: {len(ok)}  errors: {len(results)-len(ok)}")
    print(f"  QA: {qa_correct}/{len(qa)} correct")
    if tps:
        print(f"  gen tok/s avg: {sum(tps)/len(tps):.1f}   peak mem max: {max(peak):.1f} GB")
    print("=" * 70)

    RESULTS_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"vision-suite-mlx-{ts}.json"
    out.write_text(json.dumps({"runtime": "mlx-vlm", "model": args.model,
                               "max_side": args.max_side, "max_tokens": args.max_tokens,
                               "results": results}, indent=1))
    print(f"saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
