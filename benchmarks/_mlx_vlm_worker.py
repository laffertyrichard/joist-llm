"""One-shot MLX-VLM generation worker. Loads a vision model, runs a single
image+prompt on the MAIN THREAD (MLX/Metal cannot run off-main-thread), and
prints exactly one JSON line with the generated text and generation-only stats.

Spawned per (image, prompt) by run_vision_mlx.py under an OS-level `timeout`, so
a hung/slow call is killed cleanly without corrupting a shared model object.

Usage:
    python _mlx_vlm_worker.py --model <repo> --image <path> --prompt <text> \
        --max-tokens 8192 [--temperature 0.0]
Output (stdout, last line):
    {"text": "...", "prompt_tokens": N, "gen_tokens": N, "gen_tps": F, "peak_gb": F}
"""
from __future__ import annotations

import argparse
import json
import sys

from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    model, processor = load(args.model)
    config = load_config(args.model)
    formatted = apply_chat_template(processor, config, args.prompt, num_images=1)

    result = generate(
        model,
        processor,
        formatted,
        image=[args.image],
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        verbose=False,
    )

    # GenerationResult exposes .text plus token/timing fields; be defensive about names.
    text = getattr(result, "text", str(result))
    out = {
        "text": text,
        "prompt_tokens": getattr(result, "prompt_tokens", None),
        "gen_tokens": getattr(result, "generation_tokens", getattr(result, "gen_tokens", None)),
        "gen_tps": getattr(result, "generation_tps", getattr(result, "gen_tps", None)),
        "prompt_tps": getattr(result, "prompt_tps", None),
        "peak_gb": getattr(result, "peak_memory", None),
    }
    print("\n__RESULT__" + json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
