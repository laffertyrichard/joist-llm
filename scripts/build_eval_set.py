"""Build the held-out construction eval set from the trainable spreadsheets under
training-data/ into a gitignored eval.jsonl + manifest.

Usage:
    python scripts/build_eval_set.py
    python scripts/build_eval_set.py --root training-data --out training-data/_derived/eval
"""
from __future__ import annotations

import argparse
from pathlib import Path

from joist_llm.eval.dataset import build_eval_set


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="training-data")
    ap.add_argument("--out", default="training-data/_derived/eval")
    args = ap.parse_args()

    manifest = build_eval_set(Path(args.root), Path(args.out))
    print(f"eval items: {manifest['n_items']}  ·  dropped (invalid unit): {manifest['n_dropped']}")
    print(f"by type: {manifest['by_type']}")
    print(f"deduped (same scope): {manifest['n_deduped']}")
    print(f"checksum: {manifest['checksum'][:12]}  ·  wrote {Path(args.out) / 'eval.jsonl'}")


if __name__ == "__main__":
    main()
