"""Stage 2+3: chunk the cached markdown -> embed -> sqlite-vec, into construction.db.
Local, free, re-runnable; costs no LlamaParse quota.

Usage:
    python scripts/build_rag_index.py
    python scripts/build_rag_index.py --parsed training-data/_derived/rag_parsed \
        --db training-data/_derived/construction.db
"""
from __future__ import annotations

import argparse
from pathlib import Path

from joist_llm.rag.embed import SentenceTransformerEmbedder
from joist_llm.rag.index import build_index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parsed", default="training-data/_derived/rag_parsed")
    ap.add_argument("--db", default="training-data/_derived/construction.db")
    args = ap.parse_args()

    parsed = Path(args.parsed)
    if not any(parsed.rglob("*.md")):
        ap.error(f"no .md files under {parsed}; run parse_documents.py first")

    embedder = SentenceTransformerEmbedder()
    n = build_index(parsed, Path(args.db), embedder)
    print(f"indexed {n} chunks into {args.db}")


if __name__ == "__main__":
    main()
