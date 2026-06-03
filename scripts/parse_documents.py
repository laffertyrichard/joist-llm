"""Stage 1: parse the in-scope doc corpus (contract_proposal/bid_docs/arch_admin) to
cached markdown under training-data/_derived/rag_parsed/. Uses LlamaParse (cloud)
with a local pypdf/docx fallback. THIS SPENDS LLAMAPARSE QUOTA and sends client docs
to LlamaIndex's cloud.

Set LLAMA_CLOUD_API_KEY in the environment.

Usage:
    python scripts/parse_documents.py --estimate            # count pages, spend nothing
    python scripts/parse_documents.py --max-pages 2000      # parse up to a page budget
    python scripts/parse_documents.py --parser pypdf        # local only, no cloud/quota
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from joist_llm.rag.extract import (
    DocxParser,
    LlamaParseParser,
    PypdfParser,
    estimate_pages,
    parse_documents,
)


class _LocalParser:
    """Routes .docx to DocxParser, everything else to PypdfParser."""

    def __init__(self) -> None:
        self._pdf = PypdfParser()
        self._docx = DocxParser()

    def to_markdown(self, path: Path) -> str:
        if path.suffix.lower() == ".docx":
            return self._docx.to_markdown(path)
        return self._pdf.to_markdown(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="training-data")
    ap.add_argument("--cache", default="training-data/_derived/rag_parsed")
    ap.add_argument("--parser", choices=["llamaparse", "pypdf"], default="llamaparse")
    ap.add_argument("--max-pages", type=int, default=None)
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--estimate", action="store_true", help="count pages to parse, then exit")
    ap.add_argument(
        "--yes", action="store_true",
        help="confirm an uncapped LlamaParse run (no --max-pages/--max-docs budget)",
    )
    args = ap.parse_args()

    root, cache = Path(args.root), Path(args.cache)

    if args.estimate:
        print(f"pages to parse (in-scope, uncached): {estimate_pages(root, cache)}")
        return

    local = _LocalParser()
    if args.parser == "pypdf":
        primary: object = local
        fallback = None
    else:
        if not os.environ.get("LLAMA_CLOUD_API_KEY"):
            ap.error("LLAMA_CLOUD_API_KEY is unset; set it or use --parser pypdf")
        if args.max_pages is None and args.max_docs is None and not args.yes:
            ap.error(
                "refusing an uncapped LlamaParse run (spends quota, uploads client "
                "docs). Set --max-pages/--max-docs, pass --yes to run uncapped, or "
                "--estimate to dry-run."
            )
        primary = LlamaParseParser(api_key=os.environ.get("LLAMA_CLOUD_API_KEY"))
        fallback = local

    stats = parse_documents(
        root, cache, primary, fallback=fallback, max_docs=args.max_docs, max_pages=args.max_pages
    )
    print(
        f"parsed={stats['parsed']}  cached(skipped)={stats['skipped_cached']}  "
        f"failed={stats['failed']}  fallback_used={stats['fallback_used']}  "
        f"pages_used={stats['pages_used']}"
    )
    print(f"cache: {cache}")


if __name__ == "__main__":
    main()
