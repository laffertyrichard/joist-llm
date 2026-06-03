"""Stage 1: parse the in-scope doc corpus (contract_proposal/bid_docs/arch_admin) to
cached markdown under training-data/_derived/rag_parsed/. Uses LlamaParse (cloud)
with a local pypdf/docx fallback. THIS SPENDS LLAMAPARSE QUOTA and sends client docs
to LlamaIndex's cloud.

Set LLAMA_CLOUD_API_KEY in the environment.

Usage:
    python scripts/parse_documents.py --estimate            # count pages, spend nothing
    python scripts/parse_documents.py --max-pages 2000      # parse up to a page budget
    python scripts/parse_documents.py --parser pypdf        # local only, no cloud/quota

    # Re-OCR only the image-only/scanned docs pypdf left empty (always uses LlamaParse):
    python scripts/parse_documents.py --reparse-empty --estimate
        # count empties, total pages, and estimated cost — spends nothing
    python scripts/parse_documents.py --reparse-empty --max-pages 500
        # re-parse up to 500 pages of empties (LLAMA_CLOUD_API_KEY required)
    python scripts/parse_documents.py --reparse-empty --yes
        # uncapped re-parse run (LLAMA_CLOUD_API_KEY required, explicit --yes required)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from joist_llm.rag.extract import (
    DocxParser,
    LlamaParseParser,
    PypdfParser,
    _page_count,
    estimate_pages,
    find_empty_cached,
    parse_documents,
    reparse_empty,
)

_TIER_CREDITS_PER_PAGE = {"fast": 1, "agentic": 10, "agentic_plus": 45}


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
        "--yes",
        action="store_true",
        help="confirm an uncapped LlamaParse run (no --max-pages/--max-docs budget)",
    )
    ap.add_argument(
        "--reparse-empty",
        action="store_true",
        help="re-OCR only the image-only/scanned docs pypdf left empty (always uses LlamaParse)",
    )
    ap.add_argument(
        "--min-bytes",
        type=int,
        default=50,
        help="cache-entry size threshold below which a doc is considered empty (default 50)",
    )
    ap.add_argument(
        "--tier",
        default="agentic",
        choices=["fast", "agentic", "agentic_plus"],
        help="LlamaParse v2 tier for --reparse-empty (default agentic)",
    )
    args = ap.parse_args()

    root, cache = Path(args.root), Path(args.cache)

    # --reparse-empty branch: handled entirely here, then return.
    if args.reparse_empty:
        if args.estimate:
            empties = find_empty_cached(root, cache, args.min_bytes)
            pages = sum(_page_count(p) for p in empties)
            credits_per_page = _TIER_CREDITS_PER_PAGE.get(args.tier, 10)
            credits = pages * credits_per_page
            dollars = credits / 1000 * 1.25
            print(
                f"empties={len(empties)}  pages={pages}  tier={args.tier}  "
                f"credits={credits}  est_cost=${dollars:.2f}"
            )
            return
        if not os.environ.get("LLAMA_CLOUD_API_KEY"):
            ap.error("LLAMA_CLOUD_API_KEY is unset; set it or use --estimate")
        if args.max_pages is None and args.max_docs is None and not args.yes:
            ap.error(
                "refusing an uncapped re-parse run (spends quota, uploads client docs). "
                "Set --max-pages/--max-docs, pass --yes to run uncapped, or --estimate to dry-run."
            )
        parser = LlamaParseParser(api_key=os.environ.get("LLAMA_CLOUD_API_KEY"), tier=args.tier)
        stats = reparse_empty(
            root,
            cache,
            parser,
            min_bytes=args.min_bytes,
            max_docs=args.max_docs,
            max_pages=args.max_pages,
        )
        print(
            f"reparsed={stats['reparsed']}  still_empty={stats['still_empty']}  "
            f"failed={stats['failed']}  pages_used={stats['pages_used']}"
        )
        print(f"cache: {cache}")
        return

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
