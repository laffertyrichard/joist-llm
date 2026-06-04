"""Build the OCR benchmark eval manifest.

Recomputes the OCR-hard subset (in-scope sources whose local pypdf parse is ~empty
but whose LlamaParse silver label has content), draws a deterministic stratified
text-layer sample, and lists gold candidates. Writes ocr_eval_manifest.json, which
run_ocr_mlx.py consumes. Reuses src/joist_llm/rag/extract.py for scope/cache/parse
logic so source->silver mapping stays consistent with the parse pipeline.

Usage:
    python benchmarks/build_ocr_eval_set.py            # default sample/gold sizes
    python benchmarks/build_ocr_eval_set.py --sample 60 --gold 25
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # repo root, for the joist_llm pkg
from joist_llm.rag.extract import (  # noqa: E402  (installed editable; import works from root)
    _SCOPE_FOLDERS,
    DocxParser,
    PypdfParser,
    _cache_path,
    _in_scope,
    _page_count,
)

MANIFEST = Path(__file__).parent / "prompts" / "ocr_eval_manifest.json"
_FOLDERS = tuple(sorted(_SCOPE_FOLDERS))


def is_ocr_hard(local_text: str, silver_text: str, min_bytes: int = 50) -> bool:
    """OCR-hard = local parse ~empty AND silver has real content (cloud OCR added
    value). If silver is also empty, the doc is fully-failed, not OCR-hard."""
    return len(local_text.strip()) < min_bytes and len(silver_text.strip()) >= min_bytes


def silver_path(source: Path, root: Path, cache: Path) -> Path:
    """Silver markdown path for a source doc (mirrors the parse cache layout)."""
    return _cache_path(root, cache, source)


def _folder_of(path: Path) -> str:
    parts = {p.lower() for p in path.parts}
    for f in _FOLDERS:
        if f in parts:
            return f
    return "other"


def _local_text(path: Path) -> str | None:
    """Local pypdf/docx text, or None if the parser could not open the file at all
    (a parse-error — distinct from a successfully-opened but text-less scan)."""
    parser = DocxParser() if path.suffix.lower() == ".docx" else PypdfParser()
    try:
        return parser.to_markdown(path)
    except Exception:
        return None


def build_manifest(
    root: Path,
    cache: Path,
    sample_size: int = 60,
    gold_size: int = 25,
    min_bytes: int = 50,
) -> dict:
    """Three-way classification mirroring the recon scan: parse-error/fully-failed
    -> unreadable (excluded); pypdf-empty + silver-content -> ocr_hard; both have
    text -> text_layer (sampled into Tier C). Then draw a stratified sample + gold
    candidates and assemble the manifest."""
    ocr_hard: list[dict] = []
    text_layer: list[dict] = []
    unreadable = 0
    total_in_scope = 0

    for src in sorted(root.rglob("*")):
        if not _in_scope(src):
            continue
        total_in_scope += 1
        sp = silver_path(src, root, cache)
        silver_text = sp.read_text(encoding="utf-8", errors="ignore") if sp.exists() else ""
        local_text = _local_text(src)
        # parse-error, or text-less AND silver-less (fully-failed) -> excluded.
        if local_text is None or (
            len(local_text.strip()) < min_bytes and len(silver_text.strip()) < min_bytes
        ):
            unreadable += 1
            continue
        rec = {
            "id": str(src.relative_to(root)),
            "source": str(src),
            "silver": str(sp),
            "folder": _folder_of(src),
            "pages": _page_count(src),
        }
        if is_ocr_hard(local_text, silver_text, min_bytes):
            rec["tier"] = "ocr_hard"
            ocr_hard.append(rec)
        elif len(silver_text.strip()) >= min_bytes:
            text_layer.append(rec)

    sample = _stratified(text_layer, sample_size)
    for d in sample:
        d["tier"] = "sample"
    gold = _stratified([d for d in ocr_hard + sample], gold_size)
    gold_srcs = {d["source"] for d in gold}

    docs = ocr_hard + sample
    for d in docs:
        if d["source"] in gold_srcs:
            d["gold_candidate"] = True

    return {
        "in_scope_sources": total_in_scope,
        "counts": {
            "ocr_hard": len(ocr_hard),
            "text_layer": len(text_layer),
            "unreadable": unreadable,
            "sample": len(sample),
            "gold_candidates": len(gold_srcs),
        },
        "docs": docs,
    }


def _stratified(records: list[dict], size: int) -> list[dict]:
    """Deterministic stratified pick across folders, folder by folder in alphabetical
    order, evenly strided within each folder's sorted list. Unused quota from small
    folders is redistributed to later folders, so the result has exactly `size` items
    whenever the pool is large enough. No randomness (reproducible)."""
    if size <= 0 or not records:
        return []
    by_folder: dict[str, list[dict]] = {}
    for r in sorted(records, key=lambda d: d["source"]):
        by_folder.setdefault(r["folder"], []).append(r)
    picked: list[dict] = []
    remaining = size
    folders = sorted(by_folder)
    folders_left = len(folders)
    for f in folders:
        group = by_folder[f]
        quota = min(len(group), -(-remaining // folders_left))  # ceil division
        folders_left -= 1
        if quota <= 0:  # quota exhausted by earlier folders; take nothing here
            continue
        if quota >= len(group):
            picked.extend(group)
        else:
            stride = len(group) / quota
            picked.extend(group[int(i * stride)] for i in range(quota))
        remaining -= quota
    return picked[:size]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="training-data")
    ap.add_argument("--cache", default="training-data/_derived/rag_parsed")
    ap.add_argument("--sample", type=int, default=60)
    ap.add_argument("--gold", type=int, default=25)
    ap.add_argument("--out", default=str(MANIFEST))
    args = ap.parse_args()

    manifest = build_manifest(Path(args.root), Path(args.cache), args.sample, args.gold)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(manifest, indent=1))
    print(f"counts: {manifest['counts']}")
    print(f"wrote {len(manifest['docs'])} docs to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
