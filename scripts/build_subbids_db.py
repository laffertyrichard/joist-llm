"""Build training-data/_derived/sub-bids.db in four resumable stages.

  spine   : filenames -> projects/bids rows (free, 100% coverage)
  ocr     : pdf/image -> _derived/subbid_md/<doc_id>.md   (skip if exists)
  extract : markdown  -> _derived/subbid_json/<doc_id>.json (skip if exists)
  ingest  : json sidecars -> line_items/trade_allocations + bids enrichment

Resumable: ocr/extract skip docs whose sidecar already exists, so a killed run
resumes by re-running the same command.

Usage:
  python scripts/build_subbids_db.py --stage spine
  python scripts/build_subbids_db.py --stage ocr     --project dickmann
  python scripts/build_subbids_db.py --stage extract --project dickmann \
      --base-url http://127.0.0.1:7100/v1 --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit
  python scripts/build_subbids_db.py --stage ingest
  python scripts/build_subbids_db.py --calibrate --project dickmann --base-url ... --model ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from joist_llm.domain.subbids import iter_subbid_docs  # noqa: E402
from joist_llm.domain.subbids_db import (  # noqa: E402
    build_spine,
    init_db,
    ingest_extraction,
)
from benchmarks.bid_extract_backends import extract_bid_mlx  # noqa: E402
from benchmarks.bid_extract_prompt import parse_and_postprocess  # noqa: E402
from benchmarks.bid_extract_text import extract_pdfplumber_text  # noqa: E402
from benchmarks.run_benchmarks import load_prompt  # noqa: E402
from benchmarks.run_ocr_mlx import transcribe_doc  # noqa: E402

ROOT = REPO / "training-data"
DERIVED = ROOT / "_derived"
DB = DERIVED / "sub-bids.db"
MD_DIR = DERIVED / "subbid_md"
JSON_DIR = DERIVED / "subbid_json"
OCR_MODEL = "mlx-community/olmOCR-7B-0725-8bit"


def _docs(project: str | None):
    for d in iter_subbid_docs(ROOT):
        if project and project.lower() not in d["folder_name"].lower():
            continue
        yield d


def stage_spine() -> None:
    init_db(DB)
    n = build_spine(ROOT, DB)
    print(f"spine: {n} docs across projects -> {DB}")


def stage_ocr(project: str | None, max_pages: int) -> None:
    MD_DIR.mkdir(parents=True, exist_ok=True)
    prompt = load_prompt("ocr_extract")
    text_ok = ocr_ok = skipped = errors = 0
    for d in _docs(project):
        out = MD_DIR / f"{d['doc_id']}.md"
        if out.exists():
            skipped += 1
            continue
        if d["file_format"] != "pdf":
            errors += 1  # image/docx tail: spine-only, logged not failed
            print(f"  skip non-pdf (tail): {d['filename']}")
            continue
        # pdfplumber-first: digital PDFs extract in ~0.1s; olmOCR (49s/page) is the
        # backup, fired only when a page is thin (<50 chars => likely scanned/image).
        # ponytail: any one thin page sends the WHOLE doc to olmOCR (helper's
        # needs_ocr_backup semantics) — conservative, favors recall over speed.
        try:
            res = extract_pdfplumber_text(d["path"])
        except Exception:  # noqa: BLE001 — unreadable by pdfplumber => let olmOCR try
            res = {"needs_ocr_backup": True, "text": ""}
        if not res["needs_ocr_backup"]:
            out.write_text(res["text"])
            text_ok += 1
            print(f"  text ok: {d['doc_id']} ({len(res['text'])} chars)")
            continue
        try:
            md, _ = transcribe_doc(OCR_MODEL, d["path"], prompt, dpi=200,
                                   max_side=2048, max_pages=max_pages, timeout_s=300)
            out.write_text(md)
            ocr_ok += 1
            print(f"  ocr ok: {d['doc_id']} ({len(md)} chars)")
        except Exception as e:  # noqa: BLE001 — log the tail, keep going
            errors += 1
            print(f"  ocr ERROR {d['doc_id']}: {type(e).__name__}: {e}")
    print(f"ocr: text={text_ok} ocr_backup={ocr_ok} skipped_cached={skipped} "
          f"tail/errors={errors} -> {MD_DIR}")


def stage_extract(project: str | None, base_url: str, model: str) -> None:
    JSON_DIR.mkdir(parents=True, exist_ok=True)
    ok = skipped = errors = 0
    for d in _docs(project):
        md = MD_DIR / f"{d['doc_id']}.md"
        out = JSON_DIR / f"{d['doc_id']}.json"
        if out.exists() or not md.exists():
            skipped += 1
            continue
        res = extract_bid_mlx(md.read_text(errors="ignore"), model=model, base_url=base_url)
        if res["error"]:
            errors += 1
            print(f"  extract ERROR {d['doc_id']}: {res['error']}")
            continue
        try:
            parsed = parse_and_postprocess(res["raw"])
        except Exception as e:  # noqa: BLE001
            errors += 1
            print(f"  postprocess ERROR {d['doc_id']}: {type(e).__name__}: {e}")
            continue
        out.write_text(json.dumps({"doc_id": d["doc_id"], "parsed": parsed,
                                   "wall_s": res["wall_s"]}, indent=1))
        ok += 1
        print(f"  extract ok: {d['doc_id']} ({res['wall_s']}s)")
    print(f"extract: ok={ok} skipped={skipped} errors={errors} -> {JSON_DIR}")


def stage_ingest(project: str | None) -> None:
    ok = missing = 0
    for d in _docs(project):
        sidecar = JSON_DIR / f"{d['doc_id']}.json"
        if not sidecar.exists():
            missing += 1
            continue
        rec = json.loads(sidecar.read_text())
        if rec.get("parsed"):
            ingest_extraction(DB, d["doc_id"], rec["parsed"])
            ok += 1
    print(f"ingest: enriched={ok} no_sidecar={missing} -> {DB}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["spine", "ocr", "extract", "ingest"])
    ap.add_argument("--calibrate", action="store_true",
                    help="run spine+ocr+extract+ingest for one --project, then report")
    ap.add_argument("--project", help="case-insensitive folder-name substring filter")
    ap.add_argument("--base-url", default="http://127.0.0.1:7100/v1")
    ap.add_argument("--model", default="mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit")
    ap.add_argument("--max-pages", type=int, default=8)
    args = ap.parse_args()

    if args.calibrate:
        if not args.project:
            ap.error("--calibrate requires --project")
        stage_spine()
        stage_ocr(args.project, args.max_pages)
        stage_extract(args.project, args.base_url, args.model)
        stage_ingest(args.project)
        _report(args.project)
        return 0

    if args.stage == "spine":
        stage_spine()
    elif args.stage == "ocr":
        stage_ocr(args.project, args.max_pages)
    elif args.stage == "extract":
        stage_extract(args.project, args.base_url, args.model)
    elif args.stage == "ingest":
        stage_ingest(args.project)
    else:
        ap.error("pass --stage or --calibrate")
    return 0


def _report(project: str | None) -> None:
    import sqlite3
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    where = "WHERE folder_path LIKE ?" if project else ""
    args = (f"%{project}%",) if project else ()
    total = con.execute(f"SELECT COUNT(*) FROM bids {where}", args).fetchone()[0]
    extracted = con.execute(
        f"SELECT COUNT(*) FROM bids {where + (' AND' if where else 'WHERE')} extract_status='ok'",
        args).fetchone()[0]
    matched = con.execute(
        f"SELECT COUNT(*) FROM bids {where + (' AND' if where else 'WHERE')} total_matches_filename=1",
        args).fetchone()[0]
    items = con.execute(
        "SELECT COUNT(*) FROM line_items WHERE bid_id IN "
        f"(SELECT id FROM bids {where})", args).fetchone()[0]
    print("\n=== CALIBRATION REPORT ===")
    print(f"project filter   : {project}")
    print(f"bids (spine)     : {total}")
    print(f"extracted ok     : {extracted}  ({extracted}/{total})")
    print(f"total match truth: {matched}/{extracted}")
    print(f"line items loaded: {items}")
    print("Decide on the full run (drop --project) from these numbers.")


if __name__ == "__main__":
    raise SystemExit(main())
