"""SQLite schema + spine builder + extraction ingest for sub-bids.db.

Stage 1 (build_spine) is the filename backbone: 100% coverage, no OCR.
Stage 4 (ingest_extraction) layers LLM line items onto a bids row.
Pure sqlite + dict mapping — no model calls — so it is unit-testable.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from benchmarks.bid_extract_truth import parse_filename_truth
from joist_llm.domain.subbids import (
    iter_subbid_docs,
    parse_project_folder,
    parse_subbid_filename,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects(
  code TEXT, name TEXT, address TEXT, folder_path TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS bids(
  id INTEGER PRIMARY KEY,
  project_code TEXT, folder_path TEXT, doc_id TEXT UNIQUE, filename TEXT,
  trade TEXT, vendor TEXT, amount REAL, bid_date TEXT,
  superseded INTEGER, revision INTEGER, file_format TEXT,
  ocr_status TEXT DEFAULT 'pending', extract_status TEXT DEFAULT 'pending',
  extracted_total REAL, total_matches_filename INTEGER,
  vendor_name TEXT, scope_summary TEXT, payment_terms TEXT,
  includes_materials INTEGER, includes_labor INTEGER, valid_until TEXT
);
CREATE TABLE IF NOT EXISTS line_items(
  id INTEGER PRIMARY KEY, bid_id INTEGER,
  description TEXT, quantity REAL, unit TEXT, unit_price REAL, total REAL, trade TEXT
);
CREATE TABLE IF NOT EXISTS trade_allocations(
  id INTEGER PRIMARY KEY, bid_id INTEGER, trade TEXT, amount REAL
);
"""


def init_db(db: Path) -> None:
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as con:
        con.executescript(SCHEMA)
        con.commit()


def build_spine(root: Path, db: Path) -> int:
    """Insert projects + one bids row per doc from filenames. Idempotent
    (INSERT OR IGNORE on the unique folder_path / doc_id). Returns docs seen."""
    seen = 0
    with closing(sqlite3.connect(db)) as con:
        for doc in iter_subbid_docs(root):
            proj = parse_project_folder(doc["folder_name"])
            con.execute(
                "INSERT OR IGNORE INTO projects(code, name, address, folder_path) "
                "VALUES (?,?,?,?)",
                (proj["code"], proj["name"], proj["address"], doc["folder_path"]),
            )
            sb = parse_subbid_filename(doc["filename"])
            truth = parse_filename_truth(doc["filename"])
            con.execute(
                "INSERT OR IGNORE INTO bids("
                "project_code, folder_path, doc_id, filename, trade, vendor, amount, "
                "bid_date, superseded, revision, file_format) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    proj["code"], doc["folder_path"], doc["doc_id"], doc["filename"],
                    truth["trade"] or (sb.trade if sb else None),
                    sb.vendor if sb else None,
                    truth["total_amount"] if truth["total_amount"] is not None
                    else (sb.amount if sb else None),
                    truth["bid_date"],
                    int(bool(sb and sb.superseded)),
                    int(bool(sb and sb.revision)),
                    doc["file_format"],
                ),
            )
            seen += 1
        con.commit()
    return seen


def _f(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _b(value) -> int | None:
    return None if value is None else int(bool(value))


def ingest_extraction(db: Path, doc_id: str, parsed: dict) -> None:
    """Layer a parsed extraction (the sidecar's `parsed` dict) onto its bid row:
    enrich bids, replace its line_items/trade_allocations. Idempotent per doc_id.
    Sets total_matches_filename by comparing extracted total to the filename amount.
    """
    with closing(sqlite3.connect(db)) as con:
        row = con.execute(
            "SELECT id, amount FROM bids WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"no bid row for doc_id {doc_id!r} (run build_spine first)")
        bid_id, filename_amount = row

        extracted_total = _f(parsed.get("total_amount"))
        matches = None
        if extracted_total is not None and filename_amount is not None:
            matches = int(abs(extracted_total - filename_amount) < 0.01)

        con.execute(
            "UPDATE bids SET extract_status='ok', extracted_total=?, "
            "total_matches_filename=?, vendor_name=?, scope_summary=?, payment_terms=?, "
            "includes_materials=?, includes_labor=?, valid_until=? WHERE id=?",
            (
                extracted_total, matches,
                parsed.get("vendor_name"), parsed.get("scope_summary"),
                parsed.get("payment_terms"),
                _b(parsed.get("includes_materials")), _b(parsed.get("includes_labor")),
                parsed.get("valid_until"), bid_id,
            ),
        )
        # replace children so re-ingest is idempotent
        con.execute("DELETE FROM line_items WHERE bid_id = ?", (bid_id,))
        con.execute("DELETE FROM trade_allocations WHERE bid_id = ?", (bid_id,))
        con.executemany(
            "INSERT INTO line_items(bid_id, description, quantity, unit, unit_price, total, trade) "
            "VALUES (?,?,?,?,?,?,?)",
            [
                (bid_id, li.get("description"), _f(li.get("quantity")), li.get("unit"),
                 _f(li.get("unit_price")), _f(li.get("total")), li.get("trade"))
                for li in (parsed.get("line_items") or [])
            ],
        )
        con.executemany(
            "INSERT INTO trade_allocations(bid_id, trade, amount) VALUES (?,?,?)",
            [
                (bid_id, ta.get("trade"), _f(ta.get("amount")))
                for ta in (parsed.get("trade_allocations") or [])
            ],
        )
        con.commit()
