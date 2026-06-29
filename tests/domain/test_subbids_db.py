import sqlite3
from pathlib import Path

from joist_llm.domain.subbids_db import build_spine, init_db, ingest_extraction


def _make_corpus(tmp_path: Path) -> Path:
    proj = tmp_path / "2566R_muglia_6633_n_palm_canyon_dr" / "sub_bids"
    proj.mkdir(parents=True)
    (proj / "cabinets_vip_45,814.28_01.22.26.pdf").write_bytes(b"%PDF")
    (proj / "~cabinets_vip_40,000.00_01.20.26.pdf").write_bytes(b"%PDF")
    (proj / "electrical_chosen_co1_6,844.00_04.10.26.pdf").write_bytes(b"%PDF")
    return tmp_path


def test_build_spine_populates_projects_and_bids(tmp_path: Path):
    db = tmp_path / "sub-bids.db"
    init_db(db)
    n = build_spine(_make_corpus(tmp_path), db)
    assert n == 3

    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    proj = con.execute("SELECT * FROM projects").fetchone()
    assert proj["code"] == "2566R"
    assert proj["name"] == "muglia"

    cab = con.execute(
        "SELECT * FROM bids WHERE filename = 'cabinets_vip_45,814.28_01.22.26.pdf'"
    ).fetchone()
    assert cab["trade"] == "cabinets"
    assert cab["vendor"] == "vip"
    assert cab["amount"] == 45814.28
    assert cab["bid_date"] == "2026-01-22"
    assert cab["superseded"] == 0
    assert cab["project_code"] == "2566R"
    assert cab["ocr_status"] == "pending"

    sup = con.execute("SELECT superseded FROM bids WHERE filename LIKE '~%'").fetchone()
    assert sup["superseded"] == 1
    rev = con.execute("SELECT revision FROM bids WHERE filename LIKE '%co1%'").fetchone()
    assert rev["revision"] == 1


def test_build_spine_is_idempotent(tmp_path: Path):
    db = tmp_path / "sub-bids.db"
    init_db(db)
    corpus = _make_corpus(tmp_path)
    build_spine(corpus, db)
    build_spine(corpus, db)  # re-run must not duplicate
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM bids").fetchone()[0] == 3


def test_ingest_extraction_loads_line_items_and_validation(tmp_path: Path):
    db = tmp_path / "sub-bids.db"
    init_db(db)
    build_spine(_make_corpus(tmp_path), db)
    doc_id = "2566R_muglia_6633_n_palm_canyon_dr__cabinets_vip_45,814.28_01.22.26"

    parsed = {
        "vendor_name": "VIP Cabinets LLC",
        "trade": "cabinets",
        "total_amount": 45814.28,
        "scope_summary": "Custom frameless cabinets",
        "payment_terms": "50% deposit",
        "includes_materials": True,
        "includes_labor": True,
        "valid_until": None,
        "trade_allocations": [{"trade": "cabinets", "amount": 45814.28}],
        "line_items": [
            {"description": "Kitchen lowers", "quantity": 1, "unit": "LS",
             "unit_price": 32109.53, "total": 32109.53, "trade": "cabinets"},
            {"description": "Island", "quantity": 1, "unit": "LF",
             "unit_price": 9506.7, "total": 9506.7, "trade": "cabinets"},
        ],
    }
    ingest_extraction(db, doc_id, parsed)

    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    bid = con.execute("SELECT * FROM bids WHERE doc_id = ?", (doc_id,)).fetchone()
    assert bid["extract_status"] == "ok"
    assert bid["vendor_name"] == "VIP Cabinets LLC"
    assert bid["extracted_total"] == 45814.28
    assert bid["total_matches_filename"] == 1  # 45814.28 matches filename amount
    assert bid["includes_materials"] == 1

    items = con.execute(
        "SELECT * FROM line_items WHERE bid_id = ? ORDER BY id", (bid["id"],)
    ).fetchall()
    assert len(items) == 2
    assert items[0]["unit"] == "LS"
    assert items[1]["unit_price"] == 9506.7

    alloc = con.execute(
        "SELECT * FROM trade_allocations WHERE bid_id = ?", (bid["id"],)
    ).fetchall()
    assert len(alloc) == 1
    assert alloc[0]["amount"] == 45814.28


def test_ingest_extraction_total_mismatch_flagged(tmp_path: Path):
    db = tmp_path / "sub-bids.db"
    init_db(db)
    build_spine(_make_corpus(tmp_path), db)
    doc_id = "2566R_muglia_6633_n_palm_canyon_dr__cabinets_vip_45,814.28_01.22.26"
    ingest_extraction(db, doc_id, {"total_amount": 99999.0, "line_items": []})
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    bid = con.execute("SELECT * FROM bids WHERE doc_id = ?", (doc_id,)).fetchone()
    assert bid["total_matches_filename"] == 0


def test_ingest_extraction_is_idempotent(tmp_path: Path):
    db = tmp_path / "sub-bids.db"
    init_db(db)
    build_spine(_make_corpus(tmp_path), db)
    doc_id = "2566R_muglia_6633_n_palm_canyon_dr__cabinets_vip_45,814.28_01.22.26"
    parsed = {"total_amount": 45814.28,
              "line_items": [{"description": "x", "quantity": 1, "unit": "LS",
                              "unit_price": 1.0, "total": 1.0, "trade": "cabinets"}]}
    ingest_extraction(db, doc_id, parsed)
    ingest_extraction(db, doc_id, parsed)  # re-run must replace, not append
    con = sqlite3.connect(db)
    bid = con.execute("SELECT id FROM bids WHERE doc_id = ?", (doc_id,)).fetchone()
    n = con.execute("SELECT COUNT(*) FROM line_items WHERE bid_id = ?", (bid[0],)).fetchone()[0]
    assert n == 1
