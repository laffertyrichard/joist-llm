# tests/test_bid_extract_runner.py
from __future__ import annotations

import json

from benchmarks.run_bid_extract import build_doc_record, list_doc_ids


def test_list_doc_ids_from_md_dir(tmp_path):
    md = tmp_path / "ocr-md"
    md.mkdir()
    (md / "cabinets_public_house_2629_120,791.86_10.16.25.md").write_text("Total $120,791.86")
    (md / "doors_gfb_20260331_2,972.01_03.31.26.md").write_text("Total $2,972.01")
    ids = list_doc_ids(md)
    assert "doors_gfb_20260331_2,972.01_03.31.26" in ids
    assert len(ids) == 2


def test_build_doc_record_applies_gate_and_truth(tmp_path):
    doc_id = "doors_gfb_20260331_2,972.01_03.31.26"
    # The model normalizes the `doors` filename token to the vocab slug
    # `windows_doors`; the scorer accepts that as a trade hit (critical_pass).
    raw = json.dumps(
        {
            "trade": "windows_doors",
            "total_amount": 2972.01,
            "line_items": [{"description": "door", "total": 2972.01, "trade": "windows_doors"}],
            "trade_allocations": [{"trade": "windows_doors", "amount": 2972.01}],
        }
    )
    rec = build_doc_record(doc_id, raw=raw, finish_reason="stop", wall_s=1.2)
    assert rec["gate_passed"] is True
    assert rec["truth"]["critical_pass"] is True
    assert rec["parsed"]["trade"] == "windows_doors"
