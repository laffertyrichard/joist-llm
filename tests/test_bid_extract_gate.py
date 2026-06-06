# tests/test_bid_extract_gate.py
from __future__ import annotations

from benchmarks.bid_extract_gate import evaluate_gate


def _ok():
    return {
        "trade": "cabinets",
        "total_amount": 120791.86,
        "line_items": [{"description": "boxes", "total": 120791.86, "trade": "cabinets"}],
        "trade_allocations": [{"trade": "cabinets", "amount": 120791.86}],
    }


def test_clean_output_passes():
    r = evaluate_gate(_ok(), raw='{"trade": "..."}', finish_reason="stop")
    assert r.passed is True
    assert r.reasons == []


def test_unparseable_json_fails():
    r = evaluate_gate(None, raw="{trade: cabinets, ", finish_reason="stop")
    assert r.passed is False
    assert "parse" in " ".join(r.reasons)


def test_missing_required_fields_fails():
    r = evaluate_gate({"trade": "cabinets"}, raw="{}", finish_reason="stop")
    assert r.passed is False
    assert any("total_amount" in x for x in r.reasons)


def test_truncation_fails():
    r = evaluate_gate(_ok(), raw="{...", finish_reason="length")
    assert r.passed is False
    assert any("truncat" in x for x in r.reasons)


def test_runaway_repetition_fails():
    bad = _ok()
    bad["line_items"] = [{"description": "", "total": None}] * 300  # padded empties
    r = evaluate_gate(bad, raw="{}", finish_reason="stop")
    assert r.passed is False
    assert any("repetition" in x or "empty" in x for x in r.reasons)


def test_non_reconciling_totals_fails():
    bad = _ok()
    bad["line_items"] = [{"description": "x", "total": 5.0, "trade": "cabinets"}]
    bad["trade_allocations"] = [{"trade": "cabinets", "amount": 5.0}]
    # total_amount 120791.86 but allocations sum to 5.0 -> mismatch
    r = evaluate_gate(bad, raw="{}", finish_reason="stop")
    assert r.passed is False
    assert any("reconcil" in x for x in r.reasons)


def test_negative_amount_fails():
    bad = _ok()
    bad["total_amount"] = -10.0
    r = evaluate_gate(bad, raw="{}", finish_reason="stop")
    assert r.passed is False
