# tests/test_bid_extract_scorer.py
from __future__ import annotations

from benchmarks.bid_extract_scorer import score_against_truth, score_against_reference


def test_truth_hits_amount_trade_date():
    cand = {"trade": "cabinets", "total_amount": 120791.86, "bid_date": "2025-10-16"}
    truth = {"trade": "cabinets", "total_amount": 120791.86, "bid_date": "2025-10-16"}
    s = score_against_truth(cand, truth)
    assert s["amount_hit"] is True
    assert s["trade_hit"] is True
    assert s["date_hit"] is True
    assert s["critical_pass"] is True  # amount + trade both correct


def test_truth_amount_tolerance_and_miss():
    cand = {"trade": "tile", "total_amount": 120000.00, "bid_date": None}
    truth = {"trade": "cabinets", "total_amount": 120791.86, "bid_date": "2025-10-16"}
    s = score_against_truth(cand, truth)
    assert s["amount_hit"] is False  # outside $1 tolerance
    assert s["trade_hit"] is False
    assert s["critical_pass"] is False


def test_reference_list_field_f1():
    cand = {"exclusions": ["permits", "tax"], "inclusions": []}
    ref = {"exclusions": ["permits", "taxes"], "inclusions": []}
    s = score_against_reference(cand, ref)
    assert 0.0 < s["exclusions_f1"] <= 1.0
    assert s["inclusions_f1"] == 1.0  # both empty -> perfect agreement


def test_reference_boolean_and_scalar():
    cand = {"includes_materials": True, "vendor_name": "ACME Inc"}
    ref = {"includes_materials": True, "vendor_name": "ACME, Inc."}
    s = score_against_reference(cand, ref)
    assert s["includes_materials_match"] is True
    assert s["vendor_name_sim"] > 0.5


def test_trade_normalized_match_against_filename_token():
    # model normalizes to vocab; filename token is raw
    s = score_against_truth(
        {"trade": "electrical", "total_amount": 100.0},
        {"trade": "electric", "total_amount": 100.0},
    )
    assert s["trade_hit"] is True
    assert s["critical_pass"] is True


def test_out_of_vocab_token_accepts_curated_slug():
    s = score_against_truth(
        {"trade": "masonry", "total_amount": 50.0},
        {"trade": "chimney", "total_amount": 50.0},
    )
    assert s["trade_hit"] is True
    # a non-acceptable slug for the same token misses
    s2 = score_against_truth(
        {"trade": "plumbing", "total_amount": 50.0},
        {"trade": "chimney", "total_amount": 50.0},
    )
    assert s2["trade_hit"] is False


def test_critical_pass_when_truth_amount_missing_uses_trade_only():
    s = score_against_truth(
        {"trade": "appliances", "total_amount": 999.0},
        {"trade": "appliances", "total_amount": None},
    )
    assert s["amount_hit"] is False  # no truth amount to hit
    assert s["critical_pass"] is True  # trade alone carries it
