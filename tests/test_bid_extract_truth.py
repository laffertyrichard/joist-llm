# tests/test_bid_extract_truth.py
from __future__ import annotations

from benchmarks.bid_extract_truth import parse_filename_truth


def test_trade_prefix_and_amount_and_date():
    t = parse_filename_truth("cabinets_public_house_2629_120,791.86_10.16.25.pdf")
    assert t["trade"] == "cabinets"
    assert t["total_amount"] == 120791.86
    assert t["bid_date"] == "2025-10-16"


def test_doors_with_iso_token_in_name():
    t = parse_filename_truth("doors_gfb_20260331_2,972.01_03.31.26.pdf")
    assert t["trade"] == "doors"
    assert t["total_amount"] == 2972.01
    assert t["bid_date"] == "2026-03-31"


def test_malformed_amount_dotted_thousands():
    # 59.579.42 -> $59,579.42 (two dots: first is a thousands sep)
    t = parse_filename_truth("flooring_pucketts_es517289_59.579.42_10.24.25.pdf")
    assert t["total_amount"] == 59579.42


def test_missing_amount_or_date_is_none():
    t = parse_filename_truth("appliances_az_appl_131669_full_specs_03.06.26.pdf")
    assert t["trade"] == "appliances"
    assert t["total_amount"] is None  # 131669 is an id, not a $ amount with cents
    assert t["bid_date"] == "2026-03-06"


def test_sub_thousand_amount_no_separator():
    t = parse_filename_truth("demojunk_away_2042_650.00_03.05.26.pdf")
    assert t["total_amount"] == 650.00
    assert t["bid_date"] == "2026-03-05"
