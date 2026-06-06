# tests/test_bid_extract_prompt.py
from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.bid_extract_prompt import (
    BID_EXTRACTION_SYSTEM_PROMPT,
    build_messages,
    parse_and_postprocess,
)

SUITE = Path("/Users/mccully/projects/mccully-construction-suite-test")


def test_build_messages_has_fewshot_and_final_user():
    system, messages = build_messages("Total $1,000.00 cabinets", vendor_hint="ACME")
    assert "construction bid extraction" in system.lower()
    assert messages[-1]["role"] == "user"
    assert "Total $1,000.00" in messages[-1]["content"]
    assert any(m["role"] == "assistant" for m in messages[:-1])


def test_parse_and_postprocess_fills_trade_allocations():
    raw = '{"trade": "cabinets", "total_amount": 1000.0, "line_items": []}'
    out = parse_and_postprocess(raw)
    assert out["trade_allocations"]  # ensure_trade_allocations populated it


def test_parse_and_postprocess_handles_garbage():
    assert parse_and_postprocess("not json at all") is None


def test_extra_system_appends_without_mutating_contract():
    from benchmarks.bid_extract_prompt import VENDOR_ATTRIBUTION_RULE

    base_system, _ = build_messages("Total $1.00 cabinets")
    aug_system, _ = build_messages("Total $1.00 cabinets", extra_system=VENDOR_ATTRIBUTION_RULE)
    assert aug_system == base_system + VENDOR_ATTRIBUTION_RULE
    assert "SUBCONTRACTOR" in aug_system
    assert "McCully" in aug_system
    # the copied contract itself does NOT contain the augmentation
    assert "SUBCONTRACTOR" not in base_system


def test_postprocess_survives_null_allocation_amount():
    """A model emitting `"amount": null` in trade_allocations must not crash
    postprocess (the suite source does; our copy guards it with `or 0`)."""
    raw = (
        '{"trade": "cabinets", "total_amount": 1000.0, '
        '"trade_allocations": [{"trade": "cabinets", "amount": null}], '
        '"line_items": []}'
    )
    out = parse_and_postprocess(raw)  # must not raise
    assert out is not None
    assert out["trade_allocations"][0]["trade"] == "cabinets"


@pytest.mark.skipif(not SUITE.exists(), reason="suite repo not present")
def test_system_prompt_matches_suite_source():
    src = (SUITE / "shared-libraries/utilities/llm_extraction_prompts.py").read_text()
    anchor = '"trade_allocations":'
    assert anchor in BID_EXTRACTION_SYSTEM_PROMPT
    assert anchor in src
    assert "windows_doors" in BID_EXTRACTION_SYSTEM_PROMPT
    assert "windows_doors" in src
