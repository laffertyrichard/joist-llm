# tests/test_bid_extract_funnel.py
from __future__ import annotations

from benchmarks.bid_extract_funnel import resolve_doc, summarize


def test_resolves_at_tier0_when_fast_local_passes():
    tiers = [
        {"tier": 0, "gate_passed": True, "critical_pass": True},
        {"tier": 3, "gate_passed": True, "critical_pass": True},
    ]
    r = resolve_doc(tiers)
    assert r["resolved_tier"] == 0
    assert r["used_cloud"] is False
    assert r["correct"] is True


def test_escalates_to_cloud_when_locals_fail():
    tiers = [
        {"tier": 0, "gate_passed": False, "critical_pass": False},
        {"tier": 2, "gate_passed": False, "critical_pass": False},
        {"tier": 3, "gate_passed": True, "critical_pass": True},
    ]
    r = resolve_doc(tiers)
    assert r["resolved_tier"] == 3
    assert r["used_cloud"] is True


def test_gate_pass_but_wrong_is_still_resolved_but_incorrect():
    tiers = [
        {"tier": 0, "gate_passed": True, "critical_pass": False},
        {"tier": 3, "gate_passed": True, "critical_pass": True},
    ]
    r = resolve_doc(tiers)
    assert r["resolved_tier"] == 0
    assert r["used_cloud"] is False
    assert r["correct"] is False  # silently-wrong local pass — the danger case


def test_summarize_cloud_call_rate():
    docs = [
        {"resolved_tier": 0, "used_cloud": False, "correct": True},
        {"resolved_tier": 3, "used_cloud": True, "correct": True},
        {"resolved_tier": 2, "used_cloud": False, "correct": True},
        {"resolved_tier": 0, "used_cloud": False, "correct": False},
    ]
    s = summarize(docs)
    assert s["n"] == 4
    assert s["cloud_call_rate"] == 0.25
    assert s["accuracy"] == 0.75
    assert s["tier_counts"][0] == 2
