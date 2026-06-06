# benchmarks/bid_extract_funnel.py
"""Cascade resolution + aggregation. A doc resolves at the first tier whose gate
passes; if every local tier fails the gate it falls to the cloud last resort
(tier 3). 'correct' is judged by the resolving tier's critical_pass vs filename
truth — a gate-pass that is nonetheless wrong is resolved-but-incorrect (the
silent-failure case worth surfacing)."""

from __future__ import annotations

CLOUD_TIER = 3


def resolve_doc(tiers: list[dict]) -> dict:
    """tiers: ordered list of {tier, gate_passed, critical_pass}. Returns
    {resolved_tier, used_cloud, correct}."""
    for t in tiers:
        if t["tier"] == CLOUD_TIER:
            continue
        if t.get("gate_passed"):
            return {
                "resolved_tier": t["tier"],
                "used_cloud": False,
                "correct": bool(t.get("critical_pass")),
            }
    cloud = next((t for t in tiers if t["tier"] == CLOUD_TIER), None)
    return {
        "resolved_tier": CLOUD_TIER,
        "used_cloud": True,
        "correct": bool(cloud and cloud.get("critical_pass")),
    }


def summarize(docs: list[dict]) -> dict:
    n = len(docs)
    if not n:
        return {"n": 0, "cloud_call_rate": 0.0, "accuracy": 0.0, "tier_counts": {}}
    cloud = sum(1 for d in docs if d["used_cloud"])
    correct = sum(1 for d in docs if d["correct"])
    tier_counts: dict[int, int] = {}
    for d in docs:
        tier_counts[d["resolved_tier"]] = tier_counts.get(d["resolved_tier"], 0) + 1
    return {
        "n": n,
        "cloud_call_rate": round(cloud / n, 4),
        "accuracy": round(correct / n, 4),
        "tier_counts": tier_counts,
    }
