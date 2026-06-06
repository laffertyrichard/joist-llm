# benchmarks/bid_extract_gate.py
"""Escalation gate: completeness + integrity checks on a parsed bid extraction.

A tier 'passes' only if its output clears every check; otherwise the cascade
escalates (ultimately to the cloud last-resort tier). The integrity checks are
the LLM-generation analog of the dots.ocr loop/truncation corruption surfaced
in docs/ocr-dickmann-subbids-comparison-2026-06-05.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

RECONCILE_TOL = 1.0  # dollars
MAX_EMPTY_LINE_ITEMS = 20  # more empty/dup rows than this == runaway repetition
ABSURD_AMOUNT = 1e9


@dataclass
class GateResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)


def _is_empty_item(it: dict) -> bool:
    desc = (it.get("description") or "").strip()
    total = it.get("total") or it.get("amount")
    return not desc and not total


def evaluate_gate(parsed: dict | None, raw: str, *, finish_reason: str | None) -> GateResult:
    reasons: list[str] = []

    if finish_reason == "length":
        reasons.append("truncated: generation hit max_tokens")

    if parsed is None:
        reasons.append("parse: output is not valid JSON")
        return GateResult(False, reasons)  # nothing more to check

    # Completeness (suite's existing required fields)
    if not parsed.get("trade"):
        reasons.append("missing required field: trade")
    amt = parsed.get("total_amount")
    if amt is None:
        reasons.append("missing required field: total_amount")

    # Integrity: amounts sane
    if isinstance(amt, (int, float)) and (amt < 0 or amt > ABSURD_AMOUNT):
        reasons.append(f"absurd total_amount: {amt}")

    # Integrity: runaway repetition (padded empty/dup line items)
    items = parsed.get("line_items") or []
    empties = sum(1 for it in items if isinstance(it, dict) and _is_empty_item(it))
    if empties > MAX_EMPTY_LINE_ITEMS:
        reasons.append(f"repetition: {empties} empty line_items")

    # Integrity: numbers reconcile (allocations sum ~ total_amount)
    allocs = parsed.get("trade_allocations") or []
    if isinstance(amt, (int, float)) and amt > 0 and allocs:
        alloc_sum = sum(a.get("amount", 0) or 0 for a in allocs if isinstance(a, dict))
        if abs(alloc_sum - amt) > RECONCILE_TOL:
            reasons.append(f"reconcile: trade_allocations sum {alloc_sum:.2f} != total {amt:.2f}")

    return GateResult(not reasons, reasons)
