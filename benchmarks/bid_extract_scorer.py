# benchmarks/bid_extract_scorer.py
"""Field-typed scoring of a candidate bid extraction.

score_against_truth: objective fields (total_amount, trade, bid_date) vs the
filename-encoded ground truth — the only hard truth we have.
score_against_reference: agreement vs the cloud-oracle reference for fields with
no independent truth (lists via set-F1, scalars via token-set similarity).
"""

from __future__ import annotations

import re

AMOUNT_TOL = 1.0


def _norm_tokens(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(w) > 2}


def _set_f1(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    p = inter / len(a) if a else 0.0
    r = inter / len(b) if b else 0.0
    return round((2 * p * r / (p + r)) if (p + r) else 0.0, 4)


def _list_f1(a: list, b: list) -> float:
    sa = set().union(*[_norm_tokens(str(x)) for x in a]) if a else set()
    sb = set().union(*[_norm_tokens(str(x)) for x in b]) if b else set()
    return _set_f1(sa, sb)


# Filename trade tokens -> acceptable normalized vocab slug(s). The model is told to
# normalize to the 22-slug vocab; the filename token is raw. A set allows defensible
# variation on ambiguous trades (chimney/fireplace/ceiling). Curated for the Dickmann
# sub_bids corpus; extend as new tokens appear.
_TRADE_TOKEN_TO_VOCAB = {
    "castconcrete": {"concrete"},
    "ceiling": {"drywall", "framing", "specialty", "roofing"},  # metal fascia spans these
    "chimney": {"masonry", "specialty"},
    "demo": {"demolition"},
    "demojunk": {"demolition"},
    "doors": {"windows_doors"},
    "electric": {"electrical"},
    "fire": {"specialty"},
    "fireplace": {"specialty", "masonry"},
}


def _acceptable_trades(token: str) -> set[str]:
    """Vocab slug(s) that count as a correct normalization of a filename token.
    Tokens that are already a vocab slug (e.g. cabinets, flooring) accept themselves."""
    t = (token or "").lower()
    return _TRADE_TOKEN_TO_VOCAB.get(t, {t})


def score_against_truth(cand: dict, truth: dict) -> dict:
    ca, ta = cand.get("total_amount"), truth.get("total_amount")
    amount_hit = ta is not None and isinstance(ca, (int, float)) and abs(ca - ta) <= AMOUNT_TOL
    trade_hit = bool(truth.get("trade")) and (
        (cand.get("trade") or "").lower() in _acceptable_trades(truth["trade"])
    )
    td, cd = truth.get("bid_date"), cand.get("bid_date")
    date_hit = bool(td) and cd == td
    truth_has_amount = truth.get("total_amount") is not None
    critical_pass = trade_hit and (amount_hit or not truth_has_amount)
    return {
        "amount_hit": bool(amount_hit),
        "trade_hit": bool(trade_hit),
        "date_hit": bool(date_hit),
        "critical_pass": bool(critical_pass),
    }


def score_against_reference(cand: dict, ref: dict) -> dict:
    out = {
        "exclusions_f1": _list_f1(cand.get("exclusions") or [], ref.get("exclusions") or []),
        "inclusions_f1": _list_f1(cand.get("inclusions") or [], ref.get("inclusions") or []),
        "line_items_f1": _list_f1(cand.get("line_items") or [], ref.get("line_items") or []),
        "vendor_name_sim": _set_f1(
            _norm_tokens(cand.get("vendor_name") or ""),
            _norm_tokens(ref.get("vendor_name") or ""),
        ),
        "scope_summary_sim": _set_f1(
            _norm_tokens(cand.get("scope_summary") or ""),
            _norm_tokens(ref.get("scope_summary") or ""),
        ),
    }
    for b in ("includes_materials", "includes_labor"):
        out[f"{b}_match"] = cand.get(b) == ref.get(b)
    return out
