"""Field/content-agreement scorer for the OCR benchmark.

Primary metric: F1 between the normalized "fact bag" extracted from a local parse
and the same bag from the LlamaParse silver label. Robust to formatting/reordering;
not hostage to LlamaParse's exact prose. `markdown_similarity` is a diagnostic only.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

_STOP = {
    "the",
    "and",
    "for",
    "with",
    "this",
    "that",
    "from",
    "shall",
    "page",
    "are",
    "was",
    "will",
    "not",
    "all",
    "any",
    "per",
    "inc",
    "llc",
    "sub",
    "one",
    "two",
    "into",
    "such",
    "have",
    "been",
    "they",
    "their",
    "which",
    "each",
}
_CURRENCY = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?")
_DATE = re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b")
_NUM = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")
_CODE = re.compile(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b")
_WORD = re.compile(r"\b[a-z]{4,}\b")


def _norm_num(tok: str) -> str:
    return tok.replace("$", "").replace(",", "").replace(" ", "").rstrip(".")


def extract_facts(md: str) -> set[str]:
    """Normalized bag of facts: currency, dates, alphanumeric codes, bare numbers,
    and significant words. Each is namespaced so a number never collides with a word.
    """
    if not md:
        return set()
    facts: set[str] = set()
    for m in _CURRENCY.findall(md):
        facts.add("cur:" + _norm_num(m))
    for m in _DATE.findall(md):
        facts.add("date:" + m.replace("-", "/").replace(".", "/"))
    md_no_dates = _DATE.sub(" ", md)  # date components already captured above; drop the noise
    for m in _CODE.findall(md_no_dates):
        if any(c.isdigit() for c in m) and any(c.isalpha() for c in m):
            facts.add("code:" + m.lower())
    for m in _NUM.findall(md_no_dates):
        facts.add("num:" + _norm_num(m))
    for m in _WORD.findall(md.lower()):
        if m not in _STOP:
            facts.add("w:" + m)
    return facts


def _f1(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    p = inter / len(a) if a else 0.0
    r = inter / len(b) if b else 0.0
    return (2 * p * r / (p + r)) if (p + r) else 0.0


def fact_f1(local_md: str, silver_md: str) -> dict:
    """Precision/recall/F1 of the local fact bag against the silver fact bag.
    Two empty parses agree perfectly (1.0); an empty local vs non-empty silver = 0.0.
    `num_f1` is the same metric over numeric/currency/date/code facts only (prose
    words excluded) so a numeric OCR error is not diluted by matching boilerplate —
    the discriminating signal on OCR-hard docs. By convention a parse with no
    numeric/currency/date/code facts yields `num_f1 == 1.0` (both empty → perfect
    agreement), so prose-only docs don't surprise the Task 6 aggregation.
    """
    a, b = extract_facts(local_md), extract_facts(silver_md)
    if not a and not b:
        return {
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "num_f1": 1.0,
            "local_facts": 0,
            "silver_facts": 0,
            "overlap": 0,
        }
    inter = a & b
    precision = len(inter) / len(a) if a else 0.0
    recall = len(inter) / len(b) if b else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    num_a = {f for f in a if not f.startswith("w:")}
    num_b = {f for f in b if not f.startswith("w:")}
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "num_f1": round(_f1(num_a, num_b), 4),
        "local_facts": len(a),
        "silver_facts": len(b),
        "overlap": len(inter),
    }


def markdown_similarity(a: str, b: str) -> float:
    """Diagnostic only: raw character-sequence similarity ratio in [0, 1]."""
    return round(SequenceMatcher(None, a or "", b or "").ratio(), 4)
