"""Deterministic construction dimension parsing.

Canonical unit is inches (float). Handles imperial construction notation:
feet-inches (14'-6"), bare inches (6"), bare feet (14'), unicode and ascii
fractions (9¾", 9 3/4"), and o.c. spacing notes. Returns None on non-dimensions
rather than guessing — a tool must never be 12x wrong (the 6"-as-feet bug).
"""
from __future__ import annotations

import re

from pydantic import BaseModel

_UNICODE_FRACTIONS = {
    "¼": 0.25, "½": 0.5, "¾": 0.75, "⅓": 1 / 3, "⅔": 2 / 3,
    "⅛": 0.125, "⅜": 0.375, "⅝": 0.625, "⅞": 0.875,
}


class Dimension(BaseModel):
    inches: float
    raw: str

    @property
    def feet(self) -> float:
        return self.inches / 12.0


def _normalize(text: str) -> str:
    s = text.strip()
    s = s.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    for u, v in _UNICODE_FRACTIONS.items():
        s = s.replace(u, f" {v}")  # 9¾ -> "9 0.75"
    s = re.sub(r"\b(o\.?\s*c\.?|on\s+center)\b", "", s, flags=re.IGNORECASE)
    s = re.sub(r"[.\s]+$", "", s)  # drop dangling punctuation left by o.c. stripping
    return s.strip()


def _num(token: str | None) -> float:
    """Parse '9', '9 0.75', '9 3/4', '3/4', '0.5' -> float inches component."""
    if not token:
        return 0.0
    token = token.strip()
    total = 0.0
    for part in token.split():
        if "/" in part:
            n, d = part.split("/", 1)
            total += float(n) / float(d)
        else:
            total += float(part)
    return total


def parse_dimension(text: str | None) -> Dimension | None:
    if not text or not str(text).strip():
        return None
    raw = str(text).strip()
    s = _normalize(raw)
    try:
        # feet (and optional inches): 14'  /  14'-6"  /  14' 6"
        m = re.search(r"(\d+(?:\.\d+)?)\s*'\s*[- ]?\s*([\d.\s/]+?)?\s*\"?\s*$", s)
        if m and "'" in s:
            feet = float(m.group(1))
            inch = _num(m.group(2))
            return Dimension(inches=feet * 12.0 + inch, raw=raw)

        # bare inches: 6"  /  9 3/4"  /  9 0.75" (normalized from 9¾)  /  3/4"
        m = re.search(r"([\d][\d.\s/]*?)\s*\"", s)
        if m:
            return Dimension(inches=_num(m.group(1)), raw=raw)
    except (ValueError, ZeroDivisionError):
        return None

    return None


def parse_size_pair(text: str | None) -> tuple[Dimension, Dimension] | None:
    """Parse tile-style NxN notation (16x16, 9¾x9¾) into two Dimensions (inches)."""
    if not text:
        return None
    s = _normalize(text)
    m = re.search(r"([\d.\s/]+?)\s*[x×]\s*([\d.\s/]+)", s)
    if not m:
        return None
    try:
        a, b = _num(m.group(1)), _num(m.group(2))
    except (ValueError, ZeroDivisionError):
        return None
    if a == 0.0 or b == 0.0:
        return None
    raw = str(text).strip()
    return Dimension(inches=a, raw=raw), Dimension(inches=b, raw=raw)
