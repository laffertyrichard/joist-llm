# benchmarks/bid_extract_truth.py
"""Filename-encoded ground truth for sub_bid docs.

Sub_bid filenames carry trade (first '_'-token of the stem), a dollar amount
(a number WITH cents, e.g. 120,791.86 — or the malformed 59.579.42), and a
date (mm.dd.yy / mm.dd.yyyy). These are the objective fields we score the
extractors' output against — independent of any model.
"""

from __future__ import annotations

import re
from pathlib import Path

# Amount = digits with optional thousands separators then REQUIRED cents.
# Accepts 120,791.86, the malformed 59.579.42 (dots as thousands sep), and the
# sub-$1000 case 650.00. The trailing (?![\d.,]) lookahead rejects date
# fragments: in 03.06.26 the candidate 03.06 is followed by '.' so it fails,
# while real amounts are followed by '_' or end-of-stem.
_AMOUNT = re.compile(r"(?<![\d.])(\d{1,3}(?:[.,]\d{3})*[.,]\d{2})(?![\d.,])")
_DATE = re.compile(r"(?<!\d)(\d{1,2})\.(\d{1,2})\.(\d{2,4})(?!\d)")


def _to_amount(tok: str) -> float:
    """120,791.86 / 59.579.42 -> float. Last separator is the decimal point;
    all earlier separators are thousands and dropped."""
    # Split on the LAST separator (',' or '.') as the decimal.
    m = re.search(r"[.,](\d{2})$", tok)
    cents = m.group(1)
    whole = re.sub(r"[.,]", "", tok[: m.start()])
    return float(f"{whole}.{cents}")


def parse_filename_truth(filename: str) -> dict:
    """Return {'trade', 'total_amount', 'bid_date'} from a sub_bid filename.
    Missing pieces are None. trade is the first '_'-token of the stem."""
    stem = Path(filename).name.rsplit(".", 1)[0]  # strip extension only
    trade = stem.split("_", 1)[0].lower() or None

    amount = None
    am = _AMOUNT.search(stem)
    if am:
        amount = _to_amount(am.group(1))

    bid_date = None
    dm = _DATE.search(stem)
    if dm:
        mm, dd, yy = dm.groups()
        year = int(yy) if len(yy) == 4 else 2000 + int(yy)
        bid_date = f"{year:04d}-{int(mm):02d}-{int(dd):02d}"

    return {"trade": trade, "total_amount": amount, "bid_date": bid_date}
