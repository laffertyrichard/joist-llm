"""Detect the three directly-trainable spreadsheet types and extract scope->output
rows. The header signatures are lifted from scripts/inventory_training_data.py (the
script that measured the ~690 pairs), reimplemented with openpyxl for consistency
with joist_llm.domain.catalog. cost_catalog sheets are recognized but skipped — they
are the retrieval layer, not eval pairs.
"""
from __future__ import annotations

from pathlib import Path

import openpyxl

# header keyword signatures: (must-match-one-of, also-match-one-of)
_SHEET_SIGNATURES: dict[str, tuple[set[str], set[str]]] = {
    "takeoff": ({"classification"}, {"quantity", "uom", "qty"}),
    "scope_price": ({"area", "room", "scope"}, {"price", "install"}),
    "cost_catalog": ({"item"}, {"cost", "markup"}),
    "materials": ({"material", "selection", "sku", "product"}, {"qty", "price", "cost", "unit"}),
}
TRAINABLE_TYPES = {"takeoff", "scope_price", "materials"}

# a "Unit Price"/"Unit Cost" header is a price column, never a UOM column
_UNIT_DISALLOW = {"price", "cost"}

# per-type logical-field -> header keywords (first matching column wins)
_FIELD_KEYWORDS: dict[str, dict[str, set[str]]] = {
    "takeoff": {
        "scope": {"classification", "description", "scope"},
        "quantity": {"quantity", "qty"},
        "unit": {"uom", "unit"},
        "price": {"price", "cost"},
    },
    "scope_price": {
        "scope": {"area", "room", "scope", "description"},
        "quantity": {"quantity", "qty"},
        "unit": {"unit", "uom"},
        "price": {"price", "install", "total"},
    },
    "materials": {
        "scope": {"material", "selection", "product", "sku", "description"},
        "quantity": {"qty", "quantity"},
        "unit": {"unit", "uom"},
        "price": {"price", "cost"},
    },
}


def _h(cell: object) -> str:
    return str(cell).strip().lower() if cell is not None else ""


def _to_float(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def classify_sheet(header: list[object]) -> str | None:
    """Return a known sheet type from the header row, or None."""
    hset = {_h(c) for c in header if _h(c)}

    def hit(keys: set[str]) -> bool:
        return any(any(k in h for h in hset) for k in keys)

    for stype, (must, also) in _SHEET_SIGNATURES.items():
        if hit(must) and hit(also):
            return stype
    return None


def _resolve_columns(stype: str, header: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for field, keys in _FIELD_KEYWORDS[stype].items():
        for i, h in enumerate(header):
            if not h or not any(k in h for k in keys):
                continue
            if field == "unit" and any(bad in h for bad in _UNIT_DISALLOW):
                continue  # "Unit Price"/"Unit Cost" is a price column, not a UOM
            out[field] = i
            break
    return out


def _cell(row: tuple, idx: int | None) -> object:
    if idx is None or idx >= len(row):
        return None
    return row[idx]


def iter_eval_rows(path: Path) -> list[dict]:
    """Return a list of {sheet_type, scope, quantity, unit, price, raw} for each trainable row."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out: list[dict] = []
    try:
        for ws in wb.worksheets:
            rows = ws.iter_rows(values_only=True)
            try:
                raw_header = next(rows)
            except StopIteration:
                continue
            stype = classify_sheet(list(raw_header))
            if stype not in TRAINABLE_TYPES:
                continue
            header = [_h(c) for c in raw_header]
            cols = _resolve_columns(stype, header)
            if "scope" not in cols:
                continue
            for r in rows:
                scope = _cell(r, cols.get("scope"))
                if scope is None or str(scope).strip() == "":
                    continue
                quantity = _to_float(_cell(r, cols.get("quantity")))
                unit_cell = _cell(r, cols.get("unit"))
                unit = (
                    str(unit_cell).strip()
                    if unit_cell is not None and str(unit_cell).strip()
                    else None
                )
                price = _to_float(_cell(r, cols.get("price")))
                if quantity is None and price is None:
                    continue  # no output value -> not a usable pair
                out.append({
                    "sheet_type": stype,
                    "scope": str(scope).strip(),
                    "quantity": quantity,
                    "unit": unit,
                    "price": price,
                    "raw": {"sheet": ws.title},
                })
    finally:
        wb.close()
    return out
