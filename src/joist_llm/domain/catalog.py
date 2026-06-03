"""Build one canonical cost catalog (SQLite) from the many duplicated per-project
cost_catalog spreadsheets. Pure logic (normalize, dedupe) is separated from I/O
(xlsx read, sqlite write) so it is unit-testable without fixtures on disk.
"""
from __future__ import annotations

import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import openpyxl

_HEADER_ALIASES = {
    "item": "item", "cost (low)": "cost_low", "cost (high)": "cost_high",
    "unit": "unit", "markup": "markup",
}


def normalize_item(name: str) -> str:
    return " ".join(str(name).strip().lower().split())


def _to_float(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def read_catalog_xlsx(path: Path) -> list[dict]:
    """Read a cost_catalog sheet into row dicts; skips non-catalog/blank sheets."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out: list[dict] = []
    try:
        for ws in wb.worksheets:
            rows = ws.iter_rows(values_only=True)
            try:
                header = [str(c).strip().lower() if c is not None else "" for c in next(rows)]
            except StopIteration:
                continue
            col = {_HEADER_ALIASES[h]: i for i, h in enumerate(header) if h in _HEADER_ALIASES}
            if "item" not in col or "cost_low" not in col:
                continue
            for r in rows:
                item = r[col["item"]] if col["item"] < len(r) else None
                if item is None or str(item).strip() == "":
                    continue
                out.append({
                    "item": str(item).strip(),
                    "cost_low": _to_float(r[col["cost_low"]]) if "cost_low" in col else None,
                    "cost_high": _to_float(r[col["cost_high"]]) if "cost_high" in col else None,
                    "unit": str(r[col["unit"]]).strip() if "unit" in col and r[col["unit"]] is not None else None,
                    "markup": _to_float(r[col["markup"]]) if "markup" in col else None,
                })
    finally:
        wb.close()
    return out


def dedupe_catalog(rows: list[dict]) -> list[dict]:
    """Collapse to one row per normalized item; keep the most common cost values."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(normalize_item(r["item"]), []).append(r)
    deduped: list[dict] = []
    for key, members in groups.items():
        low = Counter(m["cost_low"] for m in members if m["cost_low"] is not None)
        high = Counter(m["cost_high"] for m in members if m["cost_high"] is not None)
        unit = Counter(m["unit"] for m in members if m["unit"])
        markup = Counter(m["markup"] for m in members if m["markup"] is not None)
        deduped.append({
            "item_key": key,
            "item": members[0]["item"].strip(),
            "cost_low": low.most_common(1)[0][0] if low else None,
            "cost_high": high.most_common(1)[0][0] if high else None,
            "unit": unit.most_common(1)[0][0] if unit else None,
            "markup": markup.most_common(1)[0][0] if markup else None,
            "sources": len(members),
        })
    return deduped


def _write_catalog(db: Path, rows: list[dict]) -> int:
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as con:
        con.execute("DROP TABLE IF EXISTS catalog")
        con.execute(
            "CREATE TABLE catalog (item_key TEXT PRIMARY KEY, item TEXT, cost_low REAL, "
            "cost_high REAL, unit TEXT, markup REAL, sources INTEGER)"
        )
        con.executemany(
            "INSERT OR REPLACE INTO catalog VALUES (:item_key,:item,:cost_low,:cost_high,:unit,:markup,:sources)",
            rows,
        )
        con.commit()
    return len(rows)


def build_catalog(root: Path, db: Path) -> int:
    """Walk root for cost_catalog xlsx/xlsm, dedupe, write SQLite. Returns row count."""
    rows: list[dict] = []
    skipped = 0
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in {".xlsx", ".xlsm"} and "cost_catalog" in str(path.parent).lower():
            try:
                rows.extend(read_catalog_xlsx(path))
            except Exception:  # corrupt / locked workbook
                skipped += 1
                continue
    if skipped:
        print(f"build_catalog: skipped {skipped} unreadable workbook(s)")
    return _write_catalog(db, dedupe_catalog(rows))


def query_catalog(db: Path, item: str) -> dict | None:
    with closing(sqlite3.connect(db)) as con:
        con.row_factory = sqlite3.Row
        cur = con.execute("SELECT * FROM catalog WHERE item_key = ?", (normalize_item(item),))
        row = cur.fetchone()
    return dict(row) if row else None
