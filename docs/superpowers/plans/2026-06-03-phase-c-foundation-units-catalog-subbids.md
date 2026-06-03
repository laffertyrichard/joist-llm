# Phase C Foundation — Unit Parser + Canonical Catalog + Sub-Bid Reference — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the deterministic, fully-local foundation of Phase C — a unit/dimension parser that kills the `6"`-as-feet bug, plus two SQLite builders (canonical cost catalog, sub-bid cost reference) over the project folders.

**Architecture:** A new `joist_llm.domain` subpackage with pure, well-tested functions. I/O (reading `.xlsx`, walking folders) is separated from logic (normalize, dedupe, parse) so the logic is unit-tested with in-memory data and `sqlite3` `:memory:`. Outputs land in a gitignored SQLite DB under `training-data/_derived/`. No network, no platform DB.

**Tech Stack:** Python 3.11, Pydantic v2, stdlib `sqlite3`, `openpyxl` (xlsx reading), pytest, ruff (line-length 99). Follows existing `src/joist_llm/` conventions.

---

## File Structure

- `src/joist_llm/domain/__init__.py` — subpackage marker, re-exports public API.
- `src/joist_llm/domain/units.py` — `Dimension` model, `parse_dimension`, `parse_size_pair`. The keystone tool.
- `src/joist_llm/domain/catalog.py` — `normalize_item`, `dedupe_catalog`, `read_catalog_xlsx`, `build_catalog`, `query_catalog`.
- `src/joist_llm/domain/subbids.py` — `SubBid` model, `parse_subbid_filename`, `resolve_current`, `build_subbid_reference`, `trade_priors`.
- `scripts/build_construction_db.py` — CLI: run both builders over `training-data/` → SQLite.
- `tests/domain/__init__.py`, `tests/domain/test_units.py`, `tests/domain/test_catalog.py`, `tests/domain/test_subbids.py`.
- Modify: `pyproject.toml` — add `domain` optional-deps group (`openpyxl`).

---

### Task 1: Subpackage scaffold + `domain` dependency group

**Files:**
- Create: `src/joist_llm/domain/__init__.py`
- Create: `tests/domain/__init__.py`
- Modify: `pyproject.toml` (optional-dependencies)

- [ ] **Step 1: Create the test package marker**

Create `tests/domain/__init__.py` (empty file):

```python
```

- [ ] **Step 2: Create the subpackage with a placeholder API surface**

Create `src/joist_llm/domain/__init__.py`:

```python
"""Phase C deterministic foundation: unit parsing + local construction data layer."""
from __future__ import annotations

__all__ = [
    "Dimension",
    "parse_dimension",
    "parse_size_pair",
    "SubBid",
    "parse_subbid_filename",
]
```

(Imports are added to `__all__`'s modules in later tasks; keep this list as the public contract.)

- [ ] **Step 3: Add the `domain` optional-dependency group**

In `pyproject.toml`, under `[project.optional-dependencies]`, add after the `benchmark` group:

```toml
domain = [
    "openpyxl>=3.1",
]
```

- [ ] **Step 4: Install and verify imports resolve**

Run: `pip install -e ".[dev,domain]"`
Expected: installs `openpyxl`; no errors.

Run: `python -c "import joist_llm.domain; print(joist_llm.domain.__all__)"`
Expected: prints the `__all__` list.

- [ ] **Step 5: Commit**

```bash
git add src/joist_llm/domain/__init__.py tests/domain/__init__.py pyproject.toml
git commit -m "feat(domain): scaffold domain subpackage + openpyxl dep group"
```

---

### Task 2: Unit/dimension parser (kills the `6\"` bug)

**Files:**
- Create: `src/joist_llm/domain/units.py`
- Test: `tests/domain/test_units.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/domain/test_units.py`:

```python
import pytest

from joist_llm.domain.units import Dimension, parse_dimension, parse_size_pair


@pytest.mark.parametrize(
    "text, inches",
    [
        ('6"', 6.0),            # THE BUG: six inches, never 72
        ('14\'-6"', 174.0),     # feet-inches
        ("14'", 168.0),         # bare feet
        ('16" o.c.', 16.0),     # strip spacing note
        ("3'-0\"", 36.0),       # zero inches
        ('9¾"', 9.75),          # unicode fraction
        ('9 3/4"', 9.75),       # ascii mixed fraction
        ('3/4"', 0.75),         # bare fraction
        ("2'-11 1/2\"", 35.5),  # feet + mixed fraction inches
    ],
)
def test_parse_dimension_inches(text, inches):
    dim = parse_dimension(text)
    assert dim is not None
    assert dim.inches == pytest.approx(inches)


def test_six_inches_is_not_six_feet():
    # Regression guard for the measured 12x error class.
    assert parse_dimension('6"').inches == 6.0
    assert parse_dimension('6"').feet == pytest.approx(0.5)


def test_parse_dimension_returns_none_on_garbage():
    assert parse_dimension("not a dimension") is None
    assert parse_dimension("") is None
    assert parse_dimension(None) is None


def test_dimension_feet_property():
    assert parse_dimension("14'").feet == pytest.approx(14.0)


def test_parse_size_pair():
    a, b = parse_size_pair("16x16")
    assert (a.inches, b.inches) == (16.0, 16.0)
    a, b = parse_size_pair("9¾x9¾")
    assert a.inches == pytest.approx(9.75)


def test_parse_size_pair_none():
    assert parse_size_pair("just one 16") is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/domain/test_units.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'joist_llm.domain.units'`.

- [ ] **Step 3: Write the implementation**

Create `src/joist_llm/domain/units.py`:

```python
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
    s = s.replace("’", "'").replace("‘", "'").replace("”", '"').replace("“", '"')
    for u, v in _UNICODE_FRACTIONS.items():
        s = s.replace(u, f" {v}")  # 9¾ -> "9 0.75"
    s = re.sub(r"\b(o\.?\s*c\.?|on\s+center)\b", "", s, flags=re.IGNORECASE)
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

    return None


def parse_size_pair(text: str | None) -> tuple[Dimension, Dimension] | None:
    """Parse tile-style NxN notation (16x16, 9¾x9¾) into two Dimensions (inches)."""
    if not text:
        return None
    s = _normalize(text)
    m = re.search(r"([\d.\s/]+?)\s*[x×]\s*([\d.\s/]+)", s)
    if not m:
        return None
    a, b = _num(m.group(1)), _num(m.group(2))
    if a == 0.0 or b == 0.0:
        return None
    raw = str(text).strip()
    return Dimension(inches=a, raw=raw), Dimension(inches=b, raw=raw)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/domain/test_units.py -v`
Expected: PASS (all parametrized cases + pair tests).

- [ ] **Step 5: Lint**

Run: `ruff check src/joist_llm/domain/units.py tests/domain/test_units.py`
Expected: no errors.

- [ ] **Step 6: Wire into the package API and commit**

Edit `src/joist_llm/domain/__init__.py` — add below the docstring, above `__all__`:

```python
from joist_llm.domain.units import Dimension, parse_dimension, parse_size_pair
```

Run: `python -c "from joist_llm.domain import parse_dimension; print(parse_dimension('6\"').inches)"`
Expected: prints `6.0`.

```bash
git add src/joist_llm/domain/units.py tests/domain/test_units.py src/joist_llm/domain/__init__.py
git commit -m "feat(domain): deterministic dimension parser (fixes 6\" unit bug)"
```

---

### Task 3: Canonical cost catalog builder (SQLite)

**Files:**
- Create: `src/joist_llm/domain/catalog.py`
- Test: `tests/domain/test_catalog.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/domain/test_catalog.py`:

```python
import sqlite3

import openpyxl
import pytest

from joist_llm.domain.catalog import (
    build_catalog,
    dedupe_catalog,
    normalize_item,
    query_catalog,
    read_catalog_xlsx,
)


def test_normalize_item():
    assert normalize_item("  Portable Toilet ") == "portable toilet"
    assert normalize_item("Dumpster\n") == "dumpster"


def test_dedupe_catalog_keeps_one_per_item_with_provenance():
    rows = [
        {"item": "Dumpster", "cost_low": 610, "cost_high": 610, "unit": "Monthly", "markup": 70},
        {"item": "dumpster", "cost_low": 600, "cost_high": 620, "unit": "Monthly", "markup": 70},
        {"item": "Portable Toilet", "cost_low": 350, "cost_high": 350, "unit": "Monthly", "markup": 70},
    ]
    deduped = dedupe_catalog(rows)
    assert len(deduped) == 2
    dump = next(r for r in deduped if r["item_key"] == "dumpster")
    assert dump["sources"] == 2  # both Dumpster rows collapsed


def test_read_catalog_xlsx(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Item", "Cost (Low)", "Cost (High)", "Unit", "Markup"])
    ws.append(["Portable Toilet", 350, 350, "Monthly", 70])
    ws.append([None, None, None, None, None])  # blank row ignored
    f = tmp_path / "cat.xlsx"
    wb.save(f)
    rows = read_catalog_xlsx(f)
    assert rows == [
        {"item": "Portable Toilet", "cost_low": 350.0, "cost_high": 350.0, "unit": "Monthly", "markup": 70.0}
    ]


def test_build_and_query_catalog(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Item", "Cost (Low)", "Cost (High)", "Unit", "Markup"])
    ws.append(["Dumpster", 610, 610, "Monthly", 70])
    proj = tmp_path / "2515R_demo" / "cost_catalog"
    proj.mkdir(parents=True)
    wb.save(proj / "catalog.xlsx")

    db = tmp_path / "construction.db"
    n = build_catalog(tmp_path, db)
    assert n == 1

    row = query_catalog(db, "dumpster")
    assert row["cost_low"] == 610.0
    assert row["unit"] == "Monthly"
    assert query_catalog(db, "nonexistent") is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/domain/test_catalog.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'joist_llm.domain.catalog'`.

- [ ] **Step 3: Write the implementation**

Create `src/joist_llm/domain/catalog.py`:

```python
"""Build one canonical cost catalog (SQLite) from the many duplicated per-project
cost_catalog spreadsheets. Pure logic (normalize, dedupe) is separated from I/O
(xlsx read, sqlite write) so it is unit-testable without fixtures on disk.
"""
from __future__ import annotations

import sqlite3
from collections import Counter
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
    con = sqlite3.connect(db)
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
    con.close()
    return len(rows)


def build_catalog(root: Path, db: Path) -> int:
    """Walk root for cost_catalog xlsx/xlsm, dedupe, write SQLite. Returns row count."""
    rows: list[dict] = []
    for path in root.rglob("*"):
        if path.suffix.lower() in {".xlsx", ".xlsm"} and "cost_catalog" in str(path.parent).lower():
            try:
                rows.extend(read_catalog_xlsx(path))
            except Exception:  # corrupt / locked workbook
                continue
    return _write_catalog(db, dedupe_catalog(rows))


def query_catalog(db: Path, item: str) -> dict | None:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    cur = con.execute("SELECT * FROM catalog WHERE item_key = ?", (normalize_item(item),))
    row = cur.fetchone()
    con.close()
    return dict(row) if row else None
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/domain/test_catalog.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Lint and commit**

Run: `ruff check src/joist_llm/domain/catalog.py tests/domain/test_catalog.py`
Expected: no errors.

```bash
git add src/joist_llm/domain/catalog.py tests/domain/test_catalog.py
git commit -m "feat(domain): canonical cost catalog builder (dedupe -> sqlite)"
```

---

### Task 4: Sub-bid cost reference builder (SQLite)

**Files:**
- Create: `src/joist_llm/domain/subbids.py`
- Test: `tests/domain/test_subbids.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/domain/test_subbids.py`:

```python
from joist_llm.domain.subbids import (
    SubBid,
    build_subbid_reference,
    parse_subbid_filename,
    resolve_current,
    trade_priors,
)


def test_parse_subbid_filename():
    sb = parse_subbid_filename("framing_leblanc_20251014_32,230.00_10.14.25.docx")
    assert sb.trade == "framing"
    assert sb.amount == 32230.0
    assert sb.superseded is False
    assert sb.revision is False


def test_parse_superseded_and_revision():
    assert parse_subbid_filename("~demo_dustsharkz_20251021_53,201.80_10.21.25.pdf").superseded is True
    assert parse_subbid_filename("countertops_accent_24176_109,627.91_rev_05.07.26.pdf").revision is True


def test_parse_trade_alias_and_artifact():
    assert parse_subbid_filename("doors_acme_1_500.00_01.01.26.pdf").trade == "door"
    assert parse_subbid_filename("x_weird_name.pdf") is None  # no amount -> unparseable


def test_resolve_current_drops_superseded():
    bids = [
        SubBid(trade="tile", vendor="vbs", amount=210754.41, superseded=False, revision=False),
        SubBid(trade="tile", vendor="vbs", amount=15647.42, superseded=True, revision=True),
    ]
    current = resolve_current(bids)
    assert len(current) == 1
    assert current[0].amount == 210754.41


def test_build_and_query(tmp_path):
    sb_dir = tmp_path / "2515R_demo" / "sub_bids"
    sb_dir.mkdir(parents=True)
    (sb_dir / "framing_leblanc_20251014_32,230.00_10.14.25.pdf").write_text("x")
    (sb_dir / "plumbing_accent_1_34,950.00_10.15.25.pdf").write_text("x")
    db = tmp_path / "construction.db"

    n = build_subbid_reference(tmp_path, db)
    assert n == 2

    framing = trade_priors(db, "framing")
    assert len(framing) == 1
    assert framing[0]["amount"] == 32230.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/domain/test_subbids.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'joist_llm.domain.subbids'`.

- [ ] **Step 3: Write the implementation**

Create `src/joist_llm/domain/subbids.py`:

```python
"""Parse sub-bid filenames ({trade}_{vendor}_{ref}_{amount}_{date}) into a local
cost-prior reference (SQLite). Filename is the label source; PDF scope extraction
is deferred to Phase A.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from pydantic import BaseModel

_TRADE_ALIASES = {
    "doors": "door", "windows": "window", "roofing": "roof", "cabinet": "cabinets",
    "countertop": "countertops", "appliance": "appliances", "fireplace": "fire", "chimney": "fire",
}
_MONEY = re.compile(r"^\d{1,3}(?:,\d{3})*(?:\.\d+)?$|^\d+(?:\.\d+)?$")


class SubBid(BaseModel):
    trade: str
    vendor: str | None = None
    amount: float | None = None
    superseded: bool = False
    revision: bool = False


def parse_subbid_filename(name: str) -> SubBid | None:
    stem = Path(name).stem
    superseded = stem.startswith("~")
    tokens = stem.lstrip("~").split("_")
    if len(tokens) < 2:
        return None
    amount = None
    for tok in reversed(tokens):
        cleaned = tok.replace(",", "")
        if _MONEY.match(tok) and any(c.isdigit() for c in tok) and len(cleaned) >= 3:
            amount = float(cleaned)
            break
    if amount is None:
        return None
    trade = tokens[0].lower()
    trade = _TRADE_ALIASES.get(trade, trade)
    if len(trade) <= 1 or trade.isdigit():
        return None
    vendor = tokens[1].lower() if len(tokens) > 1 else None
    revision = bool(re.search(r"\b(co\d*|rev)\b", stem.lower()))
    return SubBid(trade=trade, vendor=vendor, amount=amount, superseded=superseded, revision=revision)


def resolve_current(bids: list[SubBid]) -> list[SubBid]:
    """Drop `~`-prefixed superseded bids; keep the rest as current priors."""
    return [b for b in bids if not b.superseded]


def build_subbid_reference(root: Path, db: Path) -> int:
    bids: list[SubBid] = []
    for path in root.rglob("*"):
        if path.suffix.lower() in {".pdf", ".docx"} and "sub_bid" in str(path.parent).lower():
            parsed = parse_subbid_filename(path.name)
            if parsed:
                bids.append(parsed)
    current = resolve_current(bids)
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.execute("DROP TABLE IF EXISTS subbid_priors")
    con.execute(
        "CREATE TABLE subbid_priors (trade TEXT, vendor TEXT, amount REAL, revision INTEGER)"
    )
    con.executemany(
        "INSERT INTO subbid_priors VALUES (?,?,?,?)",
        [(b.trade, b.vendor, b.amount, int(b.revision)) for b in current],
    )
    con.commit()
    con.close()
    return len(current)


def trade_priors(db: Path, trade: str) -> list[dict]:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    cur = con.execute(
        "SELECT * FROM subbid_priors WHERE trade = ? ORDER BY amount DESC", (trade.lower(),)
    )
    rows = [dict(r) for r in cur.fetchall()]
    con.close()
    return rows
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/domain/test_subbids.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Wire into package API, lint, commit**

Edit `src/joist_llm/domain/__init__.py` — add below the units import:

```python
from joist_llm.domain.subbids import SubBid, parse_subbid_filename
```

Run: `ruff check src/joist_llm/domain/subbids.py tests/domain/test_subbids.py`
Expected: no errors.

```bash
git add src/joist_llm/domain/subbids.py tests/domain/test_subbids.py src/joist_llm/domain/__init__.py
git commit -m "feat(domain): sub-bid cost-prior reference builder (-> sqlite)"
```

---

### Task 5: CLI entry point + full-suite integration run

**Files:**
- Create: `scripts/build_construction_db.py`
- Test: `tests/domain/test_subbids.py` (already covers build); add a CLI smoke step here.

- [ ] **Step 1: Write the CLI**

Create `scripts/build_construction_db.py`:

```python
"""Build the local construction data layer (catalog + sub-bid priors) into one
gitignored SQLite DB from the project folders under training-data/.

Usage:
    python scripts/build_construction_db.py
    python scripts/build_construction_db.py --root training-data --db training-data/_derived/construction.db
"""
from __future__ import annotations

import argparse
from pathlib import Path

from joist_llm.domain.catalog import build_catalog
from joist_llm.domain.subbids import build_subbid_reference


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="training-data")
    ap.add_argument("--db", default="training-data/_derived/construction.db")
    args = ap.parse_args()

    root, db = Path(args.root), Path(args.db)
    n_cat = build_catalog(root, db)
    n_bid = build_subbid_reference(root, db)
    print(f"catalog: {n_cat} canonical items  ·  subbid_priors: {n_bid} current bids")
    print(f"wrote {db}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the CLI against the real folders**

Run: `python scripts/build_construction_db.py`
Expected: prints e.g. `catalog: <hundreds> canonical items · subbid_priors: ~2,517 current bids` and `wrote training-data/_derived/construction.db`. The DB lands under the gitignored `training-data/`.

- [ ] **Step 3: Spot-check the data layer end to end**

Run:
```bash
python -c "
from pathlib import Path
from joist_llm.domain.catalog import query_catalog
from joist_llm.domain.subbids import trade_priors
db = Path('training-data/_derived/construction.db')
print('dumpster:', query_catalog(db, 'Dumpster'))
print('framing bids:', len(trade_priors(db, 'framing')))
"
```
Expected: prints a canonical catalog row for dumpster (or `None` if absent) and a non-zero framing bid count.

- [ ] **Step 4: Run the whole domain test suite + lint**

Run: `pytest tests/domain/ -v`
Expected: PASS (all tasks' tests).

Run: `ruff check src/joist_llm/domain/ scripts/build_construction_db.py`
Expected: no errors.

- [ ] **Step 5: Commit**

```bash
git add scripts/build_construction_db.py
git commit -m "feat(domain): CLI to build local construction data layer (catalog+subbids)"
```

---

## Self-Review

**Spec coverage (Phase C foundation subset):**
- Canonical cost catalog (spec §C.1) → Task 3 ✓
- Sub-bid cost reference (spec §C.2) → Task 4 ✓
- Deterministic unit/dimension parser (spec §C.4) → Task 2 ✓
- Local storage: SQLite under gitignored dir (spec "Data layer") → Tasks 3–5 ✓ (`training-data/_derived/`, already gitignored via `training-data/`)
- RAG index (spec §C.3) and the arithmetic route → **deliberately out of this plan** (RAG has open embedder/vector-store decisions; arithmetic route lives in the think-ON guard). Tracked for follow-up plans.
- Eval-set builder (spec Phase A step 1, built during C) → **follow-up plan**, depends on the unit parser delivered here.

**Placeholder scan:** No TBD/TODO; every code step shows complete code; every command has an expected result. ✓

**Type consistency:** `Dimension(inches, raw)` + `.feet` used consistently (Tasks 2, 5). `query_catalog`/`trade_priors` return `dict | None` / `list[dict]` consistently (Tasks 3–5). `parse_subbid_filename -> SubBid | None`, `SubBid` fields match builder usage (Task 4). `normalize_item` used in both `dedupe_catalog` and `query_catalog`. ✓

**Note on `~` filenames:** Task 4's fixtures use plain names; the `~`-superseded path is covered by `test_parse_superseded_and_revision` and `resolve_current`. Real folders contain `~`-prefixed files — handled.
