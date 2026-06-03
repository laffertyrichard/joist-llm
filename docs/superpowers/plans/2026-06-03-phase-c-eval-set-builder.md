# Phase C Follow-Up — Held-Out Eval-Set Builder — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the ~690 structured scope→output spreadsheet rows into a frozen, unit-validated, deduped held-out `eval.jsonl`, plus a pure deterministic scorer — the only way to measure domain accuracy (including Phase C's impact).

**Architecture:** A new `joist_llm.eval` subpackage that mirrors `joist_llm.domain`'s logic/I-O split. Pure logic (sheet classification, row extraction, scoring) is separated from I/O (openpyxl read, jsonl write) so it is unit-tested with in-memory workbooks and `tmp_path`. Gold labels are validated with the existing `joist_llm.domain.parse_dimension` (the 6"-bug oracle). Output lands in the gitignored `training-data/_derived/eval/`. No model, no network.

**Tech Stack:** Python 3.11, Pydantic v2, stdlib (`json`, `hashlib`, `collections`), `openpyxl` (already in the `domain` extra), pytest, ruff (line-length 99). Reuses `joist_llm.domain.parse_dimension`. **No new dependencies.**

**Spec:** `docs/superpowers/specs/2026-06-03-phase-c-rag-eval-followups-design.md` (Plan 1).

---

## File Structure

- `src/joist_llm/eval/__init__.py` — subpackage marker, re-exports public API.
- `src/joist_llm/eval/schema.py` — `EvalItem`, `EvalPrediction`, `Scorecard` (Pydantic v2).
- `src/joist_llm/eval/sheets.py` — `classify_sheet`, `iter_eval_rows` (detect the 3 trainable sheet types, extract scope→output rows). Lifts the proven `SHEET_SIGNATURES` logic from `scripts/inventory_training_data.py` into the package.
- `src/joist_llm/eval/scorer.py` — pure `score(prediction, expected) -> Scorecard`.
- `src/joist_llm/eval/dataset.py` — `build_eval_set(root, out)` (validate, dedup, write jsonl + manifest).
- `scripts/build_eval_set.py` — CLI over `training-data/` → eval set.
- `tests/eval/__init__.py`, `tests/eval/test_schema.py`, `tests/eval/test_sheets.py`, `tests/eval/test_scorer.py`, `tests/eval/test_dataset.py`.

No `pyproject.toml` change: the eval builder reuses the `domain` extra (`openpyxl`) and stdlib only. Install with `pip install -e ".[dev,domain]"`.

---

### Task 1: Subpackage scaffold + schema

**Files:**
- Create: `src/joist_llm/eval/__init__.py`
- Create: `tests/eval/__init__.py`
- Create: `src/joist_llm/eval/schema.py`
- Test: `tests/eval/test_schema.py`

- [ ] **Step 1: Create the test package marker**

Create `tests/eval/__init__.py` (empty file):

```python
```

- [ ] **Step 2: Write the failing schema test**

Create `tests/eval/test_schema.py`:

```python
from joist_llm.eval.schema import EvalItem, EvalPrediction, Scorecard


def test_eval_item_roundtrips_json():
    item = EvalItem(
        id="abc123",
        source_project="2515R_demo",
        sheet_type="takeoff",
        scope="Demo existing tile",
        quantity=120.0,
        unit="SF",
        unit_inches=None,
        price=3.5,
        raw={"sheet": "Takeoff"},
    )
    again = EvalItem.model_validate_json(item.model_dump_json())
    assert again == item


def test_scorecard_passed_ignores_not_applicable():
    # None means "not applicable" (no expected value); only real checks count.
    assert Scorecard(unit_ok=True, qty_ok=True, price_ok=None).passed is True
    assert Scorecard(unit_ok=True, qty_ok=False, price_ok=None).passed is False
    assert Scorecard(unit_ok=None, qty_ok=None, price_ok=None).passed is True


def test_eval_prediction_defaults_none():
    p = EvalPrediction()
    assert (p.quantity, p.unit, p.price) == (None, None, None)
```

- [ ] **Step 3: Run the test to verify it fails**

Run: `python -m pytest tests/eval/test_schema.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'joist_llm.eval'`.

- [ ] **Step 4: Create the subpackage marker**

Create `src/joist_llm/eval/__init__.py`:

```python
"""Phase C follow-up: held-out construction eval set (dataset + deterministic scorer)."""
from __future__ import annotations

from joist_llm.eval.schema import EvalItem, EvalPrediction, Scorecard

__all__ = [
    "EvalItem",
    "EvalPrediction",
    "Scorecard",
    "build_eval_set",
    "score",
]
```

`__all__` is the forward-declared public contract; the `scorer`/`dataset` re-exports are appended in Tasks 3 and 4 as those modules are created (so importing the package never references a not-yet-existing module). This task only imports `schema`, which it creates below.

- [ ] **Step 5: Write the schema module**

Create `src/joist_llm/eval/schema.py`:

```python
"""Pydantic models for the construction eval set and its scorecards."""
from __future__ import annotations

from pydantic import BaseModel


class EvalItem(BaseModel):
    """One held-out scope->output case extracted from a trainable spreadsheet row."""

    id: str
    source_project: str
    sheet_type: str  # takeoff | scope_price | materials
    scope: str
    quantity: float | None = None
    unit: str | None = None  # UOM (SF/LF/EA) or a dimension string (6")
    unit_inches: float | None = None  # parse_dimension(unit) if dimensional, else None
    price: float | None = None
    raw: dict


class EvalPrediction(BaseModel):
    """What a model-under-test emits for one EvalItem."""

    quantity: float | None = None
    unit: str | None = None
    price: float | None = None


class Scorecard(BaseModel):
    """Per-item result. None on a field = not applicable (no expected value)."""

    unit_ok: bool | None
    qty_ok: bool | None
    price_ok: bool | None

    @property
    def passed(self) -> bool:
        return all(v for v in (self.unit_ok, self.qty_ok, self.price_ok) if v is not None)
```

- [ ] **Step 6: Run the schema test to verify it passes**

Run: `python -m pytest tests/eval/test_schema.py -v`
Expected: PASS (3 tests). (Importing `joist_llm.eval.schema` runs `__init__.py`, which at this point re-exports only `schema` — so the not-yet-existing `dataset`/`scorer` modules don't break the import.)

- [ ] **Step 7: Lint and commit**

Run: `ruff check src/joist_llm/eval/__init__.py src/joist_llm/eval/schema.py tests/eval/test_schema.py`
Expected: no errors.

```bash
git add src/joist_llm/eval/__init__.py src/joist_llm/eval/schema.py tests/eval/__init__.py tests/eval/test_schema.py
git commit -m "feat(eval): scaffold eval subpackage + EvalItem/Prediction/Scorecard schema"
```

---

### Task 2: Trainable-sheet detection + row extraction

**Files:**
- Create: `src/joist_llm/eval/sheets.py`
- Test: `tests/eval/test_sheets.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/eval/test_sheets.py`:

```python
import openpyxl

from joist_llm.eval.sheets import classify_sheet, iter_eval_rows


def test_classify_sheet():
    assert classify_sheet(["classification", "quantity", "uom"]) == "takeoff"
    assert classify_sheet(["area", "scope", "price"]) == "scope_price"
    assert classify_sheet(["material", "qty", "price"]) == "materials"
    assert classify_sheet(["item", "cost", "markup"]) == "cost_catalog"  # not trainable
    assert classify_sheet(["foo", "bar"]) is None


def test_iter_eval_rows_takeoff(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Takeoff"
    ws.append(["Classification", "Quantity", "UOM", "Unit Price"])
    ws.append(["Demo existing tile", 120, "SF", 3.5])
    ws.append([None, None, None, None])  # blank -> skipped
    ws.append(["", 5, "EA", 10])  # empty scope -> skipped
    f = tmp_path / "takeoff.xlsx"
    wb.save(f)

    rows = iter_eval_rows(f)
    assert len(rows) == 1
    r = rows[0]
    assert r["sheet_type"] == "takeoff"
    assert r["scope"] == "Demo existing tile"
    assert r["quantity"] == 120.0
    assert r["unit"] == "SF"
    assert r["price"] == 3.5


def test_iter_eval_rows_skips_cost_catalog(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Item", "Cost (Low)", "Markup"])
    ws.append(["Dumpster", 610, 70])
    f = tmp_path / "cat.xlsx"
    wb.save(f)
    assert iter_eval_rows(f) == []


def test_iter_eval_rows_requires_an_output_value(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Classification", "Quantity", "UOM", "Unit Price"])
    ws.append(["Scope with no numbers", None, "SF", None])  # no qty AND no price -> skip
    f = tmp_path / "t.xlsx"
    wb.save(f)
    assert iter_eval_rows(f) == []
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/eval/test_sheets.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'joist_llm.eval.sheets'`.

- [ ] **Step 3: Write the implementation**

Create `src/joist_llm/eval/sheets.py`:

```python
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
            if h and any(k in h for k in keys):
                out[field] = i
                break
    return out


def _cell(row: tuple, idx: int | None) -> object:
    if idx is None or idx >= len(row):
        return None
    return row[idx]


def iter_eval_rows(path: Path) -> list[dict]:
    """Yield {sheet_type, scope, quantity, unit, price, raw} for each trainable row."""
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
                unit = str(unit_cell).strip() if unit_cell is not None and str(unit_cell).strip() else None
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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/eval/test_sheets.py -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Lint and commit**

Run: `ruff check src/joist_llm/eval/sheets.py tests/eval/test_sheets.py`
Expected: no errors.

```bash
git add src/joist_llm/eval/sheets.py tests/eval/test_sheets.py
git commit -m "feat(eval): trainable-sheet detection + scope->output row extraction"
```

---

### Task 3: Deterministic scorer

**Files:**
- Create: `src/joist_llm/eval/scorer.py`
- Test: `tests/eval/test_scorer.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/eval/test_scorer.py`:

```python
from joist_llm.eval.schema import EvalItem, EvalPrediction
from joist_llm.eval.scorer import score


def _item(**kw):
    base = dict(id="x", source_project="p", sheet_type="takeoff", scope="s", raw={})
    base.update(kw)
    return EvalItem(**base)


def test_dimensional_unit_compared_in_inches():
    # expected 6 inches; a prediction of 0.5' is the SAME dimension -> unit_ok.
    exp = _item(unit='6"', unit_inches=6.0, quantity=10.0)
    assert score(EvalPrediction(unit="0.5'", quantity=10.0), exp).unit_ok is True
    assert score(EvalPrediction(unit='5"', quantity=10.0), exp).unit_ok is False


def test_uom_unit_exact_match_normalized():
    exp = _item(unit="SF", quantity=100.0)
    assert score(EvalPrediction(unit="sf", quantity=100.0), exp).unit_ok is True
    assert score(EvalPrediction(unit="EA", quantity=100.0), exp).unit_ok is False
    assert score(EvalPrediction(unit=None, quantity=100.0), exp).unit_ok is False


def test_quantity_relative_tolerance():
    exp = _item(quantity=100.0)
    assert score(EvalPrediction(quantity=100.5), exp).qty_ok is True   # 0.5% <= 1%
    assert score(EvalPrediction(quantity=110.0), exp).qty_ok is False  # 10% > 1%


def test_price_relative_tolerance():
    exp = _item(quantity=1.0, price=1000.0)
    assert score(EvalPrediction(quantity=1.0, price=1040.0), exp).price_ok is True   # 4% <= 5%
    assert score(EvalPrediction(quantity=1.0, price=1100.0), exp).price_ok is False  # 10% > 5%


def test_not_applicable_when_expected_is_none():
    exp = _item(quantity=5.0, unit=None, price=None)
    card = score(EvalPrediction(quantity=5.0), exp)
    assert card.unit_ok is None and card.price_ok is None
    assert card.qty_ok is True
    assert card.passed is True
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/eval/test_scorer.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'joist_llm.eval.scorer'`.

- [ ] **Step 3: Write the implementation**

Create `src/joist_llm/eval/scorer.py`:

```python
"""Pure scoring of a model prediction against an EvalItem. Unit correctness is
checked via joist_llm.domain.parse_dimension for dimensional cells (the 6"-bug
oracle) and normalized exact-match for UOM (SF/LF/EA). Quantities and prices use a
relative tolerance. A None expected field scores as None (not applicable), never as
a failure.
"""
from __future__ import annotations

from joist_llm.domain import parse_dimension
from joist_llm.eval.schema import EvalItem, EvalPrediction, Scorecard

_QTY_TOL = 0.01
_PRICE_TOL = 0.05


def _norm_uom(text: str) -> str:
    return text.strip().lower().replace(".", "").replace(" ", "")


def _unit_ok(pred_unit: str | None, expected: EvalItem) -> bool | None:
    if expected.unit is None:
        return None
    if expected.unit_inches is not None:
        parsed = parse_dimension(pred_unit)
        return parsed is not None and abs(parsed.inches - expected.unit_inches) < 1e-6
    if pred_unit is None:
        return False
    return _norm_uom(pred_unit) == _norm_uom(expected.unit)


def _rel_ok(pred: float | None, expected: float | None, tol: float) -> bool | None:
    if expected is None:
        return None
    if pred is None:
        return False
    if expected == 0:
        return pred == 0
    return abs(pred - expected) / abs(expected) <= tol


def score(
    prediction: EvalPrediction,
    expected: EvalItem,
    qty_tol: float = _QTY_TOL,
    price_tol: float = _PRICE_TOL,
) -> Scorecard:
    return Scorecard(
        unit_ok=_unit_ok(prediction.unit, expected),
        qty_ok=_rel_ok(prediction.quantity, expected.quantity, qty_tol),
        price_ok=_rel_ok(prediction.price, expected.price, price_tol),
    )
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/eval/test_scorer.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Wire `score` into the package API**

Edit `src/joist_llm/eval/__init__.py` — add below the schema import line:

```python
from joist_llm.eval.scorer import score
```

- [ ] **Step 6: Lint and commit**

Run: `ruff check src/joist_llm/eval/scorer.py tests/eval/test_scorer.py src/joist_llm/eval/__init__.py`
Expected: no errors.

```bash
git add src/joist_llm/eval/scorer.py tests/eval/test_scorer.py src/joist_llm/eval/__init__.py
git commit -m "feat(eval): deterministic scorer (unit via parser, qty/price tolerance)"
```

---

### Task 4: Dataset builder (validate, dedup, jsonl + manifest)

**Files:**
- Create: `src/joist_llm/eval/dataset.py`
- Test: `tests/eval/test_dataset.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/eval/test_dataset.py`:

```python
import json

import openpyxl

from joist_llm.eval.dataset import build_eval_set


def _takeoff(path, rows):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Takeoff"
    ws.append(["Classification", "Quantity", "UOM", "Unit Price"])
    for r in rows:
        ws.append(r)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def test_build_validates_dedups_and_writes(tmp_path):
    # project A: one good dimensional row + one invalid-dimension row (dropped).
    _takeoff(
        tmp_path / "2513R_a" / "takeoff.xlsx",
        [
            ['Joist spacing', 14, '16"', 2.0],   # valid dimensional unit -> kept
            ['Garbage size', 3, 'x"', 9.0],      # contains " but unparseable -> dropped
        ],
    )
    # project B: a row whose scope duplicates A's first scope -> deduped away.
    _takeoff(
        tmp_path / "2599R_b" / "takeoff.xlsx",
        [['joist spacing', 99, '16"', 5.0]],
    )

    out = tmp_path / "_derived" / "eval"
    manifest = build_eval_set(tmp_path, out)

    assert manifest["n_items"] == 1
    assert manifest["n_dropped"] == 1
    assert manifest["by_type"] == {"takeoff": 1}
    assert len(manifest["checksum"]) == 64

    lines = (out / "eval.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1
    item = json.loads(lines[0])
    assert item["scope"] == "Joist spacing"          # first occurrence wins
    assert item["source_project"] == "2513R_a"
    assert item["unit_inches"] == 16.0               # parsed from '16"'

    saved = json.loads((out / "eval_manifest.json").read_text())
    assert saved == manifest


def test_build_is_deterministic(tmp_path):
    _takeoff(tmp_path / "2513R_a" / "t.xlsx", [['Frame wall', 10, 'LF', 4.0]])
    out = tmp_path / "_derived" / "eval"
    a = build_eval_set(tmp_path, out)
    b = build_eval_set(tmp_path, out)
    assert a["checksum"] == b["checksum"]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/eval/test_dataset.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'joist_llm.eval.dataset'`.

- [ ] **Step 3: Write the implementation**

Create `src/joist_llm/eval/dataset.py`:

```python
"""Build the held-out eval set: walk trainable spreadsheets, validate gold units with
the dimension parser, dedup by normalized scope, and freeze to eval.jsonl + a
manifest (counts + content checksum). Pure-ish: only filesystem I/O at the edges.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from joist_llm.domain import parse_dimension
from joist_llm.eval.schema import EvalItem
from joist_llm.eval.sheets import iter_eval_rows


def _norm_scope(scope: str) -> str:
    return " ".join(scope.lower().split())


def _is_invalid_dimension(unit: str | None) -> bool:
    """A unit that looks dimensional (has a ' or ") but won't parse is garbage gold."""
    if unit and ('"' in unit or "'" in unit):
        return parse_dimension(unit) is None
    return False


def _item_id(sheet_type: str, norm_scope: str) -> str:
    return hashlib.sha1(f"{sheet_type}|{norm_scope}".encode()).hexdigest()[:16]


def build_eval_set(root: Path, out: Path) -> dict:
    """Walk root for trainable sheets -> validated, deduped eval.jsonl + manifest."""
    seen: dict[str, EvalItem] = {}
    dropped = 0
    by_type: Counter = Counter()

    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".xlsx", ".xlsm"}:
            continue
        try:
            rows = iter_eval_rows(path)
        except Exception:  # corrupt / locked workbook
            continue
        project = path.relative_to(root).parts[0]
        for row in rows:
            unit = row["unit"]
            if _is_invalid_dimension(unit):
                dropped += 1
                continue
            norm = _norm_scope(row["scope"])
            item_id = _item_id(row["sheet_type"], norm)
            if item_id in seen:
                continue
            parsed = parse_dimension(unit) if unit else None
            seen[item_id] = EvalItem(
                id=item_id,
                source_project=project,
                sheet_type=row["sheet_type"],
                scope=row["scope"],
                quantity=row["quantity"],
                unit=unit,
                unit_inches=parsed.inches if parsed else None,
                price=row["price"],
                raw=row["raw"],
            )
            by_type[row["sheet_type"]] += 1

    items = list(seen.values())
    out.mkdir(parents=True, exist_ok=True)
    lines = [it.model_dump_json() for it in items]
    content = "\n".join(lines) + ("\n" if lines else "")
    (out / "eval.jsonl").write_text(content)
    checksum = hashlib.sha256(content.encode()).hexdigest()

    manifest = {
        "n_items": len(items),
        "by_type": dict(by_type),
        "n_dropped": dropped,
        "checksum": checksum,
    }
    (out / "eval_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/eval/test_dataset.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Wire `build_eval_set` into the package API**

Edit `src/joist_llm/eval/__init__.py` — add below the `scorer` import line:

```python
from joist_llm.eval.dataset import build_eval_set
```

- [ ] **Step 6: Verify the package-root API resolves**

Run: `python -c "import joist_llm.eval; print(joist_llm.eval.__all__)"`
Expected: prints `['EvalItem', 'EvalPrediction', 'Scorecard', 'build_eval_set', 'score']` (now that all modules exist and are re-exported).

- [ ] **Step 7: Lint and commit**

Run: `ruff check src/joist_llm/eval/dataset.py tests/eval/test_dataset.py src/joist_llm/eval/__init__.py`
Expected: no errors.

```bash
git add src/joist_llm/eval/dataset.py tests/eval/test_dataset.py src/joist_llm/eval/__init__.py
git commit -m "feat(eval): dataset builder (validate + dedup -> eval.jsonl + manifest)"
```

---

### Task 5: CLI + real-data integration run

**Files:**
- Create: `scripts/build_eval_set.py`

> **Worktree gotcha (same as the foundation plan):** `training-data/` is gitignored and does NOT exist inside a worktree. Run the real build with ABSOLUTE paths into the main checkout. Never `git add` anything under `training-data/`.

- [ ] **Step 1: Write the CLI**

Create `scripts/build_eval_set.py`:

```python
"""Build the held-out construction eval set from the trainable spreadsheets under
training-data/ into a gitignored eval.jsonl + manifest.

Usage:
    python scripts/build_eval_set.py
    python scripts/build_eval_set.py --root training-data --out training-data/_derived/eval
"""
from __future__ import annotations

import argparse
from pathlib import Path

from joist_llm.eval.dataset import build_eval_set


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="training-data")
    ap.add_argument("--out", default="training-data/_derived/eval")
    args = ap.parse_args()

    manifest = build_eval_set(Path(args.root), Path(args.out))
    print(f"eval items: {manifest['n_items']}  ·  dropped (invalid unit): {manifest['n_dropped']}")
    print(f"by type: {manifest['by_type']}")
    print(f"checksum: {manifest['checksum'][:12]}  ·  wrote {Path(args.out) / 'eval.jsonl'}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the CLI against the REAL folders (absolute paths)**

Run (substitute the absolute main-checkout path if executing in a worktree):
```bash
python scripts/build_eval_set.py \
  --root /Users/mccully/projects/joist-llm/training-data \
  --out  /Users/mccully/projects/joist-llm/training-data/_derived/eval
```
Expected: prints `eval items: <hundreds>` with a `by type` breakdown across `takeoff`/`scope_price`/`materials` and a non-zero `dropped` count. The inventory measured ~690 candidate rows pre-dedup; after cross-project dedup + invalid-unit drops the frozen count will be lower. If it prints `eval items: 0`, STOP — the path override didn't take; do not proceed.

- [ ] **Step 3: Spot-check the frozen set**

Run (absolute out path):
```bash
python -c "
import json
from pathlib import Path
p = Path('/Users/mccully/projects/joist-llm/training-data/_derived/eval/eval.jsonl')
items = [json.loads(l) for l in p.read_text().splitlines()]
print('total:', len(items))
dims = [i for i in items if i['unit_inches'] is not None]
print('dimensional items:', len(dims), '| sample:', dims[0] if dims else None)
from collections import Counter
print('by type:', Counter(i['sheet_type'] for i in items))
"
```
Expected: a total matching the manifest, a non-zero dimensional-item count, and a per-type breakdown. Confirms the parser-validated gold labels round-trip.

- [ ] **Step 4: Run the whole eval suite + lint**

Run: `python -m pytest tests/eval/ -v`
Expected: PASS (all tasks' tests).

Run: `ruff check src/joist_llm/eval/ scripts/build_eval_set.py`
Expected: no errors.

- [ ] **Step 5: Commit**

```bash
git add scripts/build_eval_set.py
git commit -m "feat(eval): CLI to build the held-out construction eval set"
```

Confirm `git status` shows nothing staged under `training-data/`.

---

## Self-Review

**Spec coverage (Plan 1):**
- Eval set from structured-sheet pairs (design Plan 1) → Tasks 2, 4 ✓
- Unit-tool validation of gold labels (`parse_dimension`) → Task 4 (`_is_invalid_dimension`) + Task 3 (scoring oracle) ✓
- Dedup + frozen jsonl + reproducible checksum manifest → Task 4 ✓
- Pure deterministic scorer (unit/qty/price, None = N/A) → Task 3 ✓
- Logic/I-O split, tmp_path tests, gitignored `_derived/` output → all tasks ✓
- Out of scope (scope-from-PDF, sub-bid pairs, live runner) → correctly absent ✓

**Placeholder scan:** No TBD/TODO; every code step shows complete code; every command has an expected result. ✓

**Type consistency:** `EvalItem`/`EvalPrediction`/`Scorecard` fields are used identically across schema (T1), scorer (T3), and dataset (T4). `iter_eval_rows` returns the row dict shape consumed by `build_eval_set`. `score(prediction, expected)` signature matches its test. `parse_dimension` is imported from `joist_llm.domain` (foundation public API) in both scorer and dataset. ✓

**No new dependencies:** reuses the `domain` extra (`openpyxl`) + stdlib. ✓
