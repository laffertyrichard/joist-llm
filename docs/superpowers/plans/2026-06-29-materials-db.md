# Finish-Materials DB Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Mine pure finish-material line items from `sub-bids.db` into a separate occurrence-level `materials.db` via a deterministic heuristic + local-LLM adjudication of the ambiguous remainder.

**Architecture:** A pure, unit-testable domain module (`materials_db.py`) holds the schema, the heuristic classifier (the money/correctness path), and the build orchestration. The LLM call is dependency-injected (a `llm(row) -> 'keep'|'drop'` callable) so the orchestration is hermetically testable with a stub. A thin CLI script wires the live MLX adjudicator in. `materials` is rebuilt each run; `llm_cache` persists for resumability.

**Tech Stack:** Python 3, sqlite3 (stdlib), httpx (already used by `benchmarks/bid_extract_backends.py`), pytest.

**Spec:** `docs/superpowers/specs/2026-06-29-materials-db-design.md`

---

### Task 1: Schema + init

**Files:**
- Create: `src/joist_llm/domain/materials_db.py`
- Test: `tests/domain/test_materials_db.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/domain/test_materials_db.py
import sqlite3
from pathlib import Path

from joist_llm.domain.materials_db import init_materials_db


def test_init_creates_tables_and_rebuilds_materials(tmp_path: Path):
    db = tmp_path / "materials.db"
    init_materials_db(db)
    con = sqlite3.connect(db)
    # seed a materials row and an llm_cache row
    con.execute("INSERT INTO materials(description) VALUES ('x')")
    con.execute("INSERT INTO llm_cache(src_line_item_id, verdict) VALUES (1, 'keep')")
    con.commit()
    con.close()

    init_materials_db(db)  # re-init: materials dropped, llm_cache kept
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM materials").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0] == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/domain/test_materials_db.py::test_init_creates_tables_and_rebuilds_materials -v`
Expected: FAIL with `ImportError` / `cannot import name 'init_materials_db'`.

- [ ] **Step 3: Write minimal implementation**

```python
# src/joist_llm/domain/materials_db.py
"""Mine pure finish-material line items from sub-bids.db into materials.db.

The heuristic classifier (classify) is the money/correctness path — pure and
unit-tested. The LLM call is injected so build_materials_db is hermetic in tests.
materials is rebuilt each run; llm_cache persists for resumability.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

MATERIALS_SCHEMA = """
CREATE TABLE materials(
  id INTEGER PRIMARY KEY,
  src_line_item_id INTEGER, doc_id TEXT, project_code TEXT,
  vendor TEXT, bid_date TEXT, trade TEXT,
  description TEXT, quantity REAL, unit TEXT, unit_price REAL, total REAL,
  has_price INTEGER, classified_by TEXT
);
"""
CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_cache(
  src_line_item_id INTEGER PRIMARY KEY, verdict TEXT
);
"""


def init_materials_db(db: Path) -> None:
    """Drop+recreate materials (cheap, deterministic rebuild); keep llm_cache."""
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as con:
        con.executescript("DROP TABLE IF EXISTS materials;" + MATERIALS_SCHEMA + CACHE_SCHEMA)
        con.commit()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/domain/test_materials_db.py::test_init_creates_tables_and_rebuilds_materials -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/joist_llm/domain/materials_db.py tests/domain/test_materials_db.py
git commit -m "feat(materials-db): schema + init (rebuild materials, persist llm_cache)"
```

---

### Task 2: Heuristic classifier (the money path)

**Files:**
- Modify: `src/joist_llm/domain/materials_db.py`
- Test: `tests/domain/test_materials_db.py`

- [ ] **Step 1: Write the failing test**

```python
# add to tests/domain/test_materials_db.py
import pytest

from joist_llm.domain.materials_db import classify


@pytest.mark.parametrize("description,unit,expected", [
    ("Material - Tile", "SF", "keep"),                       # material prefix
    ("Materials - Bravada engineered flooring", "SF", "keep"),
    ("Material & Labor to Paint walls", "LS", "drop"),       # labor token
    ("Materials delivery flat fee", "EA", "drop"),           # delivery + flat fee
    ("Install tile backsplash", "SF", "drop"),               # install token
    ("Calacatta quartz slab", "SLAB", "keep"),               # material unit
    ("White oak flooring", "SF", "keep"),                    # material unit
    ("Kohler undermount sink", "EA", "keep"),                # count unit + product noun
    ("Misc allowance", "LS", "ambiguous"),                   # lump sum, no signal
    ("Touchscreen Summit interior", "EA", "ambiguous"),      # count unit, noun not listed
    ("Once Per Week Service", "EA", "drop"),                 # service token
])
def test_classify(description, unit, expected):
    assert classify(description, unit) == expected
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/domain/test_materials_db.py::test_classify -v`
Expected: FAIL with `cannot import name 'classify'`.

- [ ] **Step 3: Write minimal implementation**

```python
# add to src/joist_llm/domain/materials_db.py (module level, near top)

# A line item is NOT pure material if it names labor/service/fee work.
LABOR_TOKENS = (
    "install", "labor", "demo", "prep", "freight", "remove", "haul",
    "service", "rental", "trip charge", "delivery", "flat fee",
)
# Units that are material-specific by themselves.
MATERIAL_UNITS = {"SF", "LF", "SLAB", "ROLL", "SY", "SQF"}
# Count units: material only when paired with a product noun.
COUNT_UNITS = {"EA", "EACH", "PC", "PCS", "PIECE", "SET"}
PRODUCT_NOUNS = (
    "tile", "stone", "quartz", "granite", "marble", "porcelain", "lvp",
    "vinyl", "plank", "faucet", "sink", "toilet", "tub", "shower", "fixture",
    "sconce", "pendant", "chandelier", "light", "fan", "cabinet", "vanity",
    "countertop", "appliance", "oven", "range", "refrigerator", "fridge",
    "dishwasher", "hood", "mirror", "glass", "window", "door", "hardware",
    "pull", "knob", "hinge", "handle",
)


def classify(description: str | None, unit: str | None) -> str:
    """Return 'keep' | 'drop' | 'ambiguous' for one line item. Deterministic.
    Order matters: labor check first so 'Material & Labor ...' drops."""
    d = (description or "").lower().strip()
    u = (unit or "").upper().strip()
    if any(tok in d for tok in LABOR_TOKENS):
        return "drop"
    if d.startswith("material"):
        return "keep"
    if u in MATERIAL_UNITS:
        return "keep"
    if u in COUNT_UNITS and any(n in d for n in PRODUCT_NOUNS):
        return "keep"
    return "ambiguous"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/domain/test_materials_db.py::test_classify -v`
Expected: PASS (all 11 cases).

- [ ] **Step 5: Commit**

```bash
git add src/joist_llm/domain/materials_db.py tests/domain/test_materials_db.py
git commit -m "feat(materials-db): deterministic heuristic classifier"
```

---

### Task 3: Build orchestration (select → classify → adjudicate → write)

**Files:**
- Modify: `src/joist_llm/domain/materials_db.py`
- Test: `tests/domain/test_materials_db.py`

**IN_TRADES** is the locked target set from the spec.

- [ ] **Step 1: Write the failing test**

Builds a temp `sub-bids.db` with the existing helpers, then mines it. The stub
`llm` keeps anything containing "keepme", drops otherwise — and counts calls so
the next task can assert cache behavior.

```python
# add to tests/domain/test_materials_db.py
from joist_llm.domain.subbids_db import build_spine, init_db, ingest_extraction
from joist_llm.domain.materials_db import build_materials_db


def _src_db_with_items(tmp_path: Path) -> Path:
    proj = tmp_path / "2566R_muglia_6633_n_palm_canyon_dr" / "sub_bids"
    proj.mkdir(parents=True)
    (proj / "tile_acme_1,000.00_01.22.26.pdf").write_bytes(b"%PDF")
    src = tmp_path / "sub-bids.db"
    init_db(src)
    build_spine(tmp_path, src)
    doc_id = "2566R_muglia_6633_n_palm_canyon_dr__tile_acme_1,000.00_01.22.26"
    ingest_extraction(src, doc_id, {"total_amount": 1000.0, "line_items": [
        {"description": "Material - Tile", "quantity": 50, "unit": "SF",
         "unit_price": 5.0, "total": 250.0, "trade": "tile"},        # heuristic keep
        {"description": "Install tile", "quantity": 50, "unit": "SF",
         "unit_price": 4.0, "total": 200.0, "trade": "tile"},        # heuristic drop
        {"description": "Material: laminate sample", "quantity": 1, "unit": "LS",
         "unit_price": 0.0, "total": 0.0, "trade": "cabinets"},      # keep, has_price=0
        {"description": "Misc keepme allowance", "quantity": 1, "unit": "LS",
         "unit_price": 99.0, "total": 99.0, "trade": "tile"},        # ambiguous -> llm keep
        {"description": "Misc dropme allowance", "quantity": 1, "unit": "LS",
         "unit_price": 12.0, "total": 12.0, "trade": "tile"},        # ambiguous -> llm drop
        {"description": "Rough framing", "quantity": 1, "unit": "LS",
         "unit_price": 500.0, "total": 500.0, "trade": "framing"},   # OUT trade, excluded
    ]})
    return src


def test_build_mines_keepers_with_provenance(tmp_path: Path):
    src = _src_db_with_items(tmp_path)
    dst = tmp_path / "materials.db"
    llm = lambda row: "keep" if "keepme" in row["description"].lower() else "drop"
    build_materials_db(src, dst, llm=llm)

    con = sqlite3.connect(dst)
    con.row_factory = sqlite3.Row
    rows = con.execute("SELECT * FROM materials ORDER BY src_line_item_id").fetchall()
    descs = [r["description"] for r in rows]
    assert "Material - Tile" in descs
    assert "Material: laminate sample" in descs
    assert "Misc keepme allowance" in descs
    assert "Install tile" not in descs           # heuristic drop
    assert "Misc dropme allowance" not in descs  # llm drop
    assert "Rough framing" not in descs          # OUT trade

    tile = next(r for r in rows if r["description"] == "Material - Tile")
    assert tile["vendor"] == "acme"
    assert tile["project_code"] == "2566R"
    assert tile["trade"] == "tile"
    assert tile["has_price"] == 1
    assert tile["classified_by"] == "heuristic"

    sample = next(r for r in rows if r["description"].startswith("Material: laminate"))
    assert sample["has_price"] == 0              # zero price kept, flagged

    keepme = next(r for r in rows if "keepme" in r["description"])
    assert keepme["classified_by"] == "llm"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/domain/test_materials_db.py::test_build_mines_keepers_with_provenance -v`
Expected: FAIL with `cannot import name 'build_materials_db'`.

- [ ] **Step 3: Write minimal implementation**

```python
# add to src/joist_llm/domain/materials_db.py
from typing import Callable

IN_TRADES = (
    "tile", "flooring", "countertops", "appliances", "cabinets", "glass",
    "plumbing", "electrical", "windows_doors", "specialty",
)

_SELECT = f"""
SELECT li.id AS src_line_item_id, b.doc_id, b.project_code, b.vendor, b.bid_date,
       li.trade, li.description, li.quantity, li.unit, li.unit_price, li.total
FROM line_items li JOIN bids b ON li.bid_id = b.id
WHERE li.trade IN ({",".join("?" * len(IN_TRADES))})
ORDER BY li.id
"""


def _has_price(unit_price, total) -> int:
    return int((unit_price or 0) > 0 or (total or 0) > 0)


def build_materials_db(
    src_db: Path, dst_db: Path, llm: Callable[[dict], str]
) -> int:
    """Mine IN-trade line items from src_db into dst_db. Returns rows written.
    llm(row) -> 'keep'|'drop' is called only on ambiguous, cache-miss rows."""
    init_materials_db(dst_db)
    with closing(sqlite3.connect(src_db)) as scon:
        scon.row_factory = sqlite3.Row
        rows = [dict(r) for r in scon.execute(_SELECT, IN_TRADES).fetchall()]

    with closing(sqlite3.connect(dst_db)) as dcon:
        cache = dict(dcon.execute("SELECT src_line_item_id, verdict FROM llm_cache"))
        written = 0
        for r in rows:
            verdict = classify(r["description"], r["unit"])
            classified_by = "heuristic"
            if verdict == "ambiguous":
                classified_by = "llm"
                sid = r["src_line_item_id"]
                if sid in cache:
                    verdict = cache[sid]
                else:
                    verdict = llm(r)
                    dcon.execute(
                        "INSERT OR REPLACE INTO llm_cache(src_line_item_id, verdict) "
                        "VALUES (?,?)", (sid, verdict))
                    cache[sid] = verdict
            if verdict != "keep":
                continue
            dcon.execute(
                "INSERT INTO materials(src_line_item_id, doc_id, project_code, vendor, "
                "bid_date, trade, description, quantity, unit, unit_price, total, "
                "has_price, classified_by) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (r["src_line_item_id"], r["doc_id"], r["project_code"], r["vendor"],
                 r["bid_date"], r["trade"], r["description"], r["quantity"], r["unit"],
                 r["unit_price"], r["total"], _has_price(r["unit_price"], r["total"]),
                 classified_by),
            )
            written += 1
        dcon.commit()
    return written
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/domain/test_materials_db.py::test_build_mines_keepers_with_provenance -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/joist_llm/domain/materials_db.py tests/domain/test_materials_db.py
git commit -m "feat(materials-db): build orchestration with provenance + has_price"
```

---

### Task 4: LLM cache resumability

**Files:**
- Test: `tests/domain/test_materials_db.py`

- [ ] **Step 1: Write the failing test**

A call-counting stub proves the second run does not re-call the LLM for rows
already in `llm_cache`.

```python
# add to tests/domain/test_materials_db.py
def test_llm_cache_skips_judged_rows_on_rerun(tmp_path: Path):
    src = _src_db_with_items(tmp_path)
    dst = tmp_path / "materials.db"
    calls = {"n": 0}

    def llm(row):
        calls["n"] += 1
        return "keep" if "keepme" in row["description"].lower() else "drop"

    build_materials_db(src, dst, llm=llm)
    first = calls["n"]
    assert first == 2  # two ambiguous rows (keepme + dropme)

    build_materials_db(src, dst, llm=llm)  # rebuild: cache hits, no new calls
    assert calls["n"] == first
```

- [ ] **Step 2: Run test to verify it fails (or passes if Task 3 is correct)**

Run: `pytest tests/domain/test_materials_db.py::test_llm_cache_skips_judged_rows_on_rerun -v`
Expected: PASS — the cache logic was implemented in Task 3; this test locks the behavior. If it FAILS, fix the cache lookup in `build_materials_db`.

- [ ] **Step 3: (only if failing) fix cache lookup** — ensure `cache` is loaded from `llm_cache` before the loop and `INSERT OR REPLACE` writes each verdict. No new code if Step 2 passed.

- [ ] **Step 4: Run full domain test file**

Run: `pytest tests/domain/test_materials_db.py -v`
Expected: PASS (all tests).

- [ ] **Step 5: Commit**

```bash
git add tests/domain/test_materials_db.py
git commit -m "test(materials-db): lock llm_cache resumability across reruns"
```

---

### Task 5: Live MLX adjudicator

**Files:**
- Modify: `src/joist_llm/domain/materials_db.py`
- Test: `tests/domain/test_materials_db.py`

The live call is I/O; the testable part is the verdict parse. Default to `drop`
on any uncertainty — only unambiguously material rows qualify.

- [ ] **Step 1: Write the failing test**

```python
# add to tests/domain/test_materials_db.py
from joist_llm.domain.materials_db import _verdict_from_text


@pytest.mark.parametrize("text,expected", [
    ("KEEP", "keep"),
    ("keep — pure material", "keep"),
    ("DROP", "drop"),
    ("this is bundled labor, DROP", "drop"),
    ("unsure", "drop"),     # default conservative
    ("", "drop"),
])
def test_verdict_from_text(text, expected):
    assert _verdict_from_text(text) == expected
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/domain/test_materials_db.py::test_verdict_from_text -v`
Expected: FAIL with `cannot import name '_verdict_from_text'`.

- [ ] **Step 3: Write minimal implementation**

```python
# add to src/joist_llm/domain/materials_db.py
import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:7003/v1"
DEFAULT_MODEL = "mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit"

_ADJUDICATE_SYSTEM = (
    "You classify one construction bid line item. Answer with exactly one word: "
    "KEEP if it is a pure finish-MATERIAL cost (the product/material only). "
    "DROP if it is labor, installation, a service/fee, or a bundled material+labor "
    "line where material is not separated. When unsure, answer DROP."
)


def _verdict_from_text(text: str) -> str:
    """Parse the model's reply. KEEP only on an explicit keep with no drop signal;
    everything else (including ambiguity) -> drop."""
    t = (text or "").lower()
    if "keep" in t and "drop" not in t:
        return "keep"
    return "drop"


def llm_adjudicate(
    row: dict, *, base_url: str = DEFAULT_BASE_URL, model: str = DEFAULT_MODEL,
    timeout_s: float = 60.0,
) -> str:
    """Live MLX adjudication for one ambiguous row -> 'keep'|'drop'.
    Network failure -> 'drop' (conservative; never invents a material)."""
    user = f"trade={row.get('trade')} unit={row.get('unit')} desc={row.get('description')}"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": _ADJUDICATE_SYSTEM},
            {"role": "user", "content": user},
        ],
        "max_tokens": 4,
        "temperature": 0.0,
    }
    try:
        r = httpx.post(f"{base_url}/chat/completions", json=payload, timeout=timeout_s)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
    except (httpx.HTTPError, KeyError, IndexError):
        return "drop"
    return _verdict_from_text(text)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/domain/test_materials_db.py::test_verdict_from_text -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/joist_llm/domain/materials_db.py tests/domain/test_materials_db.py
git commit -m "feat(materials-db): live MLX adjudicator with conservative parse"
```

---

### Task 6: CLI build script

**Files:**
- Create: `scripts/build_materials_db.py`

Thin CLI mirroring `scripts/build_subbids_db.py`. No test — it only wires the
domain build to the live adjudicator and prints a summary (smoke-run instead).

- [ ] **Step 1: Write the script**

```python
# scripts/build_materials_db.py
"""Build training-data/_derived/materials.db from sub-bids.db.

  python scripts/build_materials_db.py \
    --src training-data/_derived/sub-bids.db \
    --dst training-data/_derived/materials.db \
    --base-url http://127.0.0.1:7003/v1 \
    --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit

materials is rebuilt each run; llm_cache persists so re-runs skip judged rows.
"""
from __future__ import annotations

import argparse
import sqlite3
from functools import partial
from pathlib import Path

from joist_llm.domain.materials_db import (
    DEFAULT_BASE_URL, DEFAULT_MODEL, build_materials_db, llm_adjudicate,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("training-data/_derived/sub-bids.db"))
    ap.add_argument("--dst", type=Path, default=Path("training-data/_derived/materials.db"))
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    llm = partial(llm_adjudicate, base_url=args.base_url, model=args.model)
    n = build_materials_db(args.src, args.dst, llm=llm)

    con = sqlite3.connect(args.dst)
    by = dict(con.execute(
        "SELECT classified_by, COUNT(*) FROM materials GROUP BY classified_by"))
    priced = con.execute("SELECT COUNT(*) FROM materials WHERE has_price=1").fetchone()[0]
    print(f"materials.db: {n} rows  (heuristic={by.get('heuristic', 0)} "
          f"llm={by.get('llm', 0)}  priced={priced})")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke-run against the real DB**

Confirm the MLX server is up first:

Run: `curl -s http://127.0.0.1:7003/v1/models | head -c 200`
Expected: JSON listing the model (if down, restart with `scripts/mlx_servers.sh`).

Run: `python scripts/build_materials_db.py`
Expected: prints e.g. `materials.db: <N> rows (heuristic=<H> llm=<L> priced=<P>)`.
This run populates `llm_cache`; a second run should print the same counts much faster.

- [ ] **Step 3: Spot-check the output**

Run:
```bash
sqlite3 training-data/_derived/materials.db \
  "SELECT trade, COUNT(*) FROM materials GROUP BY trade ORDER BY 2 DESC;"
sqlite3 training-data/_derived/materials.db \
  "SELECT description, vendor, unit, total, has_price FROM materials WHERE has_price=1 LIMIT 15;"
```
Expected: only IN trades present; descriptions are recognizable finish materials;
no `install`/`labor`/`service` rows.

- [ ] **Step 4: Commit**

```bash
git add scripts/build_materials_db.py
git commit -m "feat(materials-db): CLI build script wiring live MLX adjudicator"
```

---

## Notes for the implementer

- `materials.db` lives under `training-data/_derived/` which is gitignored — do NOT
  commit the DB file, only code.
- The heuristic (`classify`) is the correctness path: if a spot-check shows labor rows
  leaking in or obvious materials dropped, adjust `LABOR_TOKENS` / `PRODUCT_NOUNS` and
  add a parametrized case to `test_classify` — don't loosen it silently.
- Plumbing/electrical rough-vs-fixture precision is intentionally deferred to the
  separate fixture re-extraction pass; partial coverage is accepted for v1.
