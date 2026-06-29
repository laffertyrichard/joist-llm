# sub-bids.db Cost-Catalog Builder — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `training-data/_derived/sub-bids.db` from every sub-bid document across all project folders — a filename spine for all ~3,132 docs, enriched with OCR+LLM line items where available.

**Architecture:** Four resumable stages. Stage 1 (spine) parses filenames into `projects`/`bids` rows (free, 100%). Stages 2/3 reuse the proven olmOCR (`benchmarks.run_ocr_mlx.transcribe_doc`) and extractor (`benchmarks.bid_extract_backends.extract_bid_mlx`) to write per-doc markdown and JSON sidecars, skip-if-exists for resumability. Stage 4 ingests JSON sidecars into `line_items`/`trade_allocations` and enriches `bids`. A `--calibrate` mode runs all four on one project and reports before any full-corpus commitment.

**Tech Stack:** Python 3.13, stdlib `sqlite3`, Pydantic (existing), pytest. Reuses `domain/subbids.py`, `benchmarks/bid_extract_*`, `benchmarks/run_ocr_mlx.py`. No new dependencies.

---

## File Structure

- **Modify** `src/joist_llm/domain/subbids.py` — add `parse_project_folder()` and `iter_subbid_docs()` (corpus enumeration) beside the existing filename parser.
- **Create** `src/joist_llm/domain/subbids_db.py` — schema DDL, `init_db()`, `build_spine()`, `ingest_extraction()`. The unit-tested core (pure sqlite + dict-mapping, no model calls).
- **Create** `scripts/build_subbids_db.py` — CLI driver: `--stage spine|ocr|extract|ingest`, `--calibrate`, `--project <substr>`. Orchestrates stages, reuses proven OCR/extract code, writes sidecars.
- **Create** `tests/domain/test_subbids_corpus.py` — project-folder parser + enumeration.
- **Create** `tests/domain/test_subbids_db.py` — spine build, ingest mapping, validation flag (hermetic, inline fixtures).

Keying: each doc's `doc_id` = `<folder_name>__<file_stem>` (slashes→`__`, matching `run_ocr_mlx.gold_path_for`). Guarantees uniqueness across projects. Sidecars are named `<doc_id>.md` / `<doc_id>.json`.

Locations: DB `training-data/_derived/sub-bids.db`; markdown `training-data/_derived/subbid_md/`; JSON `training-data/_derived/subbid_json/`.

---

## Task 1: Project-folder parser

**Files:**
- Modify: `src/joist_llm/domain/subbids.py`
- Test: `tests/domain/test_subbids_corpus.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/domain/test_subbids_corpus.py
from joist_llm.domain.subbids import parse_project_folder


def test_parse_project_folder_with_date_prefix():
    p = parse_project_folder("(06.06.26) 2425C_summit_sales_center_5010_n_camelback_ridge_dr")
    assert p["code"] == "2425C"
    assert p["name"] == "summit sales center"
    assert p["address"] == "5010 n camelback ridge dr"


def test_parse_project_folder_no_date_prefix():
    p = parse_project_folder("2566R_muglia_6633_n_palm_canyon_dr")
    assert p["code"] == "2566R"
    assert p["name"] == "muglia"
    assert p["address"] == "6633 n palm canyon dr"


def test_parse_project_folder_no_code():
    p = parse_project_folder("_inventory")
    assert p["code"] is None
    assert p["name"] == "inventory"
    assert p["address"] is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/domain/test_subbids_corpus.py -v`
Expected: FAIL with `ImportError: cannot import name 'parse_project_folder'`

- [ ] **Step 3: Write minimal implementation**

Add to `src/joist_llm/domain/subbids.py` (after the imports, near `parse_subbid_filename`):

```python
_PROJECT_CODE = re.compile(r"^(?:\(\d{1,2}\.\d{1,2}\.\d{2,4}\)\s*)?(\d{4}[A-Za-z])_(.*)$")


def parse_project_folder(folder_name: str) -> dict:
    """Parse a training-data project folder name into code/name/address.

    e.g. "(06.06.26) 2425C_summit_sales_center_5010_n_camelback_ridge_dr"
         -> {code: "2425C", name: "summit sales center", address: "5010 n camelback ridge dr"}
    Folders without a \\d{4}[A-Z] code (e.g. _inventory) return code=None.
    """
    m = _PROJECT_CODE.match(folder_name)
    if not m:
        return {"code": None, "name": folder_name.strip("_ ").replace("_", " ") or None,
                "address": None}
    code, rest = m.group(1).upper(), m.group(2)
    tokens = rest.split("_")
    # address = from the first all-digit token onward (street numbers lead addresses)
    addr_start = next((i for i, t in enumerate(tokens) if t.isdigit()), len(tokens))
    name = " ".join(tokens[:addr_start]).strip() or None
    address = " ".join(tokens[addr_start:]).strip() or None
    return {"code": code, "name": name, "address": address}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/domain/test_subbids_corpus.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add src/joist_llm/domain/subbids.py tests/domain/test_subbids_corpus.py
git commit -m "feat(subbids): parse project folder name into code/name/address"
```

---

## Task 2: Corpus enumerator

**Files:**
- Modify: `src/joist_llm/domain/subbids.py`
- Test: `tests/domain/test_subbids_corpus.py`

- [ ] **Step 1: Write the failing test**

```python
# add to tests/domain/test_subbids_corpus.py
from pathlib import Path
from joist_llm.domain.subbids import iter_subbid_docs


def test_iter_subbid_docs(tmp_path: Path):
    proj = tmp_path / "2566R_muglia_6633_n_palm_canyon_dr" / "sub_bids"
    proj.mkdir(parents=True)
    (proj / "cabinets_vip_45,814.28_01.22.26.pdf").write_bytes(b"%PDF")
    (proj / "~drywall_si_9,800.00_01.29.26.pdf").write_bytes(b"%PDF")
    (proj / "notes.txt").write_text("skip me")  # non-extractable
    # a non-sub_bids dir must be ignored
    (tmp_path / "2566R_muglia_6633_n_palm_canyon_dr" / "bid_docs").mkdir()

    docs = list(iter_subbid_docs(tmp_path))
    assert len(docs) == 2
    d = next(x for x in docs if not x["filename"].startswith("~"))
    assert d["folder_name"] == "2566R_muglia_6633_n_palm_canyon_dr"
    assert d["doc_id"] == "2566R_muglia_6633_n_palm_canyon_dr__cabinets_vip_45,814.28_01.22.26"
    assert d["file_format"] == "pdf"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/domain/test_subbids_corpus.py::test_iter_subbid_docs -v`
Expected: FAIL with `ImportError: cannot import name 'iter_subbid_docs'`

- [ ] **Step 3: Write minimal implementation**

Add to `src/joist_llm/domain/subbids.py`:

```python
_EXTRACTABLE = {".pdf", ".docx", ".png", ".jpg", ".jpeg"}


def iter_subbid_docs(root: Path):
    """Yield one dict per extractable doc under any */sub_bids/ directory.

    dict keys: path, filename, file_format, folder_name, folder_path, doc_id.
    doc_id = "<folder_name>__<stem>" (slashes flattened) — unique across projects.
    """
    for sub in sorted(root.rglob("sub_bids")):
        if not sub.is_dir():
            continue
        folder = sub.parent
        for path in sorted(sub.rglob("*")):
            if path.is_dir() or path.suffix.lower() not in _EXTRACTABLE:
                continue
            stem = path.stem
            doc_id = f"{folder.name}__{stem}".replace("/", "__")
            yield {
                "path": path,
                "filename": path.name,
                "file_format": path.suffix.lower().lstrip("."),
                "folder_name": folder.name,
                "folder_path": str(folder),
                "doc_id": doc_id,
            }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/domain/test_subbids_corpus.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/joist_llm/domain/subbids.py tests/domain/test_subbids_corpus.py
git commit -m "feat(subbids): enumerate extractable docs under all sub_bids dirs"
```

---

## Task 3: DB schema + spine builder

**Files:**
- Create: `src/joist_llm/domain/subbids_db.py`
- Test: `tests/domain/test_subbids_db.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/domain/test_subbids_db.py
import sqlite3
from pathlib import Path

from joist_llm.domain.subbids_db import init_db, build_spine


def _make_corpus(tmp_path: Path) -> Path:
    proj = tmp_path / "2566R_muglia_6633_n_palm_canyon_dr" / "sub_bids"
    proj.mkdir(parents=True)
    (proj / "cabinets_vip_45,814.28_01.22.26.pdf").write_bytes(b"%PDF")
    (proj / "~cabinets_vip_40,000.00_01.20.26.pdf").write_bytes(b"%PDF")
    (proj / "electrical_chosen_co1_6,844.00_04.10.26.pdf").write_bytes(b"%PDF")
    return tmp_path


def test_build_spine_populates_projects_and_bids(tmp_path: Path):
    db = tmp_path / "sub-bids.db"
    init_db(db)
    n = build_spine(_make_corpus(tmp_path), db)
    assert n == 3

    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    proj = con.execute("SELECT * FROM projects").fetchone()
    assert proj["code"] == "2566R"
    assert proj["name"] == "muglia"

    cab = con.execute(
        "SELECT * FROM bids WHERE filename = 'cabinets_vip_45,814.28_01.22.26.pdf'"
    ).fetchone()
    assert cab["trade"] == "cabinets"
    assert cab["vendor"] == "vip"
    assert cab["amount"] == 45814.28
    assert cab["bid_date"] == "2026-01-22"
    assert cab["superseded"] == 0
    assert cab["project_code"] == "2566R"
    assert cab["ocr_status"] == "pending"

    sup = con.execute("SELECT superseded FROM bids WHERE filename LIKE '~%'").fetchone()
    assert sup["superseded"] == 1
    rev = con.execute("SELECT revision FROM bids WHERE filename LIKE '%co1%'").fetchone()
    assert rev["revision"] == 1


def test_build_spine_is_idempotent(tmp_path: Path):
    db = tmp_path / "sub-bids.db"
    init_db(db)
    corpus = _make_corpus(tmp_path)
    build_spine(corpus, db)
    build_spine(corpus, db)  # re-run must not duplicate
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM bids").fetchone()[0] == 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/domain/test_subbids_db.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'joist_llm.domain.subbids_db'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/joist_llm/domain/subbids_db.py
"""SQLite schema + spine builder + extraction ingest for sub-bids.db.

Stage 1 (build_spine) is the filename backbone: 100% coverage, no OCR.
Stage 4 (ingest_extraction) layers LLM line items onto a bids row.
Pure sqlite + dict mapping — no model calls — so it is unit-testable.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from joist_llm.domain.subbids import (
    iter_subbid_docs,
    parse_project_folder,
    parse_subbid_filename,
)
from benchmarks.bid_extract_truth import parse_filename_truth

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects(
  code TEXT, name TEXT, address TEXT, folder_path TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS bids(
  id INTEGER PRIMARY KEY,
  project_code TEXT, folder_path TEXT, doc_id TEXT UNIQUE, filename TEXT,
  trade TEXT, vendor TEXT, amount REAL, bid_date TEXT,
  superseded INTEGER, revision INTEGER, file_format TEXT,
  ocr_status TEXT DEFAULT 'pending', extract_status TEXT DEFAULT 'pending',
  extracted_total REAL, total_matches_filename INTEGER,
  vendor_name TEXT, scope_summary TEXT, payment_terms TEXT,
  includes_materials INTEGER, includes_labor INTEGER, valid_until TEXT
);
CREATE TABLE IF NOT EXISTS line_items(
  id INTEGER PRIMARY KEY, bid_id INTEGER,
  description TEXT, quantity REAL, unit TEXT, unit_price REAL, total REAL, trade TEXT
);
CREATE TABLE IF NOT EXISTS trade_allocations(
  id INTEGER PRIMARY KEY, bid_id INTEGER, trade TEXT, amount REAL
);
"""


def init_db(db: Path) -> None:
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as con:
        con.executescript(SCHEMA)
        con.commit()


def build_spine(root: Path, db: Path) -> int:
    """Insert projects + one bids row per doc from filenames. Idempotent
    (INSERT OR IGNORE on the unique folder_path / doc_id). Returns docs seen."""
    seen = 0
    with closing(sqlite3.connect(db)) as con:
        for doc in iter_subbid_docs(root):
            proj = parse_project_folder(doc["folder_name"])
            con.execute(
                "INSERT OR IGNORE INTO projects(code, name, address, folder_path) "
                "VALUES (?,?,?,?)",
                (proj["code"], proj["name"], proj["address"], doc["folder_path"]),
            )
            sb = parse_subbid_filename(doc["filename"])
            truth = parse_filename_truth(doc["filename"])
            con.execute(
                "INSERT OR IGNORE INTO bids("
                "project_code, folder_path, doc_id, filename, trade, vendor, amount, "
                "bid_date, superseded, revision, file_format) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    proj["code"], doc["folder_path"], doc["doc_id"], doc["filename"],
                    truth["trade"] or (sb.trade if sb else None),
                    sb.vendor if sb else None,
                    truth["total_amount"] if truth["total_amount"] is not None
                    else (sb.amount if sb else None),
                    truth["bid_date"],
                    int(bool(sb and sb.superseded)),
                    int(bool(sb and sb.revision)),
                    doc["file_format"],
                ),
            )
            seen += 1
        con.commit()
    return seen
```

Note: `benchmarks` is importable from the repo root (the existing scripts do
`sys.path.insert(0, repo_root)`). If `pytest` is run from the repo root with the
project installed editable (`pip install -e .`), `import benchmarks...` resolves.
Verify in Step 4; if it fails, add `import sys; sys.path.insert(0, <repo_root>)`
at the top of `subbids_db.py` as the existing benchmark scripts do.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/domain/test_subbids_db.py -v`
Expected: PASS (2 tests). If `import benchmarks` fails, apply the sys.path note above, then re-run.

- [ ] **Step 5: Commit**

```bash
git add src/joist_llm/domain/subbids_db.py tests/domain/test_subbids_db.py
git commit -m "feat(subbids): sqlite schema + filename spine builder"
```

---

## Task 4: Sidecar → DB ingest (line items + validation flag)

**Files:**
- Modify: `src/joist_llm/domain/subbids_db.py`
- Test: `tests/domain/test_subbids_db.py`

- [ ] **Step 1: Write the failing test**

```python
# add to tests/domain/test_subbids_db.py
from joist_llm.domain.subbids_db import ingest_extraction


def test_ingest_extraction_loads_line_items_and_validation(tmp_path: Path):
    db = tmp_path / "sub-bids.db"
    init_db(db)
    build_spine(_make_corpus(tmp_path), db)
    doc_id = "2566R_muglia_6633_n_palm_canyon_dr__cabinets_vip_45,814.28_01.22.26"

    parsed = {
        "vendor_name": "VIP Cabinets LLC",
        "trade": "cabinets",
        "total_amount": 45814.28,
        "scope_summary": "Custom frameless cabinets",
        "payment_terms": "50% deposit",
        "includes_materials": True,
        "includes_labor": True,
        "valid_until": None,
        "trade_allocations": [{"trade": "cabinets", "amount": 45814.28}],
        "line_items": [
            {"description": "Kitchen lowers", "quantity": 1, "unit": "LS",
             "unit_price": 32109.53, "total": 32109.53, "trade": "cabinets"},
            {"description": "Island", "quantity": 1, "unit": "LF",
             "unit_price": 9506.7, "total": 9506.7, "trade": "cabinets"},
        ],
    }
    ingest_extraction(db, doc_id, parsed)

    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    bid = con.execute("SELECT * FROM bids WHERE doc_id = ?", (doc_id,)).fetchone()
    assert bid["extract_status"] == "ok"
    assert bid["vendor_name"] == "VIP Cabinets LLC"
    assert bid["extracted_total"] == 45814.28
    assert bid["total_matches_filename"] == 1  # 45814.28 matches filename amount
    assert bid["includes_materials"] == 1

    items = con.execute(
        "SELECT * FROM line_items WHERE bid_id = ? ORDER BY id", (bid["id"],)
    ).fetchall()
    assert len(items) == 2
    assert items[0]["unit"] == "LS"
    assert items[1]["unit_price"] == 9506.7

    alloc = con.execute(
        "SELECT * FROM trade_allocations WHERE bid_id = ?", (bid["id"],)
    ).fetchall()
    assert len(alloc) == 1
    assert alloc[0]["amount"] == 45814.28


def test_ingest_extraction_total_mismatch_flagged(tmp_path: Path):
    db = tmp_path / "sub-bids.db"
    init_db(db)
    build_spine(_make_corpus(tmp_path), db)
    doc_id = "2566R_muglia_6633_n_palm_canyon_dr__cabinets_vip_45,814.28_01.22.26"
    ingest_extraction(db, doc_id, {"total_amount": 99999.0, "line_items": []})
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    bid = con.execute("SELECT * FROM bids WHERE doc_id = ?", (doc_id,)).fetchone()
    assert bid["total_matches_filename"] == 0


def test_ingest_extraction_is_idempotent(tmp_path: Path):
    db = tmp_path / "sub-bids.db"
    init_db(db)
    build_spine(_make_corpus(tmp_path), db)
    doc_id = "2566R_muglia_6633_n_palm_canyon_dr__cabinets_vip_45,814.28_01.22.26"
    parsed = {"total_amount": 45814.28,
              "line_items": [{"description": "x", "quantity": 1, "unit": "LS",
                              "unit_price": 1.0, "total": 1.0, "trade": "cabinets"}]}
    ingest_extraction(db, doc_id, parsed)
    ingest_extraction(db, doc_id, parsed)  # re-run must replace, not append
    con = sqlite3.connect(db)
    bid = con.execute("SELECT id FROM bids WHERE doc_id = ?", (doc_id,)).fetchone()
    n = con.execute("SELECT COUNT(*) FROM line_items WHERE bid_id = ?", (bid[0],)).fetchone()[0]
    assert n == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/domain/test_subbids_db.py -v`
Expected: FAIL with `ImportError: cannot import name 'ingest_extraction'`

- [ ] **Step 3: Write minimal implementation**

Add to `src/joist_llm/domain/subbids_db.py`:

```python
def _f(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _b(value) -> int | None:
    return None if value is None else int(bool(value))


def ingest_extraction(db: Path, doc_id: str, parsed: dict) -> None:
    """Layer a parsed extraction (the sidecar's `parsed` dict) onto its bid row:
    enrich bids, replace its line_items/trade_allocations. Idempotent per doc_id.
    Sets total_matches_filename by comparing extracted total to the filename amount.
    """
    with closing(sqlite3.connect(db)) as con:
        row = con.execute(
            "SELECT id, amount FROM bids WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"no bid row for doc_id {doc_id!r} (run build_spine first)")
        bid_id, filename_amount = row

        extracted_total = _f(parsed.get("total_amount"))
        matches = None
        if extracted_total is not None and filename_amount is not None:
            matches = int(abs(extracted_total - filename_amount) < 0.01)

        con.execute(
            "UPDATE bids SET extract_status='ok', extracted_total=?, "
            "total_matches_filename=?, vendor_name=?, scope_summary=?, payment_terms=?, "
            "includes_materials=?, includes_labor=?, valid_until=? WHERE id=?",
            (
                extracted_total, matches,
                parsed.get("vendor_name"), parsed.get("scope_summary"),
                parsed.get("payment_terms"),
                _b(parsed.get("includes_materials")), _b(parsed.get("includes_labor")),
                parsed.get("valid_until"), bid_id,
            ),
        )
        # replace children so re-ingest is idempotent
        con.execute("DELETE FROM line_items WHERE bid_id = ?", (bid_id,))
        con.execute("DELETE FROM trade_allocations WHERE bid_id = ?", (bid_id,))
        con.executemany(
            "INSERT INTO line_items(bid_id, description, quantity, unit, unit_price, total, trade) "
            "VALUES (?,?,?,?,?,?,?)",
            [
                (bid_id, li.get("description"), _f(li.get("quantity")), li.get("unit"),
                 _f(li.get("unit_price")), _f(li.get("total")), li.get("trade"))
                for li in (parsed.get("line_items") or [])
            ],
        )
        con.executemany(
            "INSERT INTO trade_allocations(bid_id, trade, amount) VALUES (?,?,?)",
            [
                (bid_id, ta.get("trade"), _f(ta.get("amount")))
                for ta in (parsed.get("trade_allocations") or [])
            ],
        )
        con.commit()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/domain/test_subbids_db.py -v`
Expected: PASS (5 tests total)

- [ ] **Step 5: Commit**

```bash
git add src/joist_llm/domain/subbids_db.py tests/domain/test_subbids_db.py
git commit -m "feat(subbids): ingest extraction sidecar into line_items + bids enrichment"
```

---

## Task 5: Driver script — spine / ocr / extract / ingest stages

**Files:**
- Create: `scripts/build_subbids_db.py`
- Test: manual (reuses already-benchmarked OCR/extract code; the unit-tested core is Tasks 1-4)

- [ ] **Step 1: Write the driver**

```python
# scripts/build_subbids_db.py
"""Build training-data/_derived/sub-bids.db in four resumable stages.

  spine   : filenames -> projects/bids rows (free, 100% coverage)
  ocr     : pdf/image -> _derived/subbid_md/<doc_id>.md   (skip if exists)
  extract : markdown  -> _derived/subbid_json/<doc_id>.json (skip if exists)
  ingest  : json sidecars -> line_items/trade_allocations + bids enrichment

Resumable: ocr/extract skip docs whose sidecar already exists, so a killed run
resumes by re-running the same command.

Usage:
  python scripts/build_subbids_db.py --stage spine
  python scripts/build_subbids_db.py --stage ocr     --project dickmann
  python scripts/build_subbids_db.py --stage extract --project dickmann \\
      --base-url http://127.0.0.1:7100/v1 --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit
  python scripts/build_subbids_db.py --stage ingest
  python scripts/build_subbids_db.py --calibrate --project dickmann --base-url ... --model ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from joist_llm.domain.subbids import iter_subbid_docs  # noqa: E402
from joist_llm.domain.subbids_db import (  # noqa: E402
    build_spine,
    init_db,
    ingest_extraction,
)
from benchmarks.bid_extract_backends import extract_bid_mlx  # noqa: E402
from benchmarks.bid_extract_prompt import parse_and_postprocess  # noqa: E402
from benchmarks.run_benchmarks import load_prompt  # noqa: E402
from benchmarks.run_ocr_mlx import transcribe_doc  # noqa: E402

ROOT = REPO / "training-data"
DERIVED = ROOT / "_derived"
DB = DERIVED / "sub-bids.db"
MD_DIR = DERIVED / "subbid_md"
JSON_DIR = DERIVED / "subbid_json"
OCR_MODEL = "mlx-community/olmOCR-7B-0725-8bit"


def _docs(project: str | None):
    for d in iter_subbid_docs(ROOT):
        if project and project.lower() not in d["folder_name"].lower():
            continue
        yield d


def stage_spine() -> None:
    init_db(DB)
    n = build_spine(ROOT, DB)
    print(f"spine: {n} docs across projects -> {DB}")


def stage_ocr(project: str | None, max_pages: int) -> None:
    MD_DIR.mkdir(parents=True, exist_ok=True)
    prompt = load_prompt("ocr_extract")
    ok = skipped = errors = 0
    for d in _docs(project):
        out = MD_DIR / f"{d['doc_id']}.md"
        if out.exists():
            skipped += 1
            continue
        if d["file_format"] != "pdf":
            errors += 1  # image/docx tail: spine-only, logged not failed
            print(f"  skip non-pdf (tail): {d['filename']}")
            continue
        try:
            md, _ = transcribe_doc(OCR_MODEL, d["path"], prompt, dpi=200,
                                   max_side=2048, max_pages=max_pages, timeout_s=300)
            out.write_text(md)
            ok += 1
            print(f"  ocr ok: {d['doc_id']} ({len(md)} chars)")
        except Exception as e:  # noqa: BLE001 — log the tail, keep going
            errors += 1
            print(f"  ocr ERROR {d['doc_id']}: {type(e).__name__}: {e}")
    print(f"ocr: ok={ok} skipped_cached={skipped} tail/errors={errors} -> {MD_DIR}")


def stage_extract(project: str | None, base_url: str, model: str) -> None:
    JSON_DIR.mkdir(parents=True, exist_ok=True)
    ok = skipped = errors = 0
    for d in _docs(project):
        md = MD_DIR / f"{d['doc_id']}.md"
        out = JSON_DIR / f"{d['doc_id']}.json"
        if out.exists() or not md.exists():
            skipped += 1
            continue
        res = extract_bid_mlx(md.read_text(errors="ignore"), model=model, base_url=base_url)
        if res["error"]:
            errors += 1
            print(f"  extract ERROR {d['doc_id']}: {res['error']}")
            continue
        try:
            parsed = parse_and_postprocess(res["raw"])
        except Exception as e:  # noqa: BLE001
            errors += 1
            print(f"  postprocess ERROR {d['doc_id']}: {type(e).__name__}: {e}")
            continue
        out.write_text(json.dumps({"doc_id": d["doc_id"], "parsed": parsed,
                                   "wall_s": res["wall_s"]}, indent=1))
        ok += 1
        print(f"  extract ok: {d['doc_id']} ({res['wall_s']}s)")
    print(f"extract: ok={ok} skipped={skipped} errors={errors} -> {JSON_DIR}")


def stage_ingest(project: str | None) -> None:
    ok = missing = 0
    for d in _docs(project):
        sidecar = JSON_DIR / f"{d['doc_id']}.json"
        if not sidecar.exists():
            missing += 1
            continue
        rec = json.loads(sidecar.read_text())
        if rec.get("parsed"):
            ingest_extraction(DB, d["doc_id"], rec["parsed"])
            ok += 1
    print(f"ingest: enriched={ok} no_sidecar={missing} -> {DB}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["spine", "ocr", "extract", "ingest"])
    ap.add_argument("--calibrate", action="store_true",
                    help="run spine+ocr+extract+ingest for one --project, then report")
    ap.add_argument("--project", help="case-insensitive folder-name substring filter")
    ap.add_argument("--base-url", default="http://127.0.0.1:7100/v1")
    ap.add_argument("--model", default="mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit")
    ap.add_argument("--max-pages", type=int, default=8)
    args = ap.parse_args()

    if args.calibrate:
        if not args.project:
            ap.error("--calibrate requires --project")
        stage_spine()
        stage_ocr(args.project, args.max_pages)
        stage_extract(args.project, args.base_url, args.model)
        stage_ingest(args.project)
        _report(args.project)
        return 0

    if args.stage == "spine":
        stage_spine()
    elif args.stage == "ocr":
        stage_ocr(args.project, args.max_pages)
    elif args.stage == "extract":
        stage_extract(args.project, args.base_url, args.model)
    elif args.stage == "ingest":
        stage_ingest(args.project)
    else:
        ap.error("pass --stage or --calibrate")
    return 0


def _report(project: str | None) -> None:
    import sqlite3
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    where = "WHERE folder_path LIKE ?" if project else ""
    args = (f"%{project}%",) if project else ()
    total = con.execute(f"SELECT COUNT(*) FROM bids {where}", args).fetchone()[0]
    extracted = con.execute(
        f"SELECT COUNT(*) FROM bids {where + (' AND' if where else 'WHERE')} extract_status='ok'",
        args).fetchone()[0]
    matched = con.execute(
        f"SELECT COUNT(*) FROM bids {where + (' AND' if where else 'WHERE')} total_matches_filename=1",
        args).fetchone()[0]
    items = con.execute(
        "SELECT COUNT(*) FROM line_items WHERE bid_id IN "
        f"(SELECT id FROM bids {where})", args).fetchone()[0]
    print("\n=== CALIBRATION REPORT ===")
    print(f"project filter   : {project}")
    print(f"bids (spine)     : {total}")
    print(f"extracted ok     : {extracted}  ({extracted}/{total})")
    print(f"total match truth: {matched}/{extracted}")
    print(f"line items loaded: {items}")
    print("Decide on the full run (drop --project) from these numbers.")


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Verify the spine stage runs on the real corpus**

Run: `python scripts/build_subbids_db.py --stage spine`
Expected: prints `spine: <N> docs across projects -> .../sub-bids.db` with N around 3,132. Confirm the DB file exists:
`sqlite3 training-data/_derived/sub-bids.db "SELECT COUNT(*) FROM bids; SELECT COUNT(*) FROM projects;"`

- [ ] **Step 3: Verify ingest is a no-op without sidecars (safe ordering)**

Run: `python scripts/build_subbids_db.py --stage ingest`
Expected: `ingest: enriched=0 no_sidecar=<N> -> ...` (no crash; nothing to ingest yet).

- [ ] **Step 4: Add `_derived` artifacts to .gitignore**

Add to `.gitignore` if not already covered:
```
training-data/_derived/sub-bids.db
training-data/_derived/subbid_md/
training-data/_derived/subbid_json/
```

- [ ] **Step 5: Commit**

```bash
git add scripts/build_subbids_db.py .gitignore
git commit -m "feat(subbids): four-stage resumable build_subbids_db driver + calibration report"
```

---

## Task 6: Calibration run (gates the full corpus)

**Files:** none (operational task)

- [ ] **Step 1: Start the local MLX extractor server**

Run: `scripts/mlx_servers.sh` (or confirm a server is up at the `--base-url`).
Confirm: `curl -s http://127.0.0.1:7100/v1/models` returns the model id.

- [ ] **Step 2: Run calibration on one fresh (un-OCR'd) project**

Pick a project with mostly PDFs, e.g. muglia:
Run:
```bash
python scripts/build_subbids_db.py --calibrate --project muglia \
  --base-url http://127.0.0.1:7100/v1 \
  --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit
```
Expected: each stage logs per-doc progress, then the CALIBRATION REPORT prints bids/extracted/match/line-item counts.

- [ ] **Step 3: Validate against Dickmann gold (quality check)**

Run extract+ingest against Dickmann (already OCR'd gold exists, but the driver re-OCRs by doc_id; to reuse gold markdown, copy gold md into `subbid_md/` first if desired). Then spot-check:
```bash
sqlite3 training-data/_derived/sub-bids.db \
  "SELECT trade, vendor, amount, extracted_total, total_matches_filename \
   FROM bids WHERE folder_path LIKE '%dickmann%' AND extract_status='ok' LIMIT 10;"
```
Expected: extracted_total matches amount for most rows (`total_matches_filename=1`).

- [ ] **Step 4: Record the numbers and STOP**

Write the calibration report (docs/doc count, OCR + extract wall-time per doc, gate/match rates, format-tail count) into `docs/local-subbids-db-calibration-<date>.md`. Extrapolate to full-corpus hours. **Present to the user before launching the full run** — do not auto-proceed.

- [ ] **Step 5: Commit the calibration record**

```bash
git add docs/local-subbids-db-calibration-*.md
git commit -m "docs: sub-bids.db calibration results on one project"
```

---

## Full-corpus run (post-calibration, user-gated)

Not a task — operational, run only after the user approves the calibration numbers:

```bash
python scripts/build_subbids_db.py --stage spine                     # instant, 100%
python scripts/build_subbids_db.py --stage ocr      # hours, resumable; re-run after kills
python scripts/build_subbids_db.py --stage extract  # hours, resumable
python scripts/build_subbids_db.py --stage ingest                    # seconds
```

---

## Self-Review

- **Spec coverage:** projects/bids/line_items/trade_allocations schema (Task 3/4) ✓; filename spine 100% (Task 3) ✓; OCR+extract reuse + sidecars + resumability (Task 5) ✓; superseded/revision flags kept (Task 3) ✓; filename-vs-extracted validation flag (Task 4) ✓; `_derived` locations (Task 5) ✓; calibrate-first gate (Task 6) ✓; format-tail logged not failed (Task 5 `stage_ocr`) ✓; lump-sum limitation — captured as-is, no normalization (out of scope) ✓.
- **Placeholder scan:** every code step contains complete code; no TBD/TODO.
- **Type consistency:** `iter_subbid_docs` dict keys (path/filename/file_format/folder_name/folder_path/doc_id) are consistent across Tasks 2/3/5; `ingest_extraction(db, doc_id, parsed)` signature consistent Tasks 4/5; `parse_project_folder` returns code/name/address consistent Tasks 1/3.
- **Known risk:** `import benchmarks...` from `src/` — Task 3 Step 3 notes the sys.path fallback; verified at Task 3 Step 4.
