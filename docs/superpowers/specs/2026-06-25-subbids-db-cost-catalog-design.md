# sub-bids.db Cost-Catalog Builder — Design

**Date:** 2026-06-25
**Status:** Approved (pending spec review)
**Goal:** Build one `sub-bids.db` from every sub-bid document across all project
folders, as complete as possible (project, trade, vendor, date, total, and
per-line items/units/prices), to seed a cost catalog that later ties to Joist's
room-based estimations.

## Reality check (what exists vs. what doesn't)

- ✅ **Filename parser** (`domain/subbids.py::parse_subbid_filename`) yields
  trade / vendor / amount / date / superseded / revision **deterministically for
  all 3,132 docs**, free, in minutes.
- ✅ **Bid extractor** (`benchmarks/bid_extract_*`, `run_bid_extract.py`) turns
  pre-OCR'd markdown into rich JSON (line_items, units, scope, exclusions,
  totals) with a validation gate. Proven on the Dickmann gold set.
- ❌ **OCR** of the sub_bids corpus: ~14 of 3,132 docs have markdown (likely
  basename collisions). Effectively **0% done**. This is the heavy, un-built work.
- ❌ **The relational `sub-bids.db` load** — the explicit deliverable — does not exist.

The extractor "works great," but it eats markdown that does not exist yet for
~3,100 docs. Cost and risk live in **OCR + DB load**, not extraction.

## Corpus

- ~3,218 files under `*/sub_bids/**`; ~3,132 are extractable (2,931 pdf, 150 jpg,
  35 docx, 33 png, others). ~47 project folders.
- ~6% tail (msg / xlsx / webloc / zip / heic / corrupt) won't OCR cleanly.

## Core principle

The **filename spine is the backbone** (free, 100% coverage, and the extractor's
own ground truth). **OCR + LLM line items are enrichment** layered on top. The DB
is queryable after Stage 1 and gets richer as later stages fill in. Never ask the
LLM for trade/amount/date — the filename is more reliable, and the filename-vs-
extraction comparison becomes a per-bid validation flag.

## Architecture — four physical, resumable stages

Each stage writes to disk before the next reads it. Stages 2/3 cache per-doc
sidecars and skip if the sidecar exists, so a killed run resumes by re-running
the same command.

| # | Stage | Input → Output | Cost | Code |
|---|-------|----------------|------|------|
| 1 | **Spine** | all `*/sub_bids/**` filenames → `projects` + `bids` rows | seconds, 100% | extend `domain/subbids.py` |
| 2 | **OCR** | pdf/image → `_derived/subbid_md/<doc_id>.md` | hours, cached | reuse `scripts/olmocr_sidecar.py` / `run_ocr_mlx.py` |
| 3 | **Extract** | markdown → `_derived/subbid_json/<doc_id>.json` | hours, cached | reuse `benchmarks/run_bid_extract.py` |
| 4 | **Ingest** | JSON sidecars → `line_items` + `trade_allocations`, update `bids` | seconds | new, small |

`doc_id` = the file stem (the extractor already keys on this). Filenames are not
globally unique across projects, so the canonical `doc_id`/key is
`<project_code>/<stem>` (or `folder_path + stem`) to avoid cross-project
collisions.

## Schema (SQLite — matches existing `domain/*.py`; deliverable is literally a `.db` file)

```sql
projects(
  code TEXT,            -- e.g. 2566R (\d{4}[RC]); R=residential C=commercial
  name TEXT,            -- client / project name from folder
  address TEXT,
  folder_path TEXT PRIMARY KEY
)

bids(                   -- one row per sub-bid document
  id INTEGER PRIMARY KEY,
  project_code TEXT,
  folder_path TEXT,
  doc_id TEXT,          -- file stem
  filename TEXT,
  -- filename truth (Stage 1, always present):
  trade TEXT,
  vendor TEXT,
  amount REAL,          -- filename total
  bid_date TEXT,
  superseded INTEGER,   -- ~ prefix
  revision INTEGER,     -- co1 / rev token
  file_format TEXT,
  -- pipeline status:
  ocr_status TEXT,      -- pending | ok | empty | error
  extract_status TEXT,  -- pending | ok | gate_fail | error
  -- extraction enrichment (Stage 4, nullable):
  extracted_total REAL,
  total_matches_filename INTEGER,  -- validation flag
  vendor_name TEXT,
  scope_summary TEXT,
  payment_terms TEXT,
  includes_materials INTEGER,
  includes_labor INTEGER,
  valid_until TEXT
)

line_items(
  id INTEGER PRIMARY KEY,
  bid_id INTEGER,       -- FK -> bids.id
  description TEXT,
  quantity REAL,
  unit TEXT,
  unit_price REAL,
  total REAL,
  trade TEXT
)

trade_allocations(     -- bids spanning multiple trades
  id INTEGER PRIMARY KEY,
  bid_id INTEGER,       -- FK -> bids.id
  trade TEXT,
  amount REAL
)
```

## Project folder parsing

Folder names: optional leading `(MM.DD.YY)`, then `<code>_<name>_<address>`, e.g.
`(06.06.26) 2425C_summit_sales_center_5010_n_camelback_ridge_dr` or
`2566R_muglia_6633_n_palm_canyon_dr`. Parse `code` as the `\d{4}[RC]` token; keep
the remainder as name/address best-effort. **`folder_path` is the unambiguous
key**; `code` is best-effort (variants like v2/p2/p3/minor exist).

## Locations

- DB: `training-data/_derived/sub-bids.db`
- Markdown sidecars: `training-data/_derived/subbid_md/`
- JSON sidecars: `training-data/_derived/subbid_json/`

(Matches the existing `_derived/rag_parsed` cache convention.)

## History handling

Keep **all** bids including superseded (`~`) and revisions (`co1`/`rev`), with
`superseded` / `revision` boolean columns. Queries filter to current; full history
preserved.

## Calibration (execution stage 0 — gates the full run)

Run all four stages on a small slice, report, then decide on the full run.

- **Quality/pipeline validation:** Dickmann — already has gold OCR markdown and
  reference extractions, so the DB load is checkable against known-good (cheap).
- **OCR throughput:** time Stage 2 on **one fresh, un-OCR'd project** to get a
  real per-doc OCR number (Dickmann is already OCR'd, so it can't measure this).
- **Report:** docs processed, OCR/extract wall-time per doc, gate pass rate,
  filename-vs-extracted total match rate, and the format/error tail. Extrapolate
  to full-corpus hours. **Stop and present before committing to the full run.**

## Known limitations (recorded, not solved now)

1. **Lump-sum line items.** Many line items are `unit="LS"`. The room-based
   *per-unit* (per-SF / per-LF) cost goal needs normalization the bid data may
   not fully support. The DB captures whatever granularity the bid provides; the
   per-unit catalog derivation is a later, separate effort.
2. **Format tail (~6%).** msg/xlsx/heic/corrupt files won't OCR; those bids still
   get a full filename spine (project/trade/vendor/amount/date), just no line
   items. Logged, not failed.

## Testing

- Unit: project-folder parser and the Stage-4 ingest mapping (JSON sidecar →
  rows), using a couple of saved real sidecars from `benchmarks/results/bid-*` as
  fixtures. Assert filename-vs-extracted validation flag logic.
- Integration: run Stages 1+4 over the Dickmann reference sidecars end-to-end into
  a temp DB; assert row counts, FK integrity, and that known bids land correctly.
- (Stages 2/3 are reused, already-benchmarked code — no new tests there.)

## Out of scope

- Per-unit cost-catalog normalization / room mapping (the *next* project).
- Any API endpoint or UI over the DB.
- Re-OCR quality tuning beyond the existing benchmarked backend choice.
