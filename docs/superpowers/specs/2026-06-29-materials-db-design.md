# Finish-Materials DB — Design

**Date:** 2026-06-29
**Branch:** `feat/subbids-db`
**Source:** `training-data/_derived/sub-bids.db` (3,144 bids, 20,007 line_items)
**Output:** `training-data/_derived/materials.db` (separate, gitignored)

## Goal

Mine pure finish-MATERIAL line items out of the existing `sub-bids.db` `line_items`
into a separate occurrence-level DB, so soft bids can pull real material costs +
product callouts (material cost priors). No re-OCR / re-extract — callouts already
live in `line_items.description`.

## Locked decisions (carried from handoff + brainstorm 2026-06-29)

- **Hybrid classification:** cheap deterministic heuristic first, local LLM only on the
  ambiguous remainder.
- **Mine existing `line_items`** — no re-extraction.
- **Occurrence-level rows with provenance** — keep the real cross-vendor price
  distribution; do NOT dedup to canonical products.
- **Separate DB** (`materials.db`), not a table on `sub-bids.db`.
- **Drop bundled material+labor rows** — only unambiguously material-only rows qualify.

### Trade scope

- **IN:** `tile, flooring, countertops, appliances, cabinets, glass, plumbing,
  electrical, windows_doors, specialty`.
  - `windows_doors` confirmed IN 2026-06-29 (custom windows/doors/glass = finish material).
  - `specialty` confirmed IN 2026-06-29 — but run through the classifier (mixed bag:
    keep material like touchscreens/trim, drop rentals/service/delivery).
- **OUT:** framing, drywall, demolition, rough plumbing/electrical, hvac, roofing,
  stucco, concrete, masonry, insulation, landscaping, painting (paint = turnkey),
  general, installation, cleaning. (OUT trades are filtered in SQL and never
  enter the pipeline.)
- **Within-trade rough vs fixture:** `plumbing`/`electrical` mix rough (OUT) with
  fixtures/lighting (IN). Not special-cased — rough rows carry labor/install tokens
  (→DROP) or fall to AMBIGUOUS (→LLM). Precise fixture capture is deferred to the
  dedicated plumbing-fixture re-extraction pass (out of scope here).

### Zero-price rows

`has_price` flag, not dropped. ~2,975 IN-trade rows have $0 price but carry product
callouts (e.g. "Material: Classic White Laminate ..."). Cost-prior queries filter
`has_price=1`; catalog/callout queries still see them.

## Schema (`materials.db`)

```sql
CREATE TABLE materials(
  id INTEGER PRIMARY KEY,
  -- provenance (denormalized so materials.db is self-contained, no cross-db join)
  src_line_item_id INTEGER, doc_id TEXT, project_code TEXT,
  vendor TEXT, bid_date TEXT, trade TEXT,
  -- the line item, mined verbatim
  description TEXT, quantity REAL, unit TEXT, unit_price REAL, total REAL,
  -- classification
  has_price INTEGER,      -- 1 if unit_price>0 OR total>0 else 0
  classified_by TEXT      -- 'heuristic' | 'llm'
);
CREATE TABLE llm_cache(src_line_item_id INTEGER PRIMARY KEY, verdict TEXT);  -- 'keep'|'drop'
```

`materials` is dropped + rebuilt every run. `llm_cache` persists across runs.

## Pipeline (`src/joist_llm/domain/materials_db.py`)

1. **Select** — `line_items` JOIN `bids` (for vendor/project_code/bid_date/doc_id),
   filtered to IN trades via `line_items.trade IN (...)`. Provenance pulled in the
   same query.
2. **Heuristic** `classify(description, unit) -> 'keep' | 'drop' | 'ambiguous'`
   (deterministic; the money/correctness path; unit-tested). Decision order:
   1. labor/service token present
      (`install|labor|demo|prep|freight|remove|haul|service|rental|trip charge|delivery|flat fee`)
      → **drop**
   2. `^material` prefix (already past the labor check) → **keep**
   3. unit ∈ {SF, LF, SLAB, ROLL, SY, SQF} → **keep** (material-specific units)
   4. unit ∈ {EA, EACH, PC, PCS, SET, PIECE} AND product noun present → **keep**
   5. else → **ambiguous**
3. **LLM adjudication** — ambiguous rows only (~2.5–4k). One KEEP/DROP per row via the
   local server (`http://127.0.0.1:7003/v1`,
   `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit`). Verdict cached in `llm_cache`
   keyed by `src_line_item_id`. **Resumable:** on re-run, cache hits skip the model;
   only un-judged rows call out. The LLM call is injected (a callable) so tests stub it.
4. **Write** — insert all `keep` rows (heuristic + llm) into `materials` with `has_price`
   and `classified_by`.

## Testing (hermetic, mirrors `tests/domain/test_subbids_db.py`)

- **Heuristic** — parametrized cases: `Material -` → keep; install/labor → drop;
  SF/LF unit → keep; LS lump-sum → ambiguous; service/delivery → drop;
  zero-price material → keep with `has_price=0`.
- **LLM stage** — injected stub callable (no network); verify ambiguous rows are routed
  and cached, cache hits skip the stub on re-run.
- **End-to-end build** — over a temp `sub-bids.db` built from a tiny fixture corpus;
  assert OUT trades excluded, keepers written with correct provenance + flags, and the
  build is idempotent (drop+rebuild yields the same `materials` rows).

## Out of scope (YAGNI — add when a query needs it)

- Canonical product catalog / dedup, material categories/normalization, embeddings.
- Precise plumbing-fixture capture (dedicated re-extraction pass, separate effort).
