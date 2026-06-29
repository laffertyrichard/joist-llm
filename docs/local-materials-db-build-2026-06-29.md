# Finish-Materials DB — build results (2026-06-29)

Mined `training-data/_derived/materials.db` from the existing `sub-bids.db`
`line_items` (no re-OCR). Spec: `docs/superpowers/specs/2026-06-29-materials-db-design.md`.
Plan: `docs/superpowers/plans/2026-06-29-materials-db.md`. Code:
`src/joist_llm/domain/materials_db.py` + `scripts/build_materials_db.py`.

## Final numbers

- **7,989 material rows** — 6,124 heuristic-kept, 1,865 LLM-kept.
- **6,186 priced** (`has_price=1`); 1,803 zero/null-price rows kept for their product
  callout (`has_price=0`).
- Source funnel: 15,058 IN-trade line items → 6,124 heuristic keep, 3,757 heuristic
  drop, 5,174 ambiguous → LLM (1,966 keep / 3,208 drop) → 104 bare lump sums dropped
  by the post-LLM guard.

### By trade
appliances 1,650 · plumbing 1,473 · windows_doors 964 · cabinets 914 · tile 777 ·
countertops 675 · flooring 445 · electrical 426 · specialty 371 · glass 294.

### By unit
EA 5,575 · SF 1,302 · LF 458 · LS 316 · then long tail (pcs, PC, Yd, …).

## How it was classified

1. **Heuristic** (`classify`, deterministic, unit-tested) over IN-trade rows only:
   labor/service token → drop; `^material` prefix → keep; material unit (SF/LF/SLAB/
   ROLL/SY/SQF) → keep; count unit + product noun → keep; else ambiguous.
2. **Local LLM adjudication** of the ambiguous remainder (5,174 rows) via the MLX
   server (`Qwen3-30B-A3B-Instruct-2507-4bit`), KEEP/DROP, defaulting to DROP on any
   uncertainty. Verdicts cached in `llm_cache` (committed every 50) so the ~1.5–3h
   pass is crash-resumable.
3. **Bare lump-sum guard:** an LS row with no product callout (a room/area total like
   "Kitchen", "Pantry") is dropped even on an LLM keep — no per-unit price, no catalog
   callout, likeliest bundled material+labor. Removed 104 rows.

## Quality

- 0 OUT-trade rows, 0 labor-token rows (structural — the pipeline filters both before
  insert; these are not independent quality signals).
- Independent sample check: real product callouts flow through (Brizo/Hansgrohe/Kohler
  fixtures, TOTO Neorest, Arizona Tile quartzite, Vadara/Cactus stone, Marvin-style
  doors). The 311 remaining LLM-kept LS rows are cabinet/stone/tile **material
  packages** with product callouts and prices (cabinet material portion is in scope).

## Rebuild

```
python scripts/build_materials_db.py
```
`materials` is rebuilt each run; `llm_cache` persists, so a rebuild after a heuristic
or guard change is seconds (no LLM calls). `materials.db` is gitignored.

## Known limits (v1)

- **Plumbing/electrical** mix rough (out) with fixtures (in); rough rows mostly drop on
  labor tokens or via the LLM, but this is not precise. The dedicated plumbing-fixture
  re-extraction pass (separate effort) is where ~16 large fixture schedules with
  under-captured line items get fixed — partial coverage accepted here.
- Cost-prior queries should filter by `unit` (per-unit units) and/or `has_price=1`;
  lump-sum (LS) rows carry package totals, not per-unit prices.
