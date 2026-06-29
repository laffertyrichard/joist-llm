# HANDOFF — Build the finish-materials DB

Paste this into a cleared session. Project: `/Users/mccully/projects/joist-llm`,
branch `feat/subbids-db`.

## Your task

Build a **separate DB of pure finish-MATERIAL line items** mined from the just-completed
`sub-bids.db`, so soft bids can pull real material costs + product callouts.

## Read these first (they have the full context)

1. `docs/superpowers/plans/NEXT-materials-db-seed.md` — the materials-DB plan seed with
   locked decisions + the open trade-scope question.
2. `docs/local-subbids-db-fullbuild-2026-06-26.md` — how the source DB was built, final
   numbers, and the **full integrity review** (read the review section — it has the one
   issue that affects you: plumbing-fixture under-capture).
3. `src/joist_llm/domain/subbids_db.py` — the source DB schema (bids / line_items /
   trade_allocations / projects).

## Current state (verified 2026-06-29)

- **Source DB built:** `training-data/_derived/sub-bids.db` — 3,144 bids, 2,861 extracted,
  **20,007 line_items**, 3,529 trade_allocations, 41 projects. (gitignored; on disk.)
- `line_items` schema: `bid_id, description, quantity, unit, unit_price, total, trade`.
  Material callouts already live in `description` (e.g. "Material - tile (12x24 limestone,
  pietra)", "Material - LVP - Happy Feet HF496", "Sub-Zero 36\" Designer Column").
- **Local extractor server is UP** on `http://127.0.0.1:7003/v1`, model
  `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit`. If down, restart with
  `scripts/mlx_servers.sh` (default flags; do NOT set MLX_START_CHAT). Confirm with
  `curl -s http://127.0.0.1:7003/v1/models`.
- DB is structurally clean (0 orphans/dupes; review passed). Reusable QA tool:
  `scripts/review_subbids_db.py`.

## Locked decisions (from prior session)

- **Hybrid classification**: cheap heuristic first pass (explicit `Material - ` rows;
  product-noun + unit SF/EA/LF; NO install/labor/demo tokens), then the local LLM only on
  the ambiguous remainder. **Drop bundled material+labor rows** — many vendors don't split
  material from labor; those line items do not qualify.
- **Mine existing `line_items`** — do NOT re-OCR or re-extract. Callouts are already captured.
- **Occurrence-level rows with provenance** (bid_id/vendor/project/date) so the materials DB
  carries the real cross-vendor price distribution — not deduped canonical products.
- **Separate DB** (user was explicit), e.g. `training-data/_derived/materials.db`.

## Trade scope (confirmed with user 2026-06-29)

- **IN:** tile, flooring material, countertops/stone, plumbing fixtures, cabinets/wardrobes
  (material portion), appliances, lighting/electrical fixtures, glass/mirror/shower
  enclosure, finish hardware.
- **OUT:** framing, drywall, demo, rough plumbing/electrical, HVAC, roofing/stucco, and
  **paint** (turnkey item — explicitly excluded by user; no paint material).

Scope is locked — proceed without re-asking. (Confirm only if the data surfaces a trade
that's genuinely ambiguous against this list.)

## Known issue that affects you

**Plumbing-fixture under-capture.** ~16 large multi-page fixture schedules (a TARGET trade)
have *incomplete* line items + partial totals. Root cause: the model under-captures on big
docs (confirmed NOT a token-limit issue — bumping max_tokens didn't help). Mining their
`line_items` still yields valid rows, just partial. If complete fixture capture matters,
those docs need a page-wise re-extraction pass — decide with the user whether to do that now
or accept partial coverage for v1.

## Optional cheap cleanups (mention to user; not blocking)

- ~30 `amount` values are dates (YYMMDD like 250808) from the filename parser — null them.
- 102 junk/numeric `trade` values from non-convention filenames (cosmetic).
- (`~` already stripped from `trade`; `superseded` flag retained.)

## Process

Use the superpowers workflow: `brainstorming` → `writing-plans` → `executing-plans` (TDD,
hermetic tests like the existing `tests/domain/test_subbids_db.py`). Keep the build resumable
and unit-test the heuristic classifier (it's the money/correctness path).

## Heuristic starter signal (from real data)

- KEEP: description matches `^material\b` or contains a product noun (tile/LVP/stone/quartz/
  fixture/faucet/appliance brand) AND a material unit (SF/LF/EA/ROLL/SLAB) AND no
  labor token (install/labor/demo/prep/freight/remove/haul).
- DROP: install/labor/bundled rows, and whole-bid lump sums.
- AMBIGUOUS → LLM adjudication.
Validate the heuristic against the tile example in the build doc (clean Material-/Install-
split) and the electrical example (all bundled → all dropped).
