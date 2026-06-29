# NEXT (post sub-bids.db build): Finish-Materials DB — seed

**Status:** queued. Do NOT start until the full-corpus sub-bids.db build completes
(`DONE_ALL_STAGES` in scratchpad_fullrun.log). Requirements not yet finalized —
brainstorm/align before writing the implementation plan.

## Goal (user, 2026-06-25)

Build a **separate DB containing only pure finish-MATERIAL line items** mined from
sub-bids.db — e.g. plumbing fixtures, flooring material, tile, countertops. Purpose:
pull real materials + product callouts into our **soft bids** (material cost priors).

## Hard constraints

- **Finish materials ONLY.** Not finish labor. Not rough/structural.
- **Exclude bundled material+labor line items.** Many vendors don't split material
  from labor (e.g. "TILE INSTALL" = both) — those line items do NOT qualify. Only
  keep line items that are unambiguously material-only.
- Separate DB, not a table bolted onto sub-bids.db (user said "separate db").

## Key technical crux (to resolve in discussion)

sub-bids.db `line_items` has {description, quantity, unit, unit_price, total, trade}
but **no per-line material/labor flag** (the `includes_materials`/`includes_labor`
flags live at the BID level, not line-item level). So classifying a single line item
as pure-material requires one of:
- (a) **heuristic** on description/unit/keywords (free, fast, fuzzy) — e.g. rows with
  product nouns + unit SF/EA/LF and no "install/labor/demo" tokens; or the explicit
  "MATERIAL - <x>" rows we saw in Envision estimates.
- (b) **LLM classification pass** over line_items (better recall on bundled cases,
  costs compute).
- (c) re-extract with a per-line material/labor field.

Note: product callouts ARE already in the captured descriptions (e.g. "EM Stone
Project - Porcelain - White minimal", "Panasonic Whisper Fan FV-0510VS1"), so mining
existing line_items is viable — no re-OCR needed.

## Decisions (2026-06-25)

1. **Classification: HYBRID** — heuristic first pass (explicit "MATERIAL -" rows,
   product noun + unit SF/EA/LF, no install/labor/demo tokens), LLM only on the
   ambiguous remainder. Drops bundled material+labor rows.
2. **Source: mine existing `line_items`** — no re-OCR/re-extract; callouts already
   captured in descriptions.
3. **Granularity: occurrence-level with provenance** (bid/vendor/project/date) so the
   materials DB carries the real cross-vendor price distribution, not deduped canon.

## Trade scope (confirmed 2026-06-29)

4. **IN:** tile, flooring (material), countertops/stone, plumbing fixtures, cabinets/
   wardrobes (material portion), appliances, lighting/electrical fixtures, glass/mirror/
   shower enclosure, finish hardware.
   **OUT:** framing, drywall, demo, rough plumbing/electrical, HVAC, roofing/stucco, and
   **paint** (turnkey item — user excluded; no paint material).

## Still open (detail, defer to plan)

5. Handling of "MATERIAL PROVIDED BY <vendor>" annotation rows with no price (drop —
   no usable cost) vs keep as a callout-without-price.
