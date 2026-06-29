# sub-bids.db Full-Corpus Build — Results (2026-06-26)

Built `training-data/_derived/sub-bids.db` over the full corpus with the
pdfplumber-first OCR stage. Ran detached (~24h wall), monitored on a 2h heartbeat.

## Stage tallies

- **OCR**: text=2404 / olmOCR-backup=426 / cached=99 / tail+errors=224 (15% backup rate)
- **Extract**: ok=2829 / skipped=323 (cached) / errors=1 (one oversized spec portfolio timed out at 300s)
- **Ingest**: enriched=2866 / no_sidecar=223 (non-PDF tail + source-failures)

## Final DB

| table | rows |
|---|---|
| bids (spine, 100%) | **3144** |
| extracted ok | **2861 (91% of corpus)** |
| line_items | **20007** |
| trade_allocations | **3529** |
| projects | 41 |

## Match quality (extracted total vs filename amount)

- **matched: 2037**
- mismatched (differs): 391
- uncomparable (NULL — spec sheets / filenames with no amount): 433
- **Honest match rate: 2037/2440 = 83.5%** (denominator = docs with a filename amount to
  check against; matches the muglia calibration). For transparency: 2037/2861 = 71% counts
  no-amount spec sheets; only **12** docs have a filename amount but no extracted total
  (true extraction-side misses), so the 433 NULLs are genuinely filename-side.

### Mismatch composition (391 differ) — provenance of the 303 nonzero
Traced each nonzero mismatch's extracted_total against (a) the source markdown and
(b) the sum of its line items:
- **149 (49%) — total appears verbatim in source** (legit doc total differing from filename:
  deposits, change orders, multi-option, or a wrong/lossy filename).
- **75 (25%) — not in source but equals sum(line_items)** (legit computed total for
  no-printed-grand-total estimates).
- **79 (26%) — neither in source nor = line-item sum → UNTRACEABLE, possible extraction
  error/fabrication.** That's ~2.6% of all extracted bids. NOT zero — a real quality tail.
  Worth a spot-check pass. (Note: the materials DB mines `line_items`, not the bid total,
  so it is largely insulated from this.)

## Known data-quality follow-ups (not blocking)

1. **Filename-truth parser puts dates/years in the `amount` spine column** for filenames
   that lack cents (e.g. `..._2024`, `..._250808`). Pollutes `amount` and deflates the
   match metric. `extracted_total` is the trustworthy field for those rows. Fix: detect
   year/date tokens in the amount fallback.
2. **No-printed-total estimates**: extractor sums line items; total may differ from filename.
   Captured as-is (out of original scope).
3. **`~` superseded marker** stripped from `trade` (328 rows) — `superseded` flag retains it.
4. **3 docs spine-only** from source issues: 2 corrupt/empty PDFs (hoyt countertops,
   tambakeras stone) + 1 oversized timeout (mishkin plumbing portfolio). Filename data retained.

## Full integrity review (2026-06-27)

Ran `scripts/review_subbids_db.py` + targeted spot-checks.

**Structure: clean.** 0 orphan line_items/trade_allocations, 0 bids with folder not in
projects, 0 duplicate doc_ids, 0 malformed bid_dates. Referential integrity is perfect.

**Negatives are legitimate, not malformed** (verified):
- 2 negative `extracted_total` = deductive change orders (`electrical_inline_co6 rev`,
  `accent_remove_from_scope -3,600.00`). Correct.
- 35 negative line `total` / 33 negative `unit_price` = real discounts/deducts
  ("Subcontracting Partner Discount", "Deduct $7,058", "Add CO6 deductive CO"). Correct.

**Minor value-quality tail (cosmetic / known):**
- `amount` contaminated by dates/years: ~107 flagged, but most are real large $ (e.g.
  120,018). Only the YYMMDD-pattern ones (250808, 250731, 241202 …) are true junk (~30).
  Filename-parser artifact; `extracted_total` is the reliable field. Cleanup: null the
  YYMMDD ones.
- 102 numeric/short junk trades ('3d', '7 powder', 'x') from non-convention filenames (3%).
- 650 line_items with NULL total (qty/spec rows); 171 with qty×price≠total (0.85%, mostly
  lump-sum/rounding). Low impact.

**The "untraceable totals" — investigated:** the full-corpus count is **53** (my earlier
30-sample extrapolation of "79" was high). Of those: 2 my whole-$ check missed, 14 are
line-sum+tax (legit), and **37 are genuine concern (1.3% of extracted)**.
- Concentrated: **16 plumbing (fixtures), 4 insulation**, rest scattered. 26/37 are large
  source docs (>6k chars).
- **Root cause is NOT token truncation.** Re-extracting a 25k-char fixture schedule with
  max_tokens 4096→8192→16384 still `finish=stop`'d with a *partial, unstable* total
  (10,552 → 14,250) and fewer line items. The model **under-captures on large multi-page
  fixture / multi-option insulation docs** — grabs a subset of items, not the full order.
  It's a model limitation, not a config one; bumping tokens won't fix it.
- **Impact on materials DB:** plumbing fixtures are a target trade, and ~16 large fixture
  schedules have *incomplete* line items + partial totals. Mining `line_items` still yields
  valid (if partial) rows; complete fixture capture on these would need page-wise
  re-extraction + aggregation. Flag, not blocker.

**Verdict:** DB is structurally sound and safe to use. No fabrication pattern — the
questionable totals are characterizable under-capture on a known doc class (~1.3%).

## Notes
- Extractor server (port 7003) left running — the next phase (materials DB) needs it.
- `caffeinate` was tied to the build PID; auto-released on completion.
- Sidecars cached under `_derived/subbid_md` + `_derived/subbid_json` — re-running any
  stage is a no-op (resumable); the 3 failed docs can be re-run with a higher timeout.
