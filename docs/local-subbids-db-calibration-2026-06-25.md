# sub-bids.db Calibration — muglia (2026-06-25)

Single-project calibration run gating the full-corpus build. Command:

```bash
python scripts/build_subbids_db.py --calibrate --project muglia \
  --base-url http://127.0.0.1:7003/v1 \
  --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit
```

OCR model: `mlx-community/olmOCR-7B-0725-8bit` (in-process, per-page subprocess).
Extractor: `Qwen3-30B-A3B-Instruct-2507-4bit` on local MLX server (port 7003).

## Results

| Metric | Value |
|---|---|
| bids (spine, free) | 99 (100%) |
| extracted ok | 96 / 99 |
| not extracted | 3 — non-PDF tail (2 png, 1 docx); spine-only by design |
| **total matches filename (±$0.01)** | **74 / 96 = 77%** |
| line items loaded | 484 |
| OCR hard errors | 0 |
| Extract hard errors | 0 |

## Timing (the gating constraint)

| Stage | Wall time | Per doc |
|---|---|---|
| OCR (96 PDFs) | 140.3 min | ~88 s/doc |
| Extract (96 docs) | ~22 min | ~14 s/doc |
| **Total** | **161.9 min** | **98 s/doc** |

**Full-corpus extrapolation: 3144 bids × 98s ≈ 80–90 hours** (rough: muglia
pages-per-doc may not equal corpus average; count includes non-PDFs that skip OCR).

OCR dominates (88 of 98 s/doc). Root cause: `run_vision_mlx.run_one` launches a
fresh `_mlx_vlm_worker.py` subprocess **per page**, cold-loading the 7B olmOCR
weights every time (deliberate — the subprocess isolates per-page hang/OOM).
Extract is cheap because it reuses a warm HTTP server.

## Mismatch analysis (the 22 non-matches)

77% is the real exact-match number. The 22 misses break down as:

- **~2 where extract is right, filename is lossy/different**: `~countertops_island_accent`
  27921.8**7** vs filename's truncated `27921.8`; `hvac_meridian_3436` extracted
  4850 (verified the true doc Total) vs filename `2,425.00`, which is the **50% deposit
  / Amount Paid** — some filename "amounts" are deposits, not bid totals.
- **~6–8 no-printed-grand-total / multi-option estimates**: Envision tile/flooring
  and `glass_gcs` (smoked-shower *option* 5440 vs base 8025). The PDF prints line items
  but no summary total, so the extractor returns a subtotal or the wrong option. This
  is the pipeline's real current weakness.
- **~10 genuine extraction errors, several large**: `cabinets_closets_vip` off **$10k**
  (31042 vs 41016), `flooring_tile_envision` off **$11k** (24600 vs 35858),
  `paint` $1k, `master_shower` $750, plus digit slips. These are real value misses —
  an $11k miss is not "effectively a match."
- **2 hard zeros**: `drywall_saguaro` (45k-char doc, no total returned);
  `drywall_sundance` — filename token `6239` is an estimate #, not an amount (spine
  parse artifact, not extract).
- **Change-order semantics**: `~cabinets_ph_co1` 51805 (cumulative) vs 5990.89 (CO delta).

So: 77% exact; a minority of misses are filename-side (deposit/lossy), a cluster are
no-printed-total estimates the pipeline can't yet handle, and ~10 are genuine errors
including a few $1k–$11k. A fine v1, with a known weak spot (estimate-style docs).

## Correctness spot-checks (beyond the total scalar)

- **No sidecar/doc_id misalignment**: `hvac_3436`'s extracted 4850 is genuinely in
  its own markdown (Subtotal/Total 4850 = 4000 ductwork + 850 fans). Keying is sound.
- **Line items are accurate, not just present**: Ferguson B615613 extracted 3 items
  (3210 / 91 / 0) with correct total 3652.80 — matches the markdown. 484 rows are
  real content, not noise.

## OCR cost investigation (2026-06-25, post-calibration)

Measured cold-load vs warm-inference for olmOCR, and probed pdfplumber:

| Path | Cost | Notes |
|---|---|---|
| olmOCR cold load | **5.2s** | the ONLY thing a warm server removes |
| olmOCR warm inference | **~49s/page** (one dense page 162s) | the real cost — not removable |
| **Warm-server speedup** | **1.1x — dead end** | inference dominates, not loading |
| **pdfplumber text** | **~0.1s/doc** | digital PDFs; filename amount present in text |

**The bottleneck is per-page vision inference, not model loading** — a warm olmOCR
server is NOT worth building (~11% off 86h). The real lever: these are
software-generated PDFs with embedded text. pdfplumber extracts them in ~0.1s with
the amount intact; olmOCR was spending ~49s/page re-transcribing already-extractable
text. olmOCR is only needed for genuinely scanned/image pages.

**Existing helper to reuse:** `benchmarks/bid_extract_text.py::extract_pdfplumber_text`
already returns `{text, needs_ocr_backup}` with a <50-char/page thin-text trigger.
Wiring `stage_ocr` to pdfplumber-first + olmOCR-fallback is an ~8-line change reusing
validated code. Expected: most docs ~instant, only scanned docs pay olmOCR → full
corpus from ~86h to (estimated) a few hours. To be re-measured on muglia.

## Re-calibration with pdfplumber-first (muglia, same 99 docs)

After wiring `stage_ocr` to pdfplumber-first + olmOCR-backup:

| Metric | olmOCR-only | **pdfplumber-first** |
|---|---|---|
| OCR stage wall | 140 min | **~11 min** |
| Total (OCR+extract+ingest) | 162 min | **31 min** |
| OCR path split | 96 olmOCR | **89 text / 7 olmOCR backup** |
| total matches filename | 74/96 (77%) | **79/96 (82%)** |
| line items loaded | 484 | **576** |

**Quality went UP, not down**: pdfplumber text carries no OCR digit-slips, so more
totals match and more line items parse. Only 7/96 docs (genuinely scanned/image)
needed olmOCR. The bottleneck is now the **extract LLM** (~14s/doc), not OCR.

**Full-corpus re-estimate: ~19s/doc × 3144 ≈ 17 hours** (down from ~86h; rough —
olmOCR-backup rate varies by project, and the non-PDF tail skips extract). Resumable
in chunks. If 17h is still too long, the next lever is the extract stage
(concurrency against the MLX server, or a smaller extractor), not OCR.

## Go / No-Go levers for the full corpus

1. **Run as-is, resumable** — ~86h (~3.5 days continuous). `--stage ocr` then
   `--stage extract` skip cached sidecars, so it survives kills and runs in chunks.
2. **Warm olmOCR server** (biggest lever, but UNVERIFIED payoff) — serve olmOCR over
   HTTP instead of per-page cold subprocess loads. A warm server removes the *model
   load* but NOT the per-page vision *inference*. If load is most of the 88s, this
   approaches ~10–15h; if real inference dominates, multi-page docs stay 40–50s/doc →
   ~30–50h. Needs a 5-min load-vs-inference timing test to know which, before building.
   Also requires new code and abandons the per-page hang/OOM isolation guard.
3. **Scope down** — OCR+extract only current (non-`~`) PDFs, or only chosen trades;
   spine already gives trade/vendor/amount/date for 100% free. Cuts the doc count
   that pays the 86h.

Recommendation pending user decision. Spine is committed and free; OCR is the cost.
