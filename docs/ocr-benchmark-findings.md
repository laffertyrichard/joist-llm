# OCR Benchmark Findings — Local VLMs vs LlamaParse (vision stage)

**Date:** 2026-06-05
**Suite:** `benchmarks/run_ocr_mlx.py` (OCR-suite), spec/plan in `docs/superpowers/`
**Goal:** Can a local vision model replace LlamaParse v2 for parsing the RAG corpus
(kill per-page cloud spend + the client-doc privacy leak)?

## TL;DR

**olmOCR-7B is the pick.** It matches the other specialist on the silver benchmark,
is the only model that's **robust on hard/hand-drawn docs**, and **beats LlamaParse
against verified ground truth on 3 of 4 hard docs**. dots.ocr looked equal on the
silver benchmark but **silently returns empty output on non-standard docs** — a
failure the silver proxy hid entirely. Kimi-VL (a general "thinking" VLM) is the
wrong tool: it rambles and hallucinates.

## Setup

- **Models:** Kimi-VL-A3B-Thinking-2506-6bit (general VLM baseline), dots.ocr-8bit
  (3B doc-OCR specialist), olmOCR-7B-0725-8bit (PDF→text specialist). All via mlx-vlm.
- **Eval set:** recomputed from the corpus — 468 OCR-hard docs (pypdf-empty but
  LlamaParse-filled), 2,171 text-layer, 63 unreadable. Ran a folder-balanced 30
  OCR-hard + 60 sample subset per model.
- **Metric:** fact-agreement F1 (numbers/dates/codes/words overlap), robust to
  formatting churn; `num_F1` over numeric/code facts only. Page-capped docs scored
  against the proportional first-N-pages of the reference.
- **Two reference frames:** (1) **silver** = LlamaParse output (proxy: "matches the
  cloud parser"); (2) **gold** = a small human-verified truth set (the real question:
  "matches reality / beats the cloud parser").

## Result 1 — Silver leaderboard (proxy: agreement with LlamaParse)

Combined ocr_hard + sample (~86 docs/model), mean F1 by folder:

| folder | Kimi-VL | dots.ocr | olmOCR |
|---|---|---|---|
| arch_admin (drawings) | 0.496 | 0.726 | 0.728 |
| bid_docs | 0.366 | 0.520 | 0.543 |
| contract_proposal | 0.596 | 0.743 | 0.737 |
| **mean F1** | 0.486 | 0.665 | **0.671** |
| **mean num_F1** | 0.447 | 0.605 | **0.638** |

On the clean apples-to-apples subset (68 non-page-capped docs): Kimi 0.494, dots.ocr
0.661, olmOCR 0.674. Both specialists beat Kimi head-to-head on ~75% of docs.

**Read:** both specialists crush the general VLM; dots.ocr and olmOCR look ~tied.
Kimi's collapse (esp. on drawings) is because it's a *thinking* model that emits
descriptions/reasoning instead of terse transcription — the wrong behavior for OCR.

## Result 2 — Gold calibration (vs human-verified truth) — the decisive flip

4 hand-verified docs (hand-drawn sketch, product spec, scanned notes, tile diagram),
each corrected to the *literally printed text* (LlamaParse's image-descriptions
stripped). F1 vs that truth:

| doc | LlamaParse | Kimi | dots.ocr | olmOCR |
|---|---|---|---|---|
| kegworks (hand-drawn) | 0.696 | 0.182 | **0.000** | **1.000** |
| hood_liner (product spec) | 1.000 | 0.581 | **0.000** | **1.000** |
| notes (scanned + handwriting) | 0.708 | 0.222 | 0.450 | 0.792 |
| tile area (diagram) | 0.462 | 0.188 | **0.000** | 0.600 |
| **mean** | **0.716** | 0.293 | **0.113** | **0.848** |

**olmOCR beats LlamaParse on 3/4 docs and overall (0.848 vs 0.716).** This is the
headline: on the OCR-hard docs that matter, a local model is **more accurate than the
cloud parser** against ground truth.

## Result 3 — dots.ocr's hidden failure mode

dots.ocr's transcripts on the 4 gold docs were **0c, 0c, 173c, 3c** ("FAM"). It
**returns empty on hand-drawn/non-standard docs** — and even on a standard Thermador
product-spec page. Its strong silver-benchmark score came entirely from standard docs;
it silently produces nothing on the messy ones. A production deployment of dots.ocr
would need empty-output detection + fallback.

**Caveat (fairness to dots.ocr):** dots.ocr ships with a specific prompt/chat
template; we drove it through the generic mlx-vlm worker with our `ocr_extract.txt`
prompt. The empty outputs may be partly a prompt/template mismatch rather than pure
model incapacity. Worth a retest with its native prompt before fully writing it off —
but *as integrated*, it is brittle, and olmOCR needed no such special-casing.

Kimi-VL, separately, **hallucinated** structure (invented a "Left Axis V1–V5" table on
the kegworks sketch) — worse than empty.

## Why the gold calibration mattered

The silver benchmark ranked dots.ocr ≈ olmOCR. Scoring against silver rewards
*agreeing with LlamaParse*, which masked (a) dots.ocr's empty-output brittleness and
(b) the fact that olmOCR is actually *more correct than LlamaParse* on hard docs.
Only ~4 verified-truth docs were needed to surface both. This validates the spec's
core decision to treat silver as a proxy and anchor it with human gold.

## Recommendation

**Adopt olmOCR-7B-0725-8bit** as the local LlamaParse replacement:
- Tied-best on the silver benchmark, best on num_F1.
- Robust on hard/hand-drawn/handwritten docs (never empty); beats LlamaParse vs truth.
- 9.5 GB, fits the 64 GB budget comfortably alongside the chat/coding stack.

Keep **dots.ocr** as a possible fast (3B) path for *standard* docs only, pending a
retest with its native prompt + an empty-output guard. Drop **Kimi-VL** for OCR.

## Caveats & limitations

- **Resolution wall (tiling not built).** Dense large-format sheets (e.g. a reflected
  ceiling plan, `006-A6`) defeat *every* parser — cloud and local — at page-scale
  rendering; all return only the title block. Reading these needs high-DPI **tiling**
  (render the page in tiles, OCR each), the spec's deferred enhancement. Excluded from
  calibration as non-discriminating.
- **Small gold set (n≈5).** The calibration is directionally strong but should be
  widened before a production cutover. Transcripts are now saved per run, so re-scoring
  against new gold is free (no re-inference).
- **LlamaParse describes images.** On image-heavy docs LlamaParse emits prose
  descriptions ("Architectural floor plan diagram showing…") plus the real tokens —
  the same verbosity that sinks Kimi. Pure-transcription locals diverge from that
  silver, which is *correct* behavior the silver metric under-credits.

## Next steps

1. Widen the gold set (10–20 more verified hard docs) to firm up the olmOCR-beats-
   LlamaParse result beyond n=4.
2. Retest dots.ocr with its native prompt + empty-output fallback; if fixed, it's a
   faster option for standard docs.
3. Build the high-DPI tiling pass for large-format sheets, then re-run on `006-A6`-
   class docs.
4. Pilot olmOCR as the `--reparse-empty` parser in `scripts/parse_documents.py`,
   spot-checking against LlamaParse on a held-out batch.
