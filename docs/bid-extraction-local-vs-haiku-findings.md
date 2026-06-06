# Local Bid-Extraction Cascade vs Haiku — Findings

**Date:** 2026-06-05
**Spec:** `docs/superpowers/specs/2026-06-05-local-bid-extraction-cascade-design.md`
**Suite:** `benchmarks/run_bid_extract.py` + `benchmarks/bid_extract_*.py`
**Goal:** Can a local-first cascade replace the construction suite's cloud Haiku bid-field
extraction, and at what **cloud-call rate** (the cost the cascade still pays)?

## Verdict

**Yes — a local cascade extracts ~93–100% of bids correctly with a ~6.7% cloud-call
rate** (≈1 in 15 bids still needs the cloud). Over the seeded 15-doc Dickmann sub_bids
sample:

- **Best accuracy:** `Qwen3-32B (no-think) on olmOCR text` as the default, with a
  filename-amount cross-check escalating misses to the cloud → **100% accuracy, 6.7%
  cloud-call rate**, ~56 s/doc.
- **Best for interactive latency:** `Qwen3-30B-A3B-Instruct-2507 on olmOCR text` primary →
  big model → cloud (amount-aware) → **93% accuracy, 6.7% cloud-call rate**, ~12 s/doc.
- **olmOCR materially beats pdfplumber as the extractor's input** — the fast model goes
  from **10/15 → 13/15** correct just by swapping pdfplumber text for olmOCR markdown,
  even though 14/15 of these are digital PDFs. OCR is not just a scanned-doc backup; it
  lifts extraction quality across the board.
- **Both local models are reliable generators:** 15/15 valid JSON, **zero**
  looping/truncation/corruption. (The dense Qwen3-32B is a *thinking* model and must be
  run with thinking disabled, or it burns the token budget before emitting JSON.)

The cloud reference + last-resort tier was served **free, in-session** by the Claude Code
agent (no API key) — see the spec's "in-session cloud oracle." The oracle is Opus-class,
so it is a strong reference / strong-escalation stand-in; the headline cloud-call rate is
unaffected by this (it is driven by *local* gate/escalation behavior, not by which cloud
model serves the residual).

## Setup

- **Sample:** the same seeded 15-doc Dickmann sub_bids draw as the OCR study
  (`benchmarks/results/ocr-md-20260605-151127`), one document per trade.
- **Inputs (two, per doc):** `pdfplumber` text (Tier-0 "traditional";
  `benchmarks/results/pdfplumber-text-151127`) and `olmOCR` markdown (reused from the OCR
  run — no re-OCR). 14/15 docs had a usable pdfplumber text layer; only the 71-page
  appliance spec sheet flagged thin pages (`needs_ocr_backup`).
- **Models (sequential — 64 GB/61 GB OOM ceiling, one resident at a time):** fast =
  `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit` (MoE, ~16 GB); big =
  `mlx-community/Qwen3-32B-4bit` (dense, ~17 GB, run `--no-think`); cloud = in-session
  oracle. All use the **exact** suite extraction contract (system prompt + few-shot +
  T&C-strip + JSON parse + `ensure_trade_allocations`), copied verbatim, so this measures
  the real Haiku-replacement question.
- **Scoring:** objective fields (`total_amount`, `trade`, `bid_date`) vs the
  filename-encoded ground truth; `trade` via a curated token→vocab normalization map
  (the model normalizes to the 22-slug vocab; the filename token is raw). `critical_pass`
  = correct `trade` **and** `total_amount` (trade-only where the filename carries no amount).

## Results

### Standalone accuracy (the input/model ablation)

| Tier input → model | critical_pass (of 15) | JSON valid | gate-pass | latency (mean / median / max) |
|---|---|---|---|---|
| pdfplumber → fast (A3B-2507) | **10/15** (67%) | 15/15 | 15/15 | 17 / 9 / 75 s |
| olmOCR → fast (A3B-2507) | **13/15** (87%) | 15/15 | 14/15 | 12 / 7 / 47 s |
| olmOCR → big (Qwen3-32B, no-think) | **14/15** (93%) | 15/15 | 15/15 | 56 / 41 / 158 s |
| olmOCR → cloud oracle | 15/15 (100%) | 15/15 | 14/15 | — |

**Reading:** better OCR input is worth **+3 docs** to the fast model (pdfplumber 10 →
olmOCR 13); a bigger model is worth **+1** more (→14). The cloud nails the last one
(`drywall`). No model looped, truncated, or leaked corruption.

### Cascade configurations (cloud-call rate = the cost)

| Cascade | cloud-call rate | accuracy | where docs resolve |
|---|---|---|---|
| A — integrity gate only (fast→big→cloud) | **0%** | 67% | all 15 at Tier 0 |
| B — integrity + filename-amount check (fast-pdf→big→cloud) | 6.7% | 73% | 14 @T0, 1 @cloud |
| C — integrity + amount check, **olmOCR input** (fast→big→cloud) | **6.7%** | **93%** | 13 @fast, 1 @big, 1 @cloud |
| **Big+olmOCR default + amount check → cloud** | **6.7%** | **100%** | 14 @big, 1 @cloud |

**The integrity gate alone never escalates** (cascade A): the fast model emits *valid,
reconciling* JSON on all 15 docs even when the answer is wrong, so an integrity-only gate
resolves everything at Tier 0 at 67% accuracy — the "gate-passes-but-wrong" silent
failure. The load-bearing escalation trigger is the **filename-amount cross-check** (these
bids are named with their dollar amount, which the suite's `filename_parser` already
extracts): when the extracted total disagrees with the filename amount, escalate. That
single signal turns a silent-67% into a 93–100% cascade at ~6.7% cloud cost.

### The residual failures

- **`drywall`** — the one genuinely hard doc: the PDF has **no explicit grand total**
  (drywall $13,589 is itemized; insulation add-ons are priced separately). Every local
  tier sums it differently; only the cloud (and the filename) resolve $13,589. It escalates
  to cloud in every sensible cascade. This is a document-truth problem, not a model defect.
- **`ceiling`** (fast tier only) — a **trade misclassification**: the fast model tagged the
  metal-fascia bid `windows_doors`. The amount was right, so the amount-cross-check passed
  it through → resolved-but-incorrect at Tier 0. Amount-checking cannot catch trade errors;
  the big model classifies it correctly. This is why the fast-primary cascade (C) lands at
  93% while big-default lands at 100%.

## Recommendation

1. **Replace Haiku with `Qwen3-32B (no-think) on olmOCR text` as the default extractor**,
   gated by a **filename-amount cross-check** that escalates mismatches to the cloud
   (Sonnet in production). On this sample that is **100% accuracy at a 6.7% cloud-call
   rate** — ~93% of bids extracted fully locally at $0, with the cloud reserved for the
   genuinely-ambiguous (`drywall`-class) docs.
2. **If interactive latency matters** (the upload path has a user waiting), use
   `Qwen3-30B-A3B-2507 on olmOCR` as the fast primary (~12 s/doc, 87% standalone) →
   escalate amount-mismatches to the big model → cloud. ~93% accuracy, 6.7% cloud, and
   far faster for the common case. The one residual (a trade error) argues for a
   **trade-confidence escalation signal** in addition to the amount check.
3. **Use olmOCR as the extractor's text source, not just a scanned-doc fallback** — it is
   worth +20 points to the fast model here. Keep pdfplumber as the cheap first read and
   olmOCR as the escalation/quality input (the suite's `<50`-char trigger still decides
   when traditional text is too thin to trust at all).
4. **Disable thinking for any dense Qwen3 extractor** (`enable_thinking=False`). The
   thinking variant spends its budget reasoning and never emits JSON under a 4 k-token cap.

### Wiring seam (the follow-up, per spec)

Two backend swaps, no schema change: in `TextExtractor._extract_from_pdf` make olmOCR the
escalation text source (host-side sidecar — olmOCR/MLX can't run in the Linux container);
in `BidExtractionService.extract_from_text` swap the `ClaudeClient` backend for a
local-MLX client with the same async `send_message`, keeping the prompt, the integrity
gate, the **filename-amount cross-check**, and Sonnet as the last resort.

## Follow-ups

1. **Add a trade-confidence escalation signal** — amount-cross-check catches amount errors
   but not trade misclassifications (`ceiling`). A low trade-confidence or a trade↔scope
   consistency check would close the fast-tier gap to ~100%.
2. **Report the suite's latent `ensure_trade_allocations` crash upstream.** It does
   `a.get("amount", 0)`, which returns `None` (not the default) when a model emits
   `"amount": null`, then crashes the sort/sum. Local models trigger it; Haiku could too.
   Our copy guards both spots with `or 0` (documented divergence in
   `benchmarks/bid_extract_prompt.py`). Recommend the same one-line fix in
   `shared-libraries/utilities/llm_extraction.py`.
3. **Widen the sample** beyond 15 and include scanned/handwritten bids (this corpus is
   almost all digital PDFs, so the olmOCR-rescue Tier-1 rarely fired). The olmOCR-vs-text
   gap should widen further on scanned docs.
4. **Tune the big-model latency** (56 s/doc median 41 s) — quantization/batching, or reserve
   it only for amount-mismatch escalations so the common case stays on the fast model.
