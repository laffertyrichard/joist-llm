# Local Bid-Extraction Cascade vs Haiku — Findings

**Date:** 2026-06-05
**Spec:** `docs/superpowers/specs/2026-06-05-local-bid-extraction-cascade-design.md`
**Suite:** `benchmarks/run_bid_extract.py` + `benchmarks/bid_extract_*.py`
**Goal:** Can a local-first cascade replace the construction suite's cloud Haiku bid-field
extraction, and at what **cloud-call rate** (the cost the cascade still pays)?

## Verdict

**Promising, with one caveat that bounds the claim: this benchmark proves
trade+amount recall, not full rich-schema parity with Haiku.** Read the two scopes
separately.

**Scope 1 — objective fields (trade, amount, date).** A local cascade reproduces these at
**14–15 of 15** with **1/15 escalating to the cloud**. *But `trade` and `total_amount`
are themselves the filename-encoded ground truth* — `trade` is the filename's first token,
`total_amount` its dollar figure — so this measures whether the local model read the
document **consistently with facts we already have from the filename**, not whether it
beats Haiku on the fields that need a model.

**Scope 2 — the rich fields that justify an LLM (line_items, inclusions, exclusions,
scope_summary, payment_terms).** These were scored as **agreement vs the cloud oracle**
(no independent truth) and the result is **mixed**: structured fields reproduce well
(big-model line_items F1 **0.86**, exclusions **0.79**), free-text/judgment fields diverge
(inclusions **0.34–0.42**, scope_summary **0.39–0.44** — partly genuine divergence, partly
the inherent low token-overlap of two valid paraphrases). See "Rich-field agreement"
below. **A production cutover should not be declared on this sample**: the structured core
looks sufficient, but rich-field parity is only partially demonstrated and the free-text
fields need human eval or a better metric.

**Two hard dependencies behind the cost number:**
- **n = 15, so "1/15" is one document (`drywall`), not a stable 6.7% rate** — the
  confidence interval is wide. Treat the cloud-call rate as "≈1 in 15 on this sample,"
  not a precise percentage.
- **The cost win depends entirely on the filename carrying the amount.** The integrity
  gate alone *never escalates* (it passes well-formed-but-wrong output — Cascade A below
  resolves all 15 locally at 67%). The **only** working escalation trigger was crossing
  the extracted total against the filename amount. A bid that arrives without a parseable
  filename amount (the suite's `filename_parser` has a silent-fallthrough path for that)
  has **no escalation signal** and the cascade falls back to ~67%. The "100%" is also mildly
  circular: escalate-until-amount-matches *guarantees* amount-correctness on locally-resolved
  docs, so it reduces to "the big model got the trade right whenever the amount matched, and
  the cloud cleaned up the one mismatch."

**What is solid and in-scope:**
- **olmOCR materially beats pdfplumber as the extractor's input** — the fast model goes
  from **10/15 → 13/15** on trade+amount just by swapping pdfplumber text for olmOCR
  markdown, and its line_items agreement is higher too. Even on these (digital) PDFs, OCR
  is not just a scanned-doc backup; it lifts extraction quality. (+20 pts; genuine result.)
- **Both local models are reliable generators:** 15/15 valid JSON, **zero**
  looping/truncation/corruption. The dense Qwen3-32B is a *thinking* model and must be run
  with thinking disabled, or it burns the token budget before emitting JSON.

The cloud reference + last-resort tier was served **free, in-session** by the Claude Code
agent (no API key). The oracle is Opus-class — a strong reference / strong-escalation
stand-in — which is also why rich-field "agreement" understates local quality where the
oracle simply extracted *more*.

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

### Rich-field agreement vs the cloud oracle (the fields that need an LLM)

Scored with `run_bid_extract.py --agreement <run> <oracle>` over the saved `parsed`
outputs (no model re-runs). Lists use set-F1 on normalized tokens; scalars use token-set
similarity; booleans are exact matches over 15 docs. **This is agreement with a strong
reference, not correctness** — low free-text scores reflect paraphrase divergence and the
oracle often extracting *more*, not necessarily local error.

| field | fast+olmOCR | big+olmOCR |
|---|---|---|
| line_items (F1) | 0.724 | **0.858** |
| exclusions (F1) | 0.638 | **0.789** |
| inclusions (F1) | 0.419 | 0.337 |
| vendor_name (sim) | 0.667 | 0.600 |
| scope_summary (sim) | 0.436 | 0.388 |
| includes_materials (exact) | 13/15 | 12/15 |
| includes_labor (exact) | 11/15 | 11/15 |

**Reading:** the big model reproduces the *structured* rich fields well (line_items 0.86,
exclusions 0.79) — these are the ones that make downstream bid records useful. The
*free-text* fields (inclusions, scope_summary) diverge for both models; that is the
genuine open question for a Haiku cutover and is not resolved by this sample.

### Cascade configurations (cloud-call rate = the cost)

The accuracy column below is **trade+amount `critical_pass`** (Scope 1). It does **not**
reflect rich-field parity (the table above). "1 doc" = 1/15; treat the rate as
sample-level, not a precise percentage.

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

*Framing: the numbers below are trade+amount recall (Scope 1) with a filename-amount
escalation trigger. They justify a **pilot**, not an unconditional cutover — rich-field
parity (esp. free-text inclusions/scope) is still unmeasured, and the cost depends on
filenames carrying the amount.*

1. **Pilot `Qwen3-32B (no-think) on olmOCR text` as the default extractor**, gated by a
   **filename-amount cross-check** that escalates mismatches to the cloud (Sonnet in
   production). On this sample it resolved trade+amount correctly on all 15 with **1 doc
   (`drywall`) escalating to the cloud** — i.e. ~1-in-15 cloud cost on n=15, CI wide.
   Pair the pilot with a **rich-field human eval** (line items, inclusions, exclusions on
   real bids) before trusting it to populate the Bid-Manager record unattended.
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

1. **Measure rich-field correctness, not just agreement.** The fields that justify an LLM
   (line_items, inclusions, exclusions, scope, payment_terms) are only scored here as
   agreement-vs-oracle. Build a small hand-verified gold for those fields on ~10 docs and
   score both local and cloud against it — that is the number a Haiku cutover actually
   needs, and it is the one this study leaves open (free-text inclusions/scope especially).
2. **Add a trade-confidence escalation signal** — amount-cross-check catches amount errors
   but not trade misclassifications (`ceiling`). A low trade-confidence or a trade↔scope
   consistency check would close the fast-tier gap. Note also the cascade has **no
   escalation signal when a filename lacks a parseable amount** — design a fallback trigger
   (e.g. self-consistency across two local samples) for that case.
3. **Report the suite's latent `ensure_trade_allocations` crash upstream.** It does
   `a.get("amount", 0)`, which returns `None` (not the default) when a model emits
   `"amount": null`, then crashes the sort/sum. Local models trigger it; Haiku could too.
   Our copy guards both spots with `or 0` (documented divergence in
   `benchmarks/bid_extract_prompt.py`). Recommend the same one-line fix in
   `shared-libraries/utilities/llm_extraction.py`.
4. **Widen the sample** beyond 15 and include scanned/handwritten bids (this corpus is
   almost all digital PDFs, so the olmOCR-rescue Tier-1 rarely fired). The olmOCR-vs-text
   gap should widen further on scanned docs.
5. **Tune the big-model latency** (56 s/doc median 41 s) — quantization/batching, or reserve
   it only for amount-mismatch escalations so the common case stays on the fast model.
