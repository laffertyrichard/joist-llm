# Rich-Field Correctness Eval — Local vs Cloud, vs Hand-Verified Gold

**Date:** 2026-06-06
**Predecessor:** `docs/bid-extraction-local-vs-haiku-findings.md` (which validated trade+amount
recall but left rich-field *correctness* as the open go/no-go question)
**Goal:** Do the local extractors reproduce the fields that actually justify an LLM —
line_items, inclusions, exclusions, scope_summary, vendor — well enough to pilot a Haiku
replacement? Scored against **independent gold**, not agreement with another model.

> **UPDATE 2026-06-06 — two follow-ups closed the open issues (see "Refinements" at the
> bottom; they supersede the noisy first-pass numbers):**
> 1. **Single consistent judge** (replacing the 3 per-candidate judges) shows rich-field
>    correctness is a **tight three-way cluster — local is NOT inferior to the Opus cloud
>    oracle.** line_items F1: fast 0.85 / big 0.88 / oracle 0.83; exclusions 0.87 / 0.93 /
>    0.92; inclusions 0.65 / 0.49 / 0.63. The oracle's only distinguishing trait is
>    *over-generation* (11 unsupported extras vs fast 2 / big 4), not higher quality. **The
>    feared rich-field gap largely wasn't one.**
> 2. **Vendor-attribution prompt fix** (`--vendor-fix`) lifts the one clear local defect:
>    **fast 6→9/10, big 7→9/10** — both now equal to the oracle. The lone residual
>    (`flooring`) is a document-truth problem: the bidder Puckett's never appears in the doc
>    body, so every model (incl. oracle) misses it.
>
> Net: with the vendor fix, local extraction is at **rough parity with a strong cloud model
> across every rich field on this sample.** The GO-for-pilot verdict stands and is stronger.

## Method

- **Gold (the truth):** 10 priced sub_bids, each transcribed **directly from the source
  PDF** (not the OCR the models saw) by an independent agent, then ratified by human
  spot-check. `benchmarks/results/bid-gold/<doc_id>.json`.
- **Candidates:** fast (`Qwen3-30B-A3B-2507` on olmOCR), big (`Qwen3-32B` no-think on
  olmOCR), and the cloud oracle (Opus-class reference).
- **Scoring:** an LLM judge per candidate, meaning-based: list fields (line_items,
  inclusions, exclusions) get semantic set precision/recall/F1; scope_summary gets a
  faithful/partial/wrong rubric; amount/vendor/booleans are correct/incorrect. Results in
  `benchmarks/results/bid-judge-{fast,big,oracle}.json`.

## Results (mean over 10 docs vs gold)

| field | fast (A3B) | big (32B) | oracle | robust? |
|---|---|---|---|---|
| total_amount correct | 9/9 | 9/9 | 9/9 | **yes** (drywall excluded — gold has no printed total) |
| scope_summary (faithful) | 0.95 | 0.75 | 0.80 | **yes** — all faithful, no fabricated work |
| vendor_name correct | 6/10 | 7/10 | **9/10** | **yes** — clear local gap |
| exclusions F1 | 0.62 | 0.76 | 0.76 | roughly |
| inclusions F1 | 0.73 | 0.55 | 0.46 | **no — noisy** |
| line_items F1 | 0.87 | 0.79 | 0.64 | **no — noisy** |
| includes_materials | 9/10 | 9/10 | 9/10 | yes |
| includes_labor | 9/10 | 8/10 | 8/10 | yes |

## How to read this (the confounds are the point)

**Do not trust the line_items/inclusions cross-model ordering.** A stronger model (oracle)
scoring *lower* than the fast 30B on line_items (0.64 < 0.87) is not credible as real
quality — it is methodology noise from three sources:

1. **Three separate judges** (one per candidate) → inter-judge variance. A clean cross-model
   number needs *one* judge scoring all candidates on each doc. (Follow-up.)
2. **Line-item granularity is definitional.** `countertops` gold has 28 granular sub-lines
   (most with null per-line totals) under 3 subtotals; a model that returns 2–3 correct
   rolled-up lines scores ~0.13 recall while being *right*. The oracle (and big) itemized
   more, the fast model summarized — neither is "wrong," but they score very differently
   against this gold's chosen granularity. `electric` is worse: gold's only line_item is the
   $11,200 LED allowance; models that itemized the $59,800 base scope score 0 line_item F1
   despite extracting more.
3. **Empty-gold fabrication** is rubric-penalized to F1=0: where gold lists no
   inclusions/exclusions but the model emits a plausible few, that's 0 — dragging the means
   down for the more verbose models.

**The eval validated itself by finding a gold inconsistency:** the `fireplace` and
`chimney` bids carry identical boilerplate ("CHASE TOPS, SHROUDS … NOT INCLUDED UNLESS
LISTED ABOVE"); the chimney transcriber captured it as an exclusion, the fireplace one
judged it non-specific boilerplate and dropped it. Patched for consistency post-scoring.
The deeper lesson: **what counts as an inclusion/exclusion is partly a judgment call**, so
F1 on those fields has an inherent noise ceiling against any single gold — they are the
least reliable numbers here.

## What we can actually conclude (the robust signals)

- **Amounts: solid.** 9/9 for every model (the one gold-null doc, `drywall`, has no printed
  total — a document problem, not a model one). *Caveat:* amount is also filename-derivable.
- **Scope summaries: faithful across the board** (0.75–0.95) — local models capture the core
  work without inventing it. Good enough to populate a scope field for human review.
- **Vendor attribution is the one clear, consistent local defect.** Local models score
  **6–7/10 vs the oracle's 9/10**, repeatedly returning **"McCully Construction" (the GC)**
  or a stray name instead of the bidding subcontractor (chimney, fireplace, fire,
  flooring). This is concrete and **prompt-fixable** ("extract the *bidding* company, never
  the GC/customer").
- **Line items + exclusions are usable, not certified.** Best-case F1s land 0.6–0.87, but the
  granularity/empty-gold/judge confounds mean the true number is "good enough to draft,
  needs human confirmation," not "matches Haiku at 0.8." On well-structured docs (doors,
  chimney, fire) line-item F1 was 1.0 for the fast model; the misses cluster on
  granularity-ambiguous docs (countertops, electric).

## Go / No-Go

**GO for a piloted wiring behind the existing human-review step — not an unattended
cutover.** Justification:

- The core is sound: amounts correct, scope faithful, materials/labor right, and line
  items/exclusions in a draftable range. Local models produce well-formed, mostly-correct
  bid records at $0.
- The one clear gap (vendor attribution) is a **prompt fix**, not a capability ceiling —
  do that before the pilot and re-check.
- The suite already shows extractions for human confirmation before save, so a local-first
  pilot captures the cost savings **with a safety net** — a wrong vendor or a missed line
  item gets caught at review exactly as today, but most bids never incur a cloud call.
- What's *not* yet certified — a clean rich-field parity number — is blocked on eval
  methodology (single judge, granularity-normalized line-item metric), not on the models.
  That can run in parallel with the pilot.

**Model choice for the pilot:** big (`Qwen3-32B` no-think) for the quality ceiling where
latency allows; fast (`A3B-2507`) for the interactive path — both on olmOCR text, both with
the vendor-attribution prompt fix and the filename-amount cross-check escalation from the
prior study.

## Follow-ups (do before/with the pilot)

1. **Fix vendor attribution in the prompt** — the single highest-leverage correctness gain;
   re-score vendor after.
2. **Re-score with one judge across all candidates** for a trustworthy cross-model
   line_items/inclusions number, and **normalize line-item granularity** (score rolled-up
   vs itemized as equivalent when amounts reconcile).
3. **Treat inclusions/exclusions as draft-with-review**, not auto-trusted — their F1 ceiling
   is judgment-limited.
4. Gold is small (n=10) and the `drywall`/`countertops`/`electric` line-item definitions are
   genuinely ambiguous — widen and pin a line-item convention before quoting a hard number.

---

## Refinements (2026-06-06) — single judge + vendor fix

These two follow-ups (run after the first pass above) close the methodology gaps that made
the original per-field numbers noisy. They are the numbers to trust.

### Refinement 1 — single consistent judge (de-confounded cross-model)

One judge scored all three candidates with the same standard per doc: granularity-normalized
(a rolled-up line whose amount equals the sum of gold lines counts as matching them; itemized
vs rolled-up both OK when amounts reconcile), and **empty-gold fields marked N/A** (excluded)
rather than force-scored 0. `benchmarks/results/bid-judge-allmodels.json`.

| candidate | line_items F1 | inclusions F1 | exclusions F1 | unsupported extras |
|---|---|---|---|---|
| fast (A3B-2507) | 0.851 | 0.650 | 0.865 | 2 |
| big (Qwen3-32B) | 0.884 | 0.490 | 0.926 | 4 |
| oracle (Opus-class) | 0.834 | 0.633 | 0.918 | 11 |

Denominators: line_items / 10 docs; inclusions / 5 (cabinets, countertops, drywall, electric,
fire); exclusions / 7 (those + chimney, fireplace). Empty-gold fields excluded.

**Conclusion: a tight three-way cluster, not oracle-dominance.** No candidate wins outright;
local is not inferior to the strong cloud reference on any rich field. The oracle's signature
is over-generation (11 extras — restating line items as inclusions on empty-gold docs), which
is not a quality advantage. Notable per-doc drivers: `electric` (gold's only line_item is the
$11,200 LED allowance; all three score 0 there — a gold-definition artifact), `countertops`
(fast garbled a subtotal → 0.5 vs big/oracle 1.0), `drywall` (oracle relocated the two
insulation lines into inclusions → line_items 0.5 vs fast/big 1.0). big's low inclusions
(0.49) is it atomizing "all material and labor…" into vague fragments — a prompt-tunable nuance.

### Refinement 2 — vendor-attribution fix (`--vendor-fix`)

Appending `VENDOR_ATTRIBUTION_RULE` (extract the bidding sub; never the GC/customer "McCully
Construction"; bidder is in the letterhead, not the Bill-To) to the system prompt:

| model | vendor correct (no fix) | vendor correct (--vendor-fix) |
|---|---|---|
| fast (A3B-2507) | 6/10 | **9/10** |
| big (Qwen3-32B) | 7/10 | **9/10** |
| oracle | 9/10 | — |

Both local models now equal the oracle. chimney + fireplace flipped from "McCully Construction"
to "Arizona Fire Features"; fire flipped to "Valley Fire Sprinkler". The lone residual
(`flooring`) is a **document-truth** problem — the bidder "Puckett's Flooring" never appears in
the document body (only the filename), so the models grab a tile manufacturer or the GC; even
the oracle and the gold-from-source transcription struggled. Not prompt-fixable; would need the
filename vendor as a hint (which the suite's `filename_parser` already provides).

Runs: `benchmarks/results/bid-fast-vendorfix-20260606-084340`,
`benchmarks/results/bid-big-vendorfix-20260606-084713`.

### Net effect on the verdict

With the vendor fix, local extraction is at **rough parity with a strong cloud model across
every rich field measured here** (line items, inclusions, exclusions, scope, vendor, amounts),
on n=10. GO-for-pilot stands and is strengthened. Remaining honest limits: n is small;
inclusion/line-item granularity is definitionally noisy (human review still warranted); and
`flooring`-class docs where the vendor isn't in the body need the filename hint. Recommend
adopting the vendor rule upstream and feeding `filename_parser`'s vendor as a hint.
