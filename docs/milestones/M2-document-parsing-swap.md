# Milestone M2 — Document-parsing swap: replace Haiku bid extraction with local MLX

**Created:** 2026-06-17
**Owner:** _unassigned_
**Status:** Local cascade built + benchmarked; wiring fully designed; **execution ON HOLD**
pending a rich-field accuracy decision (commit `a13c970`).

**One-liner:** Replace the construction suite's cloud Haiku bid-field extraction with a
local-first MLX cascade (pdfplumber/olmOCR text → local LLM extract → escalate to Sonnet
on gate/amount mismatch → auto-fallback to Claude on transport error), env-gated and
live behind the existing human-review modal.

**Source documents**
- Spec (cascade): `docs/superpowers/specs/2026-06-05-local-bid-extraction-cascade-design.md`
- Spec (wiring): `docs/superpowers/specs/2026-06-06-local-extraction-wiring-design.md`
- Spec (OCR seed): `docs/superpowers/specs/2026-06-03-local-ocr-document-parsing-SEED.md`
- Plan (wiring, the executable one): `docs/superpowers/plans/2026-06-06-local-extraction-wiring.md`
- Findings (the HOLD basis): `docs/bid-extraction-local-vs-haiku-findings.md`,
  `docs/bid-extraction-richfield-eval-2026-06-06.md`
- OCR benchmark: `docs/ocr-benchmark-findings.md`,
  `docs/superpowers/plans/2026-06-04-local-ocr-benchmark-suite.md`

---

## Why this milestone exists

Every uploaded sub-bid PDF is parsed by cloud Haiku today. A local cascade that only
escalates on genuine uncertainty would cut most of that cloud spend while keeping bid
documents on-box. The cascade is built and benchmarked; the question is whether its
output is good enough on the fields that actually need a model.

---

## Current state (DONE)

- **Local cascade built and benchmarked** (commits through `468f4ef`). Runner +
  scorers under `benchmarks/` (`run_bid_extract.py`, `bid_extract_*.py`): pdfplumber
  Tier-0 text with OCR backup, MLX backend, field-typed scorer, cascade funnel with
  cloud-call-rate summary, `--no-think` robustness, optional `--vendor-fix`
  vendor-attribution rule, single-judge re-score.
- **OCR path benchmarked** — olmOCR vs pdfplumber vs vendorfix comparisons exist in
  `benchmarks/results/` and `docs/ocr-*`.
- **Wiring fully designed and HELD** (`a13c970`, "HOLD before merge"). The plan
  (`2026-06-06-local-extraction-wiring.md`) is task-by-task executable and pilot-gated:
  default `BID_EXTRACTION_BACKEND=claude` + empty `OLMOCR_URL` ⇒ pilot OFF, zero
  behavior change until explicitly enabled.

### What the benchmark actually proved (read carefully — this is the HOLD)

From `docs/bid-extraction-local-vs-haiku-findings.md`:

- **Scope 1 — objective fields (trade, amount, date): strong but circular.** Local
  cascade hits **14–15 / 15** with **1/15** escalating to cloud. *But `trade` and
  `total_amount` are the filename-encoded ground truth* — this measures
  read-consistency with facts we already had, not a win over Haiku.
- **Scope 2 — the rich fields that justify an LLM: mixed.** Scored as agreement vs the
  cloud oracle (no independent truth): structured fields reproduce well (line_items F1
  **0.86**, exclusions **0.79**); free-text/judgment fields diverge (inclusions
  **0.34–0.42**, scope_summary **0.39–0.44**) — partly genuine divergence, partly
  paraphrase token-overlap noise.
- **Two hard caveats behind the cost number:**
  1. **n = 15** → "1/15" is one document (`drywall`), not a stable 6.7% rate. Wide CI.
  2. **The cost win depends on the filename carrying the amount.** The integrity gate
     alone *never escalates* (it passes well-formed-but-wrong output). The only working
     escalation trigger was crossing the extracted total against the filename amount.
     A bid without a parseable filename amount (the suite's `filename_parser` has a
     silent fallthrough) loses the escalation signal entirely.

**Bottom line of the HOLD:** the structured core looks sufficient; rich-field parity is
only partially demonstrated and the escalation trigger is fragile. **Do not declare a
production cutover on this sample.**

---

## What remains (the milestone scope)

### Phase A — resolve the HOLD (DECISION + accuracy work; gates everything else)

1. **Rich-field parity decision.** Either (a) accept structured-core-only and keep
   free-text fields on cloud, or (b) build a real eval for inclusions / scope_summary /
   payment_terms with **independent human-verified truth** (not cloud-oracle agreement)
   and a metric that tolerates valid paraphrase. Until one of these, cutover is blocked.
2. **Bigger sample.** n=15 → expand the gold set so the cloud-call rate has a usable
   confidence interval.
3. **Escalation robustness.** Add a trigger that does not depend on the filename amount
   (the `filename_parser` silent-fallthrough path currently blinds the only working
   gate). Decide behavior when no filename amount is parseable.

### Phase B — execute the wiring plan (already written, task-by-task)

Per `2026-06-06-local-extraction-wiring.md` (Approach A). Two repos:
`JOIST = /Users/mccully/projects/joist-llm`,
`SUITE = /Users/mccully/projects/mccully-construction-suite-test`. Branches:
`feat/local-extraction-host-services` (JOIST), `feat/local-extraction-wiring` (SUITE).

- **T1 [JOIST]** olmOCR sidecar `scripts/olmocr_sidecar.py` (`POST /ocr` PDF→markdown,
  `GET /health`) + test.
- **T2 [JOIST]** `scripts/local_extraction_services.sh` — launch olmOCR sidecar
  (`:7200`) + mlx_lm LLM server (`:7100`) with readiness checks.
- **T3 [SUITE]** `LocalMLXClient` — drop-in for `ClaudeClient.send_message`, with the
  vendor-attribution rule and no-think toggle baked in.
- **T4 [SUITE]** `get_extraction_client(tier)` factory keyed on `BID_EXTRACTION_BACKEND`.
- **T5 [SUITE]** backend-aware `extract_from_text`: local-primary → Sonnet on
  gate-fail/amount-mismatch → `claude-fallback` on transport error, recording
  `model_used`. (Rewrites a working function — runs full existing
  `test_llm_extraction.py` to catch regressions; cloud path preserved for
  `backend != local`.)
- **T6 [SUITE]** olmOCR-sidecar branch in `text_extractor._extract_from_pdf` when
  pdfplumber text is thin, tesseract fallback.
- **T7 [SUITE]** pass `filename_amount` / `filename_vendor` hints from the proxy route.
- **T8 [SUITE]** `docker-compose.yml`: `host.docker.internal` extra_hosts + the
  `LOCAL_LLM_*` / `OLMOCR_URL` env (pilot off by default).
- **T9** End-to-end pilot smoke (manual): start host services, bring suite up with
  `BID_EXTRACTION_BACKEND=local OLMOCR_URL=http://host.docker.internal:7200`, upload a
  real Dickmann sub_bid, confirm review modal populates and `model_used=local`
  (or `sonnet` on escalation); pull the network and confirm `model_used=claude-fallback`.
  Document results in `docs/`.

### Phase C — graduate the pilot

Only after Phase A's accuracy bar is met and Phase B's smoke passes: widen rollout,
then flip the default backend. Keep cloud fallback permanently.

---

## Memory note (binding)

The host-side load is olmOCR (vision) + an MLX LLM server, both via
`local_extraction_services.sh`. Same 64GB / ~61GB-OOM ceiling as M1 — if M1's chat
brain and M2's extraction LLM ever need to be hot at once, budget the model sizes
explicitly; they will not all fit alongside the opencode executors.

---

## Definition of done

- [ ] Rich-field parity decision made and backed by an independent-truth eval (or
      scoped to structured-core with free-text staying cloud).
- [ ] Gold set expanded beyond n=15; cloud-call rate reported with a real CI.
- [ ] Escalation trigger no longer solely dependent on a parseable filename amount.
- [ ] Wiring plan T1–T8 executed (both repos), pilot OFF by default.
- [ ] T9 smoke passes: `model_used` shows local / sonnet / claude-fallback as designed,
      review modal unaffected, network-pull fallback proven.
- [ ] Pilot-smoke note in `docs/`.

## Open questions / decisions for the human

1. **Accuracy bar (Phase A.1)** — is structured-core-only an acceptable cutover, or must
   free-text fields reach parity first? This is the gate for the whole milestone.
2. **Test-suite repo:** the plan targets `mccully-construction-suite-test` (safe to
   edit). Confirm the eventual production target and how the change promotes.
3. **Sample sourcing:** where do additional hand-verified gold bids come from, and who
   verifies the rich fields?
