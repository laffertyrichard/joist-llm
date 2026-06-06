# Design — Local bid-extraction cascade (prove a Haiku replacement)

**Date:** 2026-06-05
**Status:** Approved design — ready for implementation planning
**Branch:** `feat/local-bid-extraction-cascade`
**Related:** `docs/ocr-dickmann-subbids-comparison-2026-06-05.md` (the olmOCR vs dots.ocr verdict that feeds this)

## Goal

Replace the cloud Claude (Haiku default, Sonnet retry) bid-field-extraction step in the
mccully-construction-suite ("Joist") with a **local-first escalation cascade** that drives
cloud cost toward zero. This cycle **proves and measures** the local extractor in
`joist-llm` (where the MLX + benchmark infra live); wiring it into the suite is a
separate follow-up.

The single number this design exists to produce: **the cloud-call rate** — what fraction
of bids still require a paid Sonnet call after the local tiers run — together with the
cascade's end-to-end extraction accuracy.

## Scope

**In scope (this cycle):**
- A self-contained bid-extraction benchmark in `joist-llm/benchmarks/` that runs the
  suite's *exact* extraction contract against multiple backends (cloud reference + local
  candidates).
- An escalation cascade (text ladder + extraction ladder) with an integrity-aware gate.
- A funnel eval over the existing 15-doc Dickmann sub_bids sample, scored against Haiku
  reference + filename truth, reporting cloud-call rate, accuracy, corruption/JSON
  reliability, and latency.
- A findings doc with the verdict and the recommended tier config + wiring seam.

**Out of scope (explicit YAGNI — deferred to wiring follow-up):**
- Modifying the suite repo (no edits to `BidExtractionService`, `TextExtractor`, routes).
- Building the olmOCR host sidecar service.
- Re-running OCR (reuse the existing olmOCR markdown, run `151127`).
- Evaluating every cached model — 2–3 deliberate picks only.

## Background — the suite's current pipeline (what we are replacing)

Verified by reading the suite source:

- **Text layer** — `bid-tracking/src/extraction/text_extractor.py:TextExtractor`:
  pdfplumber per page; if a page yields `<50` chars (scanned/handwritten) it falls back to
  pytesseract OCR for that page. Returns `{text, method, page_count, confidence}`.
  Reached via `POST /bids/text-extract` (`bid-tracking/src/api/main.py:1060`).
- **Extraction layer** — `shared-libraries/utilities/llm_extraction.py:BidExtractionService.extract_from_text(document_text, vendor_hint, project_hint, model)`:
  strips Terms & Conditions boilerplate, builds a few-shot prompt
  (`llm_extraction_prompts.py`: `BID_EXTRACTION_SYSTEM_PROMPT`, `BID_EXTRACTION_EXAMPLES`,
  `build_extraction_prompt`), calls Claude via `ClaudeClient.send_message`, parses JSON,
  validates `trade` + `total_amount`, **auto-retries with Sonnet** on parse-fail or
  missing required fields, then `_ensure_trade_allocations`. Models:
  `HAIKU_MODEL = claude-haiku-4-5-20251001` (default, ~$0.01/bid),
  `SONNET_MODEL = claude-sonnet-4-6-20250514` (retry).
- **Manual escalation** — `POST /api/bids/reextract` re-runs with Sonnet.
- **Orchestration** — `web-application/src/routes/bid_tracking_proxy.py:/api/bids/upload`:
  filename parse (sync) → `/bids/text-extract` → Haiku extraction → `_merge_prefill`
  (LLM wins per-field, filename as hint) → user review → confirm → dual-write to
  bid-tracking + analytics `POST /api/sub-bids/upload`.

So the suite is **already a cheap→expensive cascade** ending in Sonnet. This design slots
**local** models into that ladder so Sonnet becomes rare, and makes **olmOCR the OCR
backup** (replacing tesseract) rather than a primary parser.

### The extraction contract (target output schema)

The local model must emit the same JSON the suite's prompt specifies
(`shared-libraries/utilities/llm_extraction_prompts.py`):

```
vendor_name, trade, trade_allocations[{trade, amount}],
line_items[{description, quantity, unit, unit_price, total, trade}],
total_amount, scope_summary, exclusions[], inclusions[],
payment_terms, timeline_days, bid_date, valid_until,
includes_materials, includes_labor
```

Required (validation + escalation trigger): `trade`, `total_amount`. Trade must normalize
to the 22-slug `DEFAULT_BID_VOCABULARY`. This maps onto the analytics `SubBidRecord` +
`llm_*` fields (`sub_bid_ingest/models.py`) and the Joist Bid-Manager UI fields.

## Architecture

Five new modules in `joist-llm/benchmarks/` (+ tests), mirroring `run_ocr_mlx.py` conventions
(sequential runs, incremental crash-safe save, per-doc error isolation, timestamped
sidecar dirs):

1. **`bid_extract_prompt.py`** — the suite's extraction contract, **copied** with a
   provenance header (suite file paths + the commit it was copied from):
   `BID_EXTRACTION_SYSTEM_PROMPT` (+ `DEFAULT_BID_VOCABULARY`), `BID_EXTRACTION_EXAMPLES`,
   `truncate_terms_and_conditions`, `build_extraction_prompt`, `try_parse_json`,
   `ensure_trade_allocations`. A sync-check test asserts it still matches the suite source
   (skips if the suite repo is absent) so it cannot silently drift.

2. **`bid_extract_backends.py`** — `extract_bid(markdown, *, backend, model, hints) -> dict`.
   - `backend="mlx"` → POST to the local OpenAI-compatible MLX server
     (`/v1/chat/completions`) — the local candidates.
   - `backend="session"` → the **in-session Claude oracle** (see below) — serves the cloud
     reference + Tier-3 last resort with **no API key and no cost**. (A `backend="anthropic"`
     SDK path stays available for the day a real key is provided, but is not used this
     cycle.)
   All backends build the *identical* messages (system + few-shot + user(markdown)) and run
   the *identical* post-parse (`try_parse_json` → validate `trade`+`total_amount` →
   `ensure_trade_allocations`). The model backend is the only variable — that is what makes
   the comparison apples-to-apples with the real extraction path.

### In-session cloud oracle (`backend="session"`)

Because this runs inside a Claude Code session, the cloud tier is served by the session
agent instead of a paid API call. A Python subprocess cannot call back into the
conversation, so it is a **two-phase file handoff**:

1. `run_bid_extract.py --backend session --emit-requests` writes, for each doc, a request
   bundle to `benchmarks/results/bid-session-<ts>/requests/<docid>.json` (the full
   system + few-shot + user messages) plus a `MANIFEST`, then exits.
2. The **agent** reads each request and writes the extracted schema JSON to
   `.../responses/<docid>.json` (acting as the cloud model — applying the same prompt).
3. `run_bid_extract.py --ingest-session bid-session-<ts>` reads the responses, runs them
   through the *same* post-parse + gate as every other backend, and folds them in as the
   cloud reference / Tier-3 outputs.

**Caveat (recorded in the findings):** the in-session oracle is an Opus-class model, not
literally Haiku/Sonnet — so it serves as a *high-quality* reference and a *strong cloud
escalation* stand-in. This does **not** distort the headline cost metric: the cloud-call
rate equals the rate at which **local** output fails the gate, which is independent of
which cloud model would handle the residual. Agreement-vs-reference columns are scored
against this Opus oracle; if exact Haiku/Sonnet parity numbers are later required, set a
real `ANTHROPIC_API_KEY` and re-run `--backend anthropic`.

3. **`bid_extract_gate.py`** — `gate(parsed, raw_response, *, max_tokens) -> GateResult`
   implementing the escalation trigger (completeness + integrity; see below). Pure,
   unit-testable.

4. **`bid_extract_scorer.py`** — field-typed scoring of a candidate extraction vs
   (a) the Haiku reference and (b) filename truth.

5. **`run_bid_extract.py`** — orchestrator. Generates/loads inputs, runs a backend+model
   over the docs, writes per-doc JSON to `benchmarks/results/bid-<model>-<ts>/` + a
   results JSON; a scoring/funnel mode that consumes the per-doc extractions and emits the
   report.

6. Tests in `tests/test_bid_extract_*.py`.

No runtime coupling to the suite repo — only the prompt text is copied (sync-tested).

## Data flow

```
15 Dickmann sub_bids  (run 151127 olmOCR markdown — reused; pdfplumber text — generated here)
        │  + filename-derived hints (vendor_name/project — identical across all backends)
        ▼
extract_bid(input_text, backend, model, hints)
   ├─ truncate_terms_and_conditions
   ├─ messages = [system] + few-shot examples + [user(input_text)]
   ├─ backend: mlx(Qwen3-*)  OR  session(in-session Claude oracle — cloud tier, no key)
   ├─ try_parse_json → validate(trade,total_amount) → ensure_trade_allocations
   ▼
per-doc bid JSON  →  bid-<model>-<ts>/<docid>.json  +  results JSON
        ▼  gate(parsed, raw, max_tokens)  → pass | escalate
        ▼  scoring (funnel)
vs Haiku reference (field agreement)  +  vs filename truth (amount/trade/date)
        ▼
docs/bid-extraction-local-vs-haiku-findings.md
```

## The escalation cascade

Two independent ladders, cheap→expensive, cloud only as last resort.

**Text ladder** (produces the best-available text for a doc):
```
pdfplumber (free, traditional)
   └─ page yields <50 chars (scanned/handwritten) → olmOCR  (local; replaces tesseract)
```
The OCR escalation is driven by the **text layer's own** low-text signal — "OCR backs up
traditional when it fails" — independent of the LLM.

**Extraction ladder** (on the best-available text):
```
fast local LLM  (Qwen3-30B-A3B-2507)
   └─ gate fail → big local LLM  (Qwen3-32B)
        └─ gate fail → Sonnet   (cloud — LAST RESORT, the only cost)
```

### The gate (escalation trigger — completeness + integrity)

A tier "passes" only if its output clears **all** of:

- **Completeness:** JSON parses, and required `trade` + `total_amount` are present
  (the suite's existing trigger).
- **Integrity / corruption** (new — the LLM-generation analog of the dots.ocr
  loop/truncation corruption we characterized in the OCR study):
  - *Truncation* — generation hit `max_tokens` without closing the JSON object.
  - *Runaway repetition* — duplicated keys, or arrays padded with empty/duplicate
    line-items beyond a threshold.
  - *Non-reconciling numbers* — `Σ line_item.total` or `Σ trade_allocations.amount`
    diverges from `total_amount` beyond tolerance; negative or absurd amounts.
  - *Schema-type violations* — wrong JSON types for schema fields.

Fail any check → escalate to the next tier; the final tier is Sonnet. **Per-model
corruption rate is a first-class measured metric** — it is the primary driver of the
cloud-call rate, exactly as table-looping drove dots.ocr's failures.

## Eval methodology — the cost funnel

For each of the 15 docs we have **both inputs** (pdfplumber text generated here; olmOCR
markdown reused) and walk the ladder, recording the tier each doc resolves at and whether
that resolution is **correct vs filename truth**:

| Tier | Path | Cost | Metric |
|---|---|---|---|
| 0 | pdfplumber + fast-local | free | % solved correctly here |
| 1 | olmOCR + fast-local (when pdfplumber thin) | free | % rescued by OCR backup |
| 2 | olmOCR + big-local | free | % rescued by the bigger model |
| 3 | **cloud escalation** (in-session oracle this cycle; Sonnet in prod) | **cloud $ in prod** | **residual % — the number to minimize** |

The pdfplumber-vs-olmOCR ablation is built in (Tier 0 vs Tier 1): it directly measures how
much olmOCR rescues over traditional extraction — the "OCR as backup" question.

**Scoring is field-typed** (a single blended score would hide the story):

- **Filename-truth fields (hard ground truth, scored for every model incl. Haiku):**
  - `total_amount` — numeric match within tolerance (filename encodes it)
  - `trade` — normalized-match vs the filename trade token + the vocab
  - `bid_date` — date match
- **Agreement vs Haiku reference (fields with no independent truth):**
  - lists (`inclusions`, `exclusions`) → set-F1 on normalized items (reuse the fact-bag
    idea from `benchmarks/ocr_scorer.py`)
  - `line_items` → F1 on `(description-fuzzy, total)` matches + count delta
  - `trade_allocations` → set agreement on `(trade, amount)`
  - scalars (`vendor_name`, `payment_terms`, `scope_summary`) → token-set similarity
  - booleans (`includes_materials/labor`) → exact match
- **JSON reliability** — raw first-try parse rate and post-repair parse rate (one
  local→local "return only JSON" repair retry is allowed, mirroring the suite's
  Haiku→Sonnet retry).
- **Headline pass bar (per doc):** `trade` + `total_amount` match filename truth **and**
  the gate passes. Report pass-rate per model and per tier.
- **Latency** — per-doc wall time per model (the interactive-budget axis).

**Baseline to beat:** today's default — Haiku on pdfplumber text, with Sonnet retry.

## Models & run plan

Runs are **sequential** — 64 GB / ~61 GB Metal OOM ceiling means one local model warm at a
time (swap the MLX server's model between runs), same pattern as the OCR sweep.

- **Reference + Tier-3 last resort:** served by the **in-session Claude oracle**
  (`backend="session"`, no key, no cost) via the two-phase file handoff. The
  `backend="anthropic"` SDK path (Haiku `claude-haiku-4-5-20251001` / Sonnet
  `claude-sonnet-4-6-20250514`) remains available for a future keyed re-run.
- **Fast local tier:** `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit` (MoE, ~16 GB,
  3B active — the interactive-latency candidate).
- **Big local tier:** `mlx-community/Qwen3-32B-4bit` (dense, ~17 GB — quality ceiling).
- *Optional third:* `mlx-community/gemma-4-26b-a4b-it-4bit`.
- **Excluded:** DeepSeek-R1 distills — documented constraint-loop pathology, JSON-hostile.

All candidates run over the same 15 docs, same hints, same prompt, both inputs. Per-doc
latency recorded.

## Error handling

Mirrors `run_ocr_mlx.py`: per-doc try/except, incremental crash-safe save, timestamped
sidecar dirs. MLX-server-down or wrong-model-loaded → fail fast with a clear message
(probe `/v1/models`). With **no `ANTHROPIC_API_KEY`** (the default this cycle), the cloud
tier routes to the in-session oracle (`backend="session"`) rather than erroring — the
two-phase handoff means the run pauses for the agent to fill responses, then resumes at
`--ingest-session`. A real key later flips the same tier to `backend="anthropic"` with no
other change.

## Testing (TDD)

- Unit: the gate (each completeness + corruption signal on synthetic JSON), the
  field-typed scorer, the prompt-contract sync-check (copied prompt == suite source; skip
  if suite absent), backend message-building (no network — assert message structure).
- Live-model runs are the benchmark itself, marked `slow`; one `slow` integration smoke
  per backend (anthropic, mlx).
- No mocked-LLM "it works" tests — scoring/gate logic is tested on fixtures; model quality
  is measured by the benchmark, not asserted.

## Deliverables

1. The modules + tests on `feat/local-bid-extraction-cascade`.
2. Generated cloud-reference + Tier-3 set (in-session oracle) + candidate runs
   (Qwen3-A3B, Qwen3-32B) over the 15 docs, both inputs, with per-doc extraction sidecars
   (re-scorable without re-running).
3. `docs/bid-extraction-local-vs-haiku-findings.md` — verdict: cascade accuracy,
   **cloud-call rate (the cost win)**, per-model corruption + JSON-reliability rates,
   latency, the recommended tier config, and the exact `BidExtractionService` backend-swap
   seam for the wiring follow-up.

## Prerequisites / open items

- **No `ANTHROPIC_API_KEY` this cycle** — the cloud reference + Tier-3 are served by the
  in-session Claude oracle (free) via the two-phase file handoff. The findings record that
  the oracle is Opus-class, not literally Haiku/Sonnet (see In-session cloud oracle).
- The MLX server launcher (`scripts/mlx_servers.sh`) must be able to serve each candidate
  model on an OpenAI-compatible port; confirm `Qwen3-30B-A3B-2507` and `Qwen3-32B` load
  under the memory budget when run one at a time.
- pdfplumber available in the joist-llm env for Tier-0 text generation.

## The wiring seam (for the follow-up, not this cycle)

When the cascade clears the bar, production integration is two backend swaps, no schema
change:
- **Text:** in `TextExtractor._extract_from_pdf`, replace the `<50`-char pytesseract
  fallback with an olmOCR host-sidecar call (olmOCR/MLX cannot run inside the Linux
  container; it runs host-side, called over HTTP, with pdfplumber/tesseract as fallback).
- **Extraction:** in `BidExtractionService.extract_from_text`, swap the `ClaudeClient`
  backend for a local-MLX client with the same async `send_message` signature, keeping the
  prompt, gate, and Sonnet last-resort intact.
