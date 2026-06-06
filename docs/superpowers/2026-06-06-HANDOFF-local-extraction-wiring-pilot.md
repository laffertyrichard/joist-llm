# HANDOFF — Local bid-extraction pilot wiring (HOLD before merge)

**Created:** 2026-06-06 14:43:24 MST
**Status:** ⏸️ ON HOLD per user. Code complete + reviewed + host-side-smoke-passed on **two
unmerged feature branches**. Do NOT merge until the one remaining leg (Docker + UI) is run
on the live machine and the user approves.
**Author model:** Claude Opus 4.8 (1M context)

---

## TL;DR — where this stands

We wired the local-MLX bid extractor into the "Joist" construction suite as an env-gated,
human-review-backed pilot that replaces the cloud Haiku extraction call. All 9 plan tasks
are implemented, unit-tested (17 new tests green), and passed a final holistic review +
a host-side end-to-end smoke against **real models**. **Nothing is merged.** The only
unproven hop is the container→host networking + the browser UI, which needs the live Mac.

The pilot is **off by default** (`BID_EXTRACTION_BACKEND=claude`) — flipping one env var
turns it on; flipping back fully reverts.

---

## Two feature branches (unmerged)

### `joist-llm` @ `feat/local-extraction-host-services` (5 commits off `main`)
The host-side MLX services + smoke fixes.
- `scripts/olmocr_sidecar.py` — FastAPI `POST /ocr` (PDF→markdown) + `GET /health`, reusing `benchmarks/run_ocr_mlx.transcribe_doc`. Tests: `tests/test_olmocr_sidecar.py`.
- `scripts/local_extraction_services.sh` — launches olmOCR sidecar (:7200) + `mlx_lm.server` LLM (:7100) with readiness polling.
- Smoke fixes (commit `45cae9e`): sidecar runs in the **main `python3` env** (the mlx-vlm tool env lacks `pypdfium2`); `run_ocr_mlx`'s `_stratified` import made **lazy** (it pulled `joist_llm.rag` into `transcribe_doc`'s import path).
- `docs/local-extraction-pilot-smoke-2026-06-06.md` — smoke results.

### `mccully-construction-suite-test` @ `feat/local-extraction-wiring` (8 commits off `main`)
The suite integration (this is a TEST repo; editing authorized).
- `shared-libraries/utilities/local_mlx_client.py` — `LocalMLXClient`, a drop-in for `ClaudeClient` (same async `send_message`), POSTs to the host LLM server; bakes in `VENDOR_ATTRIBUTION_RULE`; optional `no_think`; **raises only on transport failure**, returns `""` on empty content (so the gate escalates to Sonnet, not fallback).
- `shared-libraries/utilities/llm_extraction.py` — `get_extraction_client(tier)` factory (env-gated) + backend-aware `extract_from_text` (local primary → escalate to Sonnet on gate-fail/amount-mismatch → Claude **fallback** on transport error; every return carries `model_used`). Cloud path preserved for `backend != local`.
- `bid-tracking/src/extraction/text_extractor.py` — `_extract_from_pdf` calls the olmOCR sidecar when a page is thin AND `OLMOCR_URL` is set; tesseract fallback on failure.
- `web-application/src/routes/bid_tracking_proxy.py` — the `upload_bid` call passes `filename_amount` + `filename_vendor` hints (reextract untouched).
- `docker-compose.yml` — `extra_hosts: host.docker.internal:host-gateway` + `LOCAL_LLM_*` / `OLMOCR_*` / `BID_EXTRACTION_BACKEND` env on `web-application` + `bid-tracking` (defaults keep the pilot OFF).

**Tests:** `joist-llm` 2; suite `shared-libraries` 13 + `bid-tracking` 2 = **17 new, all green.**

---

## What's validated vs pending

**Validated (host-side smoke, 2026-06-06, real models):**
- olmOCR sidecar: real PDF (`castconcrete`) → HTTP 200, 26s, correct line-item markdown w/ `$8,296`.
- Full suite path (`extract_from_text` backend=local → `LocalMLXClient` → live Qwen3-30B-A3B): `model_used=local`, vendor=`Arizona Fire Features` (vendor fix works — was "McCully"), `total_amount=27375.0` exact.
- Unit-tested branch routing: local-success / gate-fail→Sonnet / amount-mismatch→Sonnet / transport-error→Claude-fallback.

**Pending (needs the live machine, interactive — NOT yet done):**
1. `docker compose up` with the pilot ON + a real upload through the **Joist UI** → confirm the container reaches the host services via `host.docker.internal` and the review modal populates with `model_used=local` in logs.
2. Network-pull test → confirm `model_used=claude-fallback` (requires `ANTHROPIC_API_KEY` set in the suite env).

---

## How to resume (exact steps)

```bash
# 1. Host services (Mac; loads ~16GB LLM + ~9.5GB olmOCR)
cd /Users/mccully/projects/joist-llm
git checkout feat/local-extraction-host-services
./scripts/local_extraction_services.sh
curl -sf localhost:7100/v1/models && curl -sf localhost:7200/health    # both respond

# 2. Suite, pilot ON
cd /Users/mccully/projects/mccully-construction-suite-test
git checkout feat/local-extraction-wiring
BID_EXTRACTION_BACKEND=local OLMOCR_URL=http://host.docker.internal:7200 ./start.sh

# 3. Upload a real Dickmann sub_bid via the UI; confirm review modal + logs show model_used=local|sonnet
# 4. (optional) set ANTHROPIC_API_KEY, pull network, upload again -> expect model_used=claude-fallback
# 5. If all good: finish both branches (superpowers:finishing-a-development-branch) -> merge each to its main
```

When merging: both are clean off `main`; suite is a test repo. Recommended order — merge `joist-llm` host-services first, then the suite branch.

---

## Decisions locked (don't re-litigate without reason)
- **Default local model = fast `Qwen3-30B-A3B-Instruct-2507`** (~12s/doc) for interactive UX; big `Qwen3-32B` (set `LOCAL_LLM_NO_THINK=true`) is the batch/quality option via env.
- **Escalation:** local → Sonnet on gate-fail OR filename-amount mismatch (the load-bearing trigger; bids carry the amount in the filename). **Fallback:** local transport failure → Claude; olmOCR failure → tesseract. Both logged via `model_used`.
- **Live behind human review** (the suite already shows extractions for confirm-before-save = the safety net).
- **Reversible:** `BID_EXTRACTION_BACKEND=claude` (default) fully reverts.

## Gotchas (learned the hard way)
- The olmOCR sidecar must run in the **main repo `python3` env** (has `pypdfium2`, `fastapi`, `uvicorn`, editable `joist_llm`); the mlx-vlm tool env lacks `pypdfium2`. The vision worker is subprocessed via `MLX_VLM_PYTHON` regardless.
- `Qwen3-32B` is a **thinking** model — set `LOCAL_LLM_NO_THINK=true` if you switch to it, or it burns the token budget before emitting JSON. The fast 2507 model is non-thinking (default; no flag).
- Sonnet escalation AND Claude fallback both need **`ANTHROPIC_API_KEY`** in the suite env. Without it, the local happy-path works but escalations/fallbacks error. Set it for the pilot.
- `LocalMLXClient`/`mlx_lm.server` only serve the resident `--model`; `/v1/models` cosmetically lists the HF cache (ignore it — send the right model id).
- 64GB / ~61GB Metal OOM ceiling: fast LLM (~16GB) + olmOCR (transient per-page subprocess) fit; don't also run the opencode 7001-7003 servers.

---

## Context: the road that led here (all merged to `main`)
1. `docs/ocr-dickmann-subbids-comparison-2026-06-05.md` — olmOCR vs dots.ocr; olmOCR the safe OCR default.
2. `docs/bid-extraction-local-vs-haiku-findings.md` — the local cascade benchmark (cloud-call rate framing).
3. `docs/bid-extraction-richfield-eval-2026-06-06.md` — the go/no-go rich-field correctness eval (GO for pilot); single-judge cross-model numbers + vendor-fix validation (6-7→9/10). Gold set in `benchmarks/results/bid-gold/`.
4. `docs/superpowers/specs/2026-06-06-local-extraction-wiring-design.md` — the approved wiring spec.
5. `docs/superpowers/plans/2026-06-06-local-extraction-wiring.md` — the 9-task plan executed onto the branches above.

## Follow-ups backlog (post-pilot)
- Upstream into the suite proper (not just the local path): the **vendor-attribution rule** and the **`ensure_trade_allocations` null-amount crash guard** (the suite's `a.get("amount", 0)` crashes on `"amount": null`; our benchmark copy guards it with `or 0`).
- Add a **trade-confidence escalation signal** (amount cross-check misses trade misclassifications, e.g. `ceiling`) and a **non-filename escalation trigger** for bids without a filename amount.
- Feed `filename_parser`'s vendor as a hint for `flooring`-class docs where the bidder isn't in the body.
- Widen the rich-field gold (n=10 now) + pin a line-item granularity convention before quoting hard parity numbers.
- Consider **always-olmOCR** for table-heavy trades if the production cloud-call rate (via `model_used`) is high; today olmOCR only fires when pdfplumber is thin.
- Wire the **CLI bulk `sub_bid_ingest`** path (this cycle did only the interactive upload).
