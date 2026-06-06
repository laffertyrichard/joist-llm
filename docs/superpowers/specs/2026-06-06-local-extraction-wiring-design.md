# Design — Wire local bid extraction into Joist (piloted Haiku replacement)

**Date:** 2026-06-06
**Status:** Approved design — ready for implementation planning
**Predecessors:** `docs/bid-extraction-local-vs-haiku-findings.md`,
`docs/bid-extraction-richfield-eval-2026-06-06.md` (the eval that cleared this to pilot)
**Repos touched:** `mccully-construction-suite-test` (the "Joist" suite — integration) and
`joist-llm` (the host-side MLX services). Planning artifacts live in `joist-llm`.

## Goal

Replace the cloud Claude (Haiku) bid-field-extraction call in the Joist suite with a
**local-MLX extractor**, env-gated and **live behind the existing human-review step**, so
the suite captures the cost savings now with review as the safety net. Cloud (Sonnet) is
reserved for escalation; Claude is the automatic fallback when the local host services are
unreachable.

## Decisions (locked in brainstorming)

1. **Scope:** full pilot — local LLM swap **and** the olmOCR text-extraction sidecar.
2. **Approach:** A — a provider abstraction inside the suite (the suite keeps owning its
   prompt/gate/escalation/review); the MLX heavy-lifting stays in `joist-llm` behind thin
   HTTP services. No MLX dependency in any container. Reversible via one env var.
3. **Rollout:** live behind human review (the upload UI shows the *local* extraction; the
   user confirms/edits before save).
4. **Failure mode:** auto-fall back to Claude on local-LLM failure; fall back to
   tesseract/pdfplumber on olmOCR failure. Both logged/counted.

## Architecture — component placement

### In `joist-llm` (host-side, run on the Mac — Metal/MLX)
- **`scripts/olmocr_sidecar.py`** — new FastAPI service, `POST /ocr` (PDF bytes → markdown),
  reusing the existing `benchmarks/run_ocr_mlx.py:transcribe_doc` + renderer. `GET /health`.
- **LLM server** — the existing `mlx_lm.server` via `benchmarks/_mlx_server_no_mpi.py`,
  serving the local extraction model, OpenAI-compatible.
- **A launch script** that brings up both services on fixed ports and reports readiness.

### In the suite (`mccully-construction-suite-test`)
- **`shared-libraries/utilities/local_mlx_client.py`** — `LocalMLXClient` implementing the
  same interface as `ClaudeClient`:
  `async send_message(messages, system_prompt, max_tokens, feature_name, *, eviction_meta=None) -> str`.
  POSTs to `LOCAL_LLM_URL` (`host.docker.internal:<port>/v1/chat/completions`), OpenAI chat
  format, `chat_template_kwargs={"enable_thinking": False}`, with the vendor-attribution
  rule appended to the system prompt. Returns the assistant text; **raises** on transport
  error/timeout/HTTP error (so the service layer can fall back).
- **`shared-libraries/utilities/llm_extraction.py`** —
  - add `get_extraction_client(tier)` factory. `tier="primary"` → `LocalMLXClient` when
    `BID_EXTRACTION_BACKEND=local`, else `ClaudeClient(haiku)`. `tier="escalation"` →
    **always** `ClaudeClient(sonnet)` (cloud last resort). `tier="fallback"` → **always**
    `ClaudeClient(haiku)` (used only on local transport failure). This replaces the
    hard-coded `ClaudeClient(api_key=…, model=model_id)` construction in `extract_from_text`;
    escalation and fallback are cloud regardless of backend.
  - extend `extract_from_text(..., filename_amount=None, filename_vendor=None)` and make it
    backend-aware (see Data flow).
- **`bid-tracking/src/extraction/text_extractor.py`** — in `_extract_from_pdf`, when a page
  is thin (<50 chars, the existing trigger) and `OLMOCR_URL` is set, POST the PDF bytes to
  the olmOCR sidecar and use the returned markdown (`method="olmocr"`); on sidecar
  failure, fall back to the current tesseract path. Unchanged when `OLMOCR_URL` is unset.
- **`web-application/src/routes/bid_tracking_proxy.py`** — pass the already-parsed filename
  amount + vendor into `extract_from_text` as `filename_amount` / `filename_vendor`.
- **`docker-compose.yml`** — add `extra_hosts: ["host.docker.internal:host-gateway"]` and
  the new env vars to `web-application` (calls the LLM server) and `bid-tracking` (calls the
  olmOCR sidecar).

**Boundaries:** `LocalMLXClient` is a drop-in for `ClaudeClient` — `extract_from_text`'s
orchestration is backend-agnostic. The olmOCR sidecar is a pure PDF→markdown HTTP service.
Each unit is independently testable; the suite holds only HTTP clients (no MLX in-container).

## Data flow (per upload, live behind review)

```
web-app upload route
  ├─ filename_parser → {trade, vendor, amount, date}            (sync ~5ms)
  ├─ POST bid-tracking /bids/text-extract
  │     pdfplumber per page → if thin page & OLMOCR_URL set:
  │         POST pdf bytes → olmOCR sidecar → markdown          (sidecar fail → tesseract)
  ├─ BidExtractionService.extract_from_text(text, vendor_hint, project_hint,
  │                                          filename_amount, filename_vendor)
  │     backend=local → LocalMLXClient (vendor rule + no-think)
  │       try local → parse_and_postprocess → gate(JSON + trade + total_amount)
  │         escalate → SONNET if:  gate fail  OR  extracted total ≠ filename_amount (±$1)
  │                                              when filename_amount is known
  │         on local transport error/timeout → Claude(haiku) FALLBACK   (logged)
  │       returns {success, data, model_used: "local"|"sonnet"|"claude-fallback"}
  ├─ _merge_prefill(filename_fields, llm_fields)               (LLM wins; filename hints)
  └─ → browser review/edit → confirm → dual-write store
```

### Escalation & model selection
- **Primary local model:** `LOCAL_LLM_MODEL`, default the **fast** `Qwen3-30B-A3B-2507`
  (~12 s/doc) for interactive UX; big `Qwen3-32B` (no-think, ~56 s, higher accuracy)
  available via env for a batch path.
- **Escalation to Sonnet** on gate failure (the suite's existing required-field check) OR
  filename-amount mismatch (the load-bearing trigger the eval identified — these bids carry
  the amount in the filename). Reuses the existing Sonnet retry mechanism.
- **Vendor:** the vendor-attribution rule (validated 6-7→9/10) is appended to the local
  system prompt; the filename vendor is passed as a hint for the `flooring`-class docs where
  the bidder is not in the body.

### Fallback
- Local LLM transport failure/timeout → Claude (haiku) so uploads never break; `model_used="claude-fallback"`, fallback counter incremented.
- olmOCR sidecar failure → existing tesseract/pdfplumber path.

## Config (env vars — the suite's existing mechanism; pilot is OFF until set)

| var | default | meaning |
|---|---|---|
| `BID_EXTRACTION_BACKEND` | `claude` | `local` starts the pilot; `claude` reverts |
| `LOCAL_LLM_URL` | — | `http://host.docker.internal:<port>/v1` |
| `LOCAL_LLM_MODEL` | `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit` | local extraction model |
| `LOCAL_LLM_TIMEOUT_S` | e.g. 120 | per-call ceiling before fallback |
| `OLMOCR_URL` | — | unset → tesseract path unchanged |

## Observability

Reuse the suite's existing structured `llm_cost`/log boundary; add per extraction:
`model_used` (local/sonnet/claude-fallback), escalation reason, fallback flag. This makes
**cloud-call rate, escalation rate, and fallback rate** queryable — the metrics that prove
the savings and surface a sleeping-Mac/dead-server as a fallback spike (not broken uploads).

## Testing (TDD; no MLX in CI)

**Suite:**
- `LocalMLXClient.send_message` with mocked `httpx`: payload shape (system+messages,
  enable_thinking=False, vendor rule), text extraction from response, error → raises.
- `get_extraction_client` env selection (claude vs local).
- `extract_from_text` branch logic with a stub client: local-success; gate-fail→Sonnet;
  amount-mismatch→Sonnet; transport-error→Claude-fallback — assert `model_used` each.
- `text_extractor._extract_from_pdf` olmOCR branch with mocked sidecar: thin page→sidecar
  markdown; sidecar failure→tesseract.
- Reliability: simulate host-service-down → Claude fallback, logged, upload still 200.
- Integration smoke (marked/manual, needs host services): one real PDF end-to-end.

**joist-llm:**
- olmOCR sidecar route unit-tested with the blank-PDF fixture (the transcribe path is
  already covered).

## Rollout & reversibility

Default `BID_EXTRACTION_BACKEND=claude` → no behavior change until the pilot is switched on
per-deployment. Flip to `local` (with the URLs set + host services up) to pilot; flip back
to fully revert. Human review remains the safety net throughout.

## Out of scope (this cycle)

- The CLI bulk `sub_bid_ingest` path (separate; this targets the interactive upload).
- Always-olmOCR (only fires on thin pdfplumber pages; revisit if the production cloud-call
  rate is high on table-heavy trades — measured via `model_used`).
- A trade-confidence escalation signal and a non-filename fallback escalation trigger
  (follow-ups from the eval).
- Upstreaming the vendor rule + the `ensure_trade_allocations` null-amount fix to the suite
  proper (recommended, but tracked separately).
