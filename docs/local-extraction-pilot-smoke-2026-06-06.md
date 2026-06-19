# Local-extraction pilot — host-side smoke (2026-06-06)

Automated host-side validation of the wiring (T9), run on the Mac host. The Docker-network
(`host.docker.internal`) and browser-UI legs still need a manual run on the live machine —
this covers everything else against **real models**.

## Setup
- LLM server: `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit` on `127.0.0.1:7100` (the pilot fast default)
- olmOCR sidecar: `mlx-community/olmOCR-7B-0725-8bit` on `127.0.0.1:7200`
- Both launched via `scripts/local_extraction_services.sh` (after the two fixes below).

## Smoke #1 — olmOCR sidecar (POST /ocr, real PDF)
`castconcrete_arch_concrete_3423_8,296.00_…pdf` → **HTTP 200 in 26 s**, 601 chars of
markdown containing the line-item table and `$8,296.00` (matches the prior OCR benchmark
output for this doc). The FastAPI wrapper + real olmOCR model work end-to-end.

## Smoke #2 — real suite extraction path (backend=local → LocalMLXClient → live LLM)
Ran the suite's `BidExtractionService.extract_from_text` (env `BID_EXTRACTION_BACKEND=local`,
`LOCAL_LLM_URL=…:7100/v1`) on chimney's olmOCR markdown:
- `model_used: local`, `success: True` — served locally, **no cloud call**
- `vendor_name: Arizona Fire Features` — the **vendor-attribution fix works** (this doc
  returned "McCully Construction" before the rule)
- `total_amount: 27375.0` (exact), `trade: specialty`, 2 line items, 4 exclusions

## Two deployment bugs the smoke caught (fixed)
1. Launch script ran the sidecar in the **mlx-vlm tool env** (lacks `pypdfium2`) → crashed on
   import. Fixed: run the sidecar in the main repo env (`python3`); the mlx-vlm vision worker
   is still spawned as a subprocess by `transcribe_doc`.
2. `run_ocr_mlx` imported `_stratified` (→ `build_ocr_eval_set` → `joist_llm.rag`) at module
   top, dragging `joist_llm` into `transcribe_doc`'s import path. Made it lazy inside `main()`.
(Both in commit `45cae9e`.)

## Still pending (needs the live machine, interactive)
- `docker compose up` with `BID_EXTRACTION_BACKEND=local OLMOCR_URL=http://host.docker.internal:7200`
  and a real upload through the Joist UI → confirm the review modal + `model_used` in logs.
- Network-pull test → confirm `model_used=claude-fallback` (needs `ANTHROPIC_API_KEY` set).
  The fallback *routing* is unit-tested; the live Claude fallback needs a key.
