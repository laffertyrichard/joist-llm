# HANDOFF — Next session: parse Dickmann sub_bids with olmOCR + dots.ocr

**Date:** 2026-06-05
**Branch:** `main` (all work merged & committed; working tree clean except pre-existing
`opencode.json` + two stray `docs/local-agent-*.md` that are not ours — leave them)
**Read first:** `docs/ocr-benchmark-findings.md` (the full benchmark verdict)

---

## One-paragraph context

We built a local-OCR benchmark suite (`benchmarks/run_ocr_mlx.py` + scorer/renderer/
eval-builder) and benchmarked 3 vision models against LlamaParse. **Verdict: olmOCR-7B
wins** — robust everywhere and *beats LlamaParse against verified truth on hard docs
(0.85 vs 0.72)*. **dots.ocr looked tied on the silver benchmark but is brittle: it
returns EMPTY output on non-standard/hand-drawn docs** (caught only by the gold
calibration). Kimi-VL hallucinates; dropped for OCR. Models are cached locally.

## Next-session goal (what the user asked for)

Do a **parse-only pass with BOTH olmOCR AND dots.ocr** over a single folder of real
vendor bids — the **Dickmann `sub_bids`** — and compare them head-to-head. This is the
first test on *actual bid documents* (the kind that feed the joist Bid Management UI),
and a real-world re-test of dots.ocr (does its empty-output brittleness show up on
these, or was it prompt-mismatch?).

- **Folder:** `training-data/2515R_dickmann_10116_e_relic_rock_rd/sub_bids/`
- **101 PDF sub-bids** (fire, tile, roofing, demo, pool, hvac, plumbing, countertops,
  shades, framing, …). Mostly 1–6 pages. Amount/date are in the filenames.
- **Note:** some filenames are `~`-prefixed (e.g. `~tile_vbs_…`, `~plumbing_…`,
  `~framing_…`) — likely superseded/working versions. **Decide whether to include or
  filter the `~` files** (14 `~`-files, 87 non-`~`; suggest excluding `~` for a clean 87-doc set).
  Filenames contain commas and spaces — quote paths.

## ⚠️ The blocker to solve FIRST

`sub_bids` is **not** a pipeline scope folder (`_SCOPE_FOLDERS = {contract_proposal,
bid_docs, arch_admin}` in `src/joist_llm/rag/extract.py:30`). Consequence:
- These 101 PDFs have **no LlamaParse silver labels**, are **not in
  `benchmarks/prompts/ocr_eval_manifest.json`**, and there's **no ground truth**.
- So `run_ocr_mlx.py` as-is **cannot target them** — it selects docs from the manifest
  and scores against silver. There is nothing to score against here.

**Therefore the first task is to add a parse-only path.** Recommended: a small flag/
mode on `run_ocr_mlx.py` (or a tiny sibling script) that:
1. takes a `--source-dir` (glob `*.pdf`, optionally skip `~*`),
2. for each PDF calls the EXISTING `transcribe_doc(model, source, prompt, dpi=…,
   max_side=…, max_pages=…, timeout_s=…)` (already in `run_ocr_mlx.py` — reuses the
   renderer + `run_vision_mlx.run_one`),
3. writes each model's markdown to a sidecar dir (reuse the `ocr-md-<ts>/` pattern),
4. **skips scoring** (no silver/gold), and
5. since there's no truth, **compare the two models to each other**: run `fact_f1`
   (from `benchmarks/ocr_scorer.py`) on `olmOCR_md` vs `dots.ocr_md` per doc to
   quantify agreement, and flag docs where **dots.ocr produced empty/near-empty**
   (the known failure mode — `len(md.strip()) < 50`).

This is ~30–40 lines; the pieces (`transcribe_doc`, `render_pdf_to_pngs`, `fact_f1`,
`is_renderable`) all exist and are tested. TDD a `parse_folder`/`select` helper.

## What "good" looks like — the target bid schema (from the user's joist UI screenshots)

The eventual goal is OCR markdown → **structured bid object** rendered in joist Bid
Management. The parsed markdown must be rich enough to populate these fields (this is
the driver-2 extraction target; for THIS test, eyeball whether each model's markdown
*contains* them):

- **Vendor** (e.g. "Dark Energy & Automation Inc"), **Trade** (e.g. Electrical)
- **Amount** (e.g. $78,030), **Date** (e.g. Aug 18, 2025), **Status**
- **Payment Terms** (free-text, e.g. "Monthly invoicing, payment due 7 days…, 1.5%
  late charge…")
- **Scope Summary** (1–2 sentence free-text)
- **Line Items table:** Description · Quantity (e.g. "1 EA", "77 EA") · Unit Price ·
  Amount · Trade. (e.g. "Supply and install (1) 15amp 220v circuit", "(77) Downlights",
  "Supply and install wiring for (1) air-handler connection")
- **Inclusions** (list) and **Exclusions** (list)

So the comparison question is: **which model's markdown best preserves line-item
tables, quantities, amounts, and the inclusions/exclusions lists** — that's what makes
downstream field extraction possible. (The screenshot example was a different project,
"Bauer Remodel" / 77 bids total — it just illustrates the schema.)

## Environment / ready-state (verified this session)

- `MLX_VLM_PYTHON` = `/Users/mccully/.local/share/uv/tools/mlx-vlm/bin/python` (present)
- Cached models: `mlx-community/olmOCR-7B-0725-8bit` (9.5 GB),
  `mlx-community/dots.ocr-8bit` (4.4 GB), `mlx-community/Kimi-VL-A3B-Thinking-2506-6bit`
- 64 GB RAM; run one model at a time (subprocess-per-page worker already isolates).
- Suite tests green: `python3 -m pytest tests/test_ocr_*.py -m "not slow"` (24 pass).
- `run_ocr_mlx.py` already has: `transcribe_doc`, `score_doc` (page-fraction aware),
  `is_renderable` (PDF-only guard), `select_docs` (`--ids`/`--tier`), per-doc error
  isolation, crash-safe incremental writes, transcript sidecars (`ocr-md-<ts>/`).

## dots.ocr caveat to test deliberately

dots.ocr returned empty on 3/4 hard docs *as integrated via our generic worker +
`ocr_extract.txt` prompt*. It ships a **specific native prompt/chat template** — the
empty outputs may be a prompt mismatch, not incapacity. **Next session: if dots.ocr
goes empty on sub_bids too, try its native prompt before concluding.** olmOCR needed no
special-casing.

## Suggested first commands (after building the parse-only mode)

```bash
DIR="training-data/2515R_dickmann_10116_e_relic_rock_rd/sub_bids"
# olmOCR (favorite)
python3 benchmarks/run_ocr_mlx.py --parse-dir "$DIR" --model mlx-community/olmOCR-7B-0725-8bit --max-pages 8 --skip-tilde
# dots.ocr (re-test brittleness)
python3 benchmarks/run_ocr_mlx.py --parse-dir "$DIR" --model mlx-community/dots.ocr-8bit --max-pages 8 --skip-tilde
# then: fact_f1(olm_md, dots_md) per doc + count dots.ocr empties
```
(Flag names are a suggestion — implement to taste; `--parse-dir` + `--skip-tilde`.)

## Open follow-ups (backlog, not next-session)

- Widen the gold set (n≈5 now) to firm up olmOCR-beats-LlamaParse.
- Build the high-DPI **tiling** pass for dense large-format sheets (`006-A6`-class) —
  every parser (cloud + local) fails them at page scale.
- Driver-2: markdown → the structured bid schema above (separate spec/plan cycle).
- Pilot olmOCR as the `--reparse-empty` parser in `scripts/parse_documents.py`.

## Task tracker state
GSD/Task list: Tasks 1–5 complete; Task 6 (benchmark run) effectively complete with
findings; this handoff opens the Dickmann sub_bids parse-test as the next unit of work.
