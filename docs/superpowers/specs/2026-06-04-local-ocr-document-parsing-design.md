# Local OCR / Document Parsing Benchmark — Design (vision stage)

**Date:** 2026-06-04
**Status:** APPROVED design — ready for implementation plan.
**Supersedes the open questions in:** `2026-06-03-local-ocr-document-parsing-SEED.md`
**Scope of this spec:** Driver 1 only (pixels→markdown, replacing LlamaParse v2).
Driver 2 (suite Claude text→fields) is explicitly deferred to its own cycle.

---

## Goal

Benchmark **local vision/OCR-capable models** as a drop-in replacement for
**LlamaParse v2** (cloud agentic OCR) on the joist-llm RAG corpus
(`scripts/parse_documents.py` → `LlamaParseParser`). Two payoffs:

1. **Cost + privacy.** Kill the per-page LlamaParse spend *and* the client-doc
   upload to LlamaIndex's cloud.
2. **Training-data flywheel.** Every locally-parsed doc becomes training/eval
   data; the existing LlamaParse outputs are silver labels.

## Scope decision (and why)

The seed framed a *unified* project across two cloud cost drivers. Investigation
during brainstorming found a hard asymmetry that scopes the **first** spec to the
vision stage only:

| Driver | Labels in joist-llm? | Deployable here? |
|---|---|---|
| 1 — LlamaParse → pixels→markdown | **Yes** — 2,696 `rag_parsed/*.md` silver labels | **Yes** — this repo |
| 2 — suite Claude → text→fields | **No** — labels live only in the read-only suite | **No** — target repo is read-only |

Driver 1 is the *true* OCR work, carries the privacy leak, has its labels in this
repo, and lands a replacement in a repo we can write to. Driver 2 has no in-repo
label corpus and nowhere to deploy. **First spec = driver 1. Driver 2 deferred.**

## Non-goals (YAGNI)

- Driver 2 (text→fields) — separate spec/plan cycle later.
- Full-corpus scoring of all 2,696 docs — infeasible at VLM speed (25–35 s/page).
- Downstream RAG-retrieval scoring as the primary metric — finalist-only tier-2.
- pymupdf — AGPL; `pypdfium2` (already installed) is the renderer.

---

## Architecture

The OCR-suite **extends** the existing `benchmarks/run_vision_mlx.py` infrastructure
(MLX-VLM subprocess worker, per-call timeout/kill, image downscale) rather than
starting from scratch. New pieces: PDF rasterization, a silver-label loader, the
eval-set builder, and the field-agreement scorer.

| Component | File | Role |
|---|---|---|
| **Renderer** | `benchmarks/ocr_render.py` | PDF page → PNG at OCR-grade DPI (~200) via **pypdfium2**. One page per image; tile pages whose long side exceeds the memory-safe ceiling. |
| **Eval-set builder** | `benchmarks/build_ocr_eval_set.py` | Recompute the OCR-hard subset via a fresh local `PypdfParser` scan, draw the stratified sample, select the gold-anchor list → writes `benchmarks/prompts/ocr_eval_manifest.json`. |
| **Runner** | `benchmarks/run_ocr_mlx.py` | Reuses `MLX_VLM_PYTHON`, `_mlx_vlm_worker.py` (per-call subprocess kill/timeout), `resize_image`. Per doc: render pages → VLM(OCR prompt) per page → join markdown → score. |
| **Scorer** | `benchmarks/ocr_scorer.py` | Field/content agreement (primary) + markdown similarity (diagnostic). Pure, dependency-light, unit-tested. |
| **Silver loader** | (in scorer/runner) | Maps a source doc to its `rag_parsed/<rel path>.md` LlamaParse output via the same `_cache_path` logic in `rag/extract.py`. |
| **Results** | `benchmarks/results/ocr-suite-mlx-<ts>.json` | Same shape/convention as the vision/reasoning suites. |

### Data flow

```
source PDF
  → render pages @DPI (pypdfium2)
  → [per page: subprocess → MLX-VLM(OCR prompt) → page markdown]   # one page = bounded peak memory
  → join page markdown → local_md
  → fact_extract(local_md)  vs  fact_extract(silver_md)
  → F1 agreement score
  → aggregate per model × eval tier  →  results JSON
```

---

## Metric (the crux)

Naive markdown-similarity vs LlamaParse rewards *mimicking* LlamaParse, **including
its OCR errors** — a local model that is more accurate on a scanned page scores
worse precisely on the OCR-hard docs. We avoid that trap:

### Primary — field/content agreement

A deterministic extractor pulls a normalized **fact bag** from any markdown string:
- numbers (currency, measurements, quantities),
- dates,
- significant alphanumeric tokens / table cells.

Score = **F1 between the local fact-set and the silver fact-set**. This is robust
to formatting churn and reordering, and is not hostage to LlamaParse's exact prose.
(It also previews driver-2: the fact bag is the raw material a field extractor
would consume.)

### Gold anchor (~25 hand-verified docs) — required, not a nicety

A small human-verified gold set spanning folder types (including OCR-hard cases).
Score **both** LlamaParse *and* each local model against gold. This:
1. validates whether silver-agreement is even a valid proxy (does high
   agreement-to-silver track agreement-to-truth?), and
2. surfaces cases where a local model **beats** the noisy silver label.

### Tier-2 (finalist-only, deferred by default)

Downstream RAG-retrieval quality reusing `training-data/_derived/eval/eval.jsonl`:
does a locally-parsed doc answer the chat eval questions as well as the
LlamaParse-parsed one? Run only when finalists are close on the primary metric.

---

## Eval set (tiered)

Full-corpus is infeasible; the eval set is tiered to bound runtime while covering
what actually drives the replace/keep decision. Sizes are pinned by
`build_ocr_eval_set.py`; the OCR-hard count comes from a fresh `PypdfParser` scan
of all in-scope sources (the pypdf-empty / LlamaParse-filled set).

- **Tier A — gold anchor (~25 docs):** hand-verified markdown, spanning
  `contract_proposal` / `bid_docs` / `arch_admin` and including OCR-hard cases.
- **Tier B — OCR-hard subset:** every doc where local pypdf extracts ~nothing but
  LlamaParse produced content — the cases that justify cloud OCR at all.
  **Measured this session: 505 docs** (of 2,702 in-scope sources, ~19%),
  distributed `bid_docs` 351 / `arch_admin` 125 / `contract_proposal` 29.
  At VLM speed (25–35 s/page) 505 multi-page docs is itself a heavy run per model
  — several entries are full blueprint sets. The plan therefore applies an
  **explicit per-model page/doc budget to Tier B** (e.g. all 29 contract_proposal +
  a capped stratified draw from bid_docs/arch_admin), and **logs exactly what was
  capped** — no silent truncation. The full 505-doc list is reproducible from the
  manifest builder.
- **Tier C — stratified sample (~K text-layer docs):** stratified by folder type ×
  document length, for breadth across the easy majority.

The 5 docs that are empty even after LlamaParse (fully-failed silver) are excluded
from silver-scored tiers and are gold-eligible only. The **26 source PDFs that
pypdf could not open at all** (parse errors during the scan) are likewise excluded
from automated silver scoring and flagged for manual triage — they are neither
clean text-layer nor cleanly OCR-hard.

---

## Models

Roster spans both families; the spec proposes, the plan validates each with a
**one-doc smoke test** before any full run, gated on MLX-build availability and the
memory ceiling:

- **Dedicated document-OCR:** olmOCR-class, dots.ocr-class (purpose-built for
  page→markdown).
- **General VLMs proven to fit memory:** Kimi-VL-A3B-Thinking (the vision-suite
  default MoE), optionally a Qwen-VL variant.

**Memory:** one page per subprocess bounds peak memory to a single rendered page
rather than a whole document; every cell records `peak_gb` against the ~61 GB OOM
ceiling shared with the chat/coding MLX servers. The earlier `qwen2.5vl:7b` warning
(52 GB, 25–35 s/image at native res, hung on complex drawings) is the cautionary
baseline — viability is measured, not assumed.

---

## Error handling

Reuse the established vision-suite cells:
- subprocess `TIMEOUT` → failure cell; non-zero exit → failure cell with captured
  stderr tail; missing result line → failure cell.
- A doc whose every page fails → score 0 and flagged (not silently dropped).
- Thinking-model handling (post-`◁/think▷` answer only, truncated-think = failure)
  carries over for any reasoning-style VLM.

---

## Testing

Per project preferences (integration over mocked; `pytest` with fixtures /
parametrize; `ruff`):

- **Scorer unit tests** (`tests/`): parametrized fact-extractor + F1 over crafted
  markdown pairs — identical, reordered, numeric-diff, table-churn, and a
  silver-noisier-than-local case proving the metric rewards truth over mimicry.
- **Renderer test:** a known multi-page PDF renders the expected page count at the
  target DPI.
- **Runner integration smoke test:** one OCR-hard doc end-to-end
  (render → model → score) produces a well-formed result row.

---

## Implementation Notes (for the plan)

- **Renderer dependency:** `pypdfium2` is already installed (pure-wheel, no system
  deps). `pdf2image` is present too but needs poppler — prefer pypdfium2.
- **OCR-hard N:** measured this session by a fresh `PypdfParser` scan over all
  2,702 in-scope sources → **505 OCR-hard, 26 unreadable, ~2,171 text-layer**.
  `build_ocr_eval_set.py` reproduces this deterministically and writes the manifest.
- **OCR prompt:** finalize a page→markdown OCR instruction (preserve tables,
  headings, numbers); store under `benchmarks/prompts/ocr_extract.txt`.
- **Silver path mapping:** reuse `rag/extract.py::_cache_path` semantics so a
  source doc resolves to exactly its silver markdown (handles stem collisions).
- **Open verification for the plan:** confirm mlx-vlm builds exist for the chosen
  dedicated-OCR models; if a model has no MLX build, drop it from the roster with a
  logged note (no silent omission).

---

## Entry points traced (read-only)

- `joist-llm`: `scripts/parse_documents.py`, `src/joist_llm/rag/extract.py`
  (`LlamaParseParser`, `find_empty_cached`, `_cache_path`, `reparse_empty`),
  `benchmarks/run_vision_mlx.py`, `benchmarks/_mlx_vlm_worker.py`,
  `benchmarks/run_benchmarks.py` (`score_extraction`, `load_manifest`).
- `mccully-construction-suite` (NO writes — deferred driver 2): entry points noted
  in the seed for the future cycle, not touched here.
