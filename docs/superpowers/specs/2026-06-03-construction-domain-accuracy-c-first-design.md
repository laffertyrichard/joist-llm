# Construction-Domain Accuracy: Retrieval + Tools First, Fine-Tune Later

**Date:** 2026-06-03
**Status:** Design — approved direction, pending spec review
**Owner:** McCully

## Problem

Local models on the 64 GB M4 make domain errors we've measured: unit/dimension
mis-parsing (the `6"`-as-feet 12× bug), chained-arithmetic failures (bid math),
and no grounded source for construction pricing or spec lookups. The original
instinct was to fine-tune (LoRA) a model into domain competence.

## Why fine-tuning is *not* the first move (evidence)

An inventory of all 40 project folders (`scripts/inventory_training_data.py`,
outputs under `training-data/_inventory*/`) found:

| Signal | Count (40 projects) | Use |
|---|---|---|
| Directly-trainable scope→output pairs | **~690 (candidate, pre-dedup)** | Eval set + later seed LoRA |
| Sub-bid cost records (trade/vendor/amount/date) | ~2,517 | Cost retrieval (C) |
| Cost-catalog rows | ~64,604 (~100+ near-dup copies) | Dedupe → canonical catalog (C) |
| Raw docs / vision / audio | thousands | RAG (C) / future vision |

**~690 candidate pairs is far too few to fine-tune a 27B model into domain
mastery** (and the clean count after dedup/quality-filter is lower). But the data
is *rich for retrieval*. So the value today is on the retrieval/tools side, not the
weights side. The warranty-phase projects (13 of the 40) are the same construction
data, not a new trainable category.

## Approach: C first, A later (the approved A+C split, sequenced by data readiness)

`C` = the carve-outs a tool or retrieval solves better than weights.
`A` = the weight-tuning, gated on first manufacturing enough supervised data.

### Phase C — Retrieval + deterministic tools (now)

Local storage + serving (no platform-DB coupling): local files + SQLite + a local
vector store, served alongside the existing MLX stack. **Amended 2026-06-03:**
document *parsing* may use LlamaParse (cloud) — client docs egress to LlamaIndex,
an accepted tradeoff for parse quality (see
`2026-06-03-phase-c-rag-eval-followups-design.md`). No client PII reaches **git**:
all artifacts stay under the gitignored `_derived/`.

1. **Canonical cost catalog.** Dedupe the ~64.6k near-duplicate catalog rows into
   one `item → cost_low/high + unit + markup` table (SQLite). Single source of
   truth for pricing lookups. Handles the duplication problem outright.
2. **Sub-bid cost reference.** Parse the ~2,517 sub-bid filenames
   (`trade/vendor/amount/date`, dropping `~`-superseded and resolving `co*/rev`
   chains to the latest) into `trade → recent bid priors` (SQLite). Scope-from-PDF
   extraction is deferred to A.
3. **RAG index.** Local embeddings over the doc corpus (specs, proposals) in a
   local vector store (e.g. sqlite-vec or LanceDB) for retrieval-augmented answers.
4. **Deterministic tools.** A unit/dimension parser (eliminates the `6"` bug *and*
   doubles as the training-label validator) and the arithmetic route (`@arith`
   think-ON, already specced in `docs/local-agent-thinking-guard.md`).

Wired into the opencode agents as tools/retrieval, preserving the think-ON guard.

### Phase A — Eval set + pair-manufacturing → seed LoRA (later)

1. **Held-out construction eval set** built *during C* from the ~690 candidate
   pairs (deduped, unit-tool-validated). This is A's first deliverable and is
   independently essential — it is the only way to measure domain accuracy at all,
   including C's impact.
2. **Pair-manufacturing pipeline** to grow the set past a few thousand:
   LLM-assisted scope→amount extraction from sub-bid PDFs; synthetic Q&A from the
   canonical catalog/specs, generated then tool/human-verified.
3. **Seed LoRA** on dense `Qwen3.6-27B` (confirmed trainable in `mlx_lm 0.31.3`:
   `model_type qwen3_5`) → eval vs the domain set *and* the general benchmark
   suites (regression guard) → port the recipe to the `35B-A3B` MoE
   (`qwen3_5_moe`, `LoRASwitchLinear` present). **Trigger gate:** only once clean
   pairs cross ~2–3k.

## Data layer (Phase C storage)

- **`catalog`** (SQLite): `item, cost_low, cost_high, unit, markup, source_project, ...`
  — deduped to canonical rows.
- **`subbid_priors`** (SQLite): `trade, vendor, amount, bid_date, revision_of, superseded`.
- **Vector store** (local, e.g. sqlite-vec/LanceDB): doc chunks + local embeddings.
- All artifacts live under a gitignored data dir; no client PII reaches git.

## Sequencing & gates

- C ships and delivers value independently of A.
- The eval set is built early (during C) because C needs it to prove impact.
- LoRA (A step 3) does not start until the pair count crosses the ~2–3k gate.

## Success criteria

- **C:** measurable error reduction on the held-out eval set; **zero `6"`-class
  unit errors** (guaranteed by the deterministic parser); grounded catalog/sub-bid
  answers replace ungrounded guesses.
- **A:** a trusted eval set exists; the seed LoRA shows domain lift with no material
  regression on the general cleanup/reasoning/codegen suites.

## Out of scope (YAGNI)

- No fine-tune now.
- No training on raw bid/cost amounts (project-specific; retrieval, not weights).
- No vision/BIM pipeline yet (drawings, Revit, IFC are a future effort).
- Tool-call reliability (whole-file Write) is a separate concern, not this work.

## Open decisions / risks

- **Embedding model choice** — RESOLVED: sentence-transformers on MPS
  (`BAAI/bge-small-en-v1.5`). See the RAG/eval follow-ups design.
- **Vector store** — RESOLVED: sqlite-vec, tables in the existing `construction.db`.
- **Document parsing** — RESOLVED: LlamaParse (cloud) primary + local `pypdf`
  fallback, cached under `_derived/rag_parsed/` (see privacy amendment above).
- **Catalog dedup key**: exact item-name match vs fuzzy — needs a spike on real rows.
  (Foundation shipped exact-match; fuzzy remains a future spike.)
- **Risk:** pair-manufacturing may not reach ~2–3k clean pairs cheaply; if so, A
  stays at "eval set only" and C carries the outcome. That is an acceptable landing.
