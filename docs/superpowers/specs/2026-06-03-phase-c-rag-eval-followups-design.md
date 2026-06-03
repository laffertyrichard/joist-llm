# Phase C Follow-Ups: Eval-Set Builder + RAG Index — Design

**Date:** 2026-06-03
**Status:** Design — approved, pending spec review
**Owner:** McCully
**Parent spec:** `docs/superpowers/specs/2026-06-03-construction-domain-accuracy-c-first-design.md`
**Builds on:** the Phase C foundation (`joist_llm.domain` — units parser, canonical catalog, sub-bid priors), merged to `main`.

## Purpose

The Phase C foundation shipped the deterministic data layer. Two follow-ups were
deliberately deferred to their own plans; this doc records their design and the
decisions the parent spec left open. They are **two independent subsystems → two
independent plans**, sharing nothing at runtime:

1. **Eval-set builder** (parent spec, Phase A step 1) — sequenced **first**. The
   parent spec calls it "independently essential… the only way to measure domain
   accuracy at all, including C's impact."
2. **RAG index** (parent spec, Phase C step 3).

Both follow the foundation's discipline: pure logic separated from I/O, fully
unit-testable with `tmp_path` + stubs, artifacts under the gitignored
`training-data/_derived/`, no network in tests.

## Resolved open decisions (from the parent spec)

| Decision | Resolution |
|---|---|
| Embedding model | **sentence-transformers on MPS**, default `BAAI/bge-small-en-v1.5` |
| Vector store | **sqlite-vec**, tables in the existing `construction.db` |
| RAG corpus scope (v1) | `contract_proposal` + `bid_docs` + `arch_admin` folders only |
| Eval-set scope (v1) | Structured-sheet pairs only (~690); scope-from-PDF stays deferred to A |
| Plan boundary | Tested local APIs; opencode wiring + live-model eval runner are thin follow-ups |
| Document parsing | **LlamaParse** (cloud) primary + local `pypdf` fallback, cached |

### Privacy amendment to the parent spec

The parent spec's "fully local (no cloud); no client PII reaches git" principle is
**amended for document parsing only**: client documents (proposals, contracts,
specs — and their client-name/address-bearing paths) egress to LlamaIndex's
LlamaParse cloud for parsing. This is an accepted, deliberate tradeoff for parse
quality. Storage and model serving remain fully local; no client PII reaches **git**
(all artifacts stay under the gitignored `_derived/`). The parent spec's data-layer
and "Open decisions" lines are updated to match.

---

## Plan 1 — Eval-set builder (sequenced first)

**Goal:** turn the ~690 structured scope→output rows (sheet types `takeoff`,
`scope_price`, `materials`) into a frozen, unit-validated, deduped held-out
`eval.jsonl`, plus a pure scorer. Fully deterministic; no model required.

**New `joist_llm.eval` subpackage** (mirrors `joist_llm.domain`'s logic/IO split):

- `schema.py` — Pydantic models:
  - `EvalItem {id, source_project, sheet_type, scope, quantity, unit, unit_inches, price, raw}`
  - `EvalPrediction {quantity, unit, price}` (what a model-under-test emits)
  - `Scorecard {unit_ok, qty_ok, price_ok}`
- `sheets.py` — detect the three trainable sheet types and extract scope→output
  rows. **Reuses** the proven `SHEET_SIGNATURES` / `classify_sheet` logic from
  `scripts/inventory_training_data.py` (lifted into the package, openpyxl-based for
  consistency with `domain.catalog` — not reinvented). Explicitly ignores
  `cost_catalog` sheets (those are the retrieval layer, not pairs).
- `dataset.py` — `build_eval_set(root, out)`:
  1. walk project folders → trainable sheets → candidate rows (scope + qty/unit/price),
  2. **validate via `joist_llm.domain.parse_dimension`**: drop/flag rows whose
     dimensional cell is present but unparseable — guarantees clean gold labels,
  3. dedup by normalized scope (+ sheet_type),
  4. write `eval.jsonl` + `eval_manifest.json` (counts by type, n_dropped,
     content checksum for reproducibility),
  to `training-data/_derived/eval/` (gitignored).
- `scorer.py` — pure `score(prediction, expected) -> Scorecard`:
  - **unit_ok**: dimensional cells compared in inches via `parse_dimension` (the
    6"-bug oracle); non-dimensional UOM (SF/LF/EA…) compared as normalized
    exact-match.
  - **qty_ok**: `abs(pred.quantity - exp.quantity) / exp.quantity <= qty_tol`
    (default 0.01).
  - **price_ok**: same relative-tolerance form (default 0.05). `None` expected
    fields are scored as not-applicable, not failures.
- `scripts/build_eval_set.py` — CLI: `--root`, `--out`; prints counts + checksum.

**Tests** (`tests/eval/`, tmp_path + openpyxl fixtures):
sheet detection (takeoff/scope_price/materials picked, cost_catalog ignored);
row→`EvalItem` extraction; unit-validation drops a garbage-unit row; dedup
collapses identical scope; scorer branches (6" vs 0.5′ unit match passes, mismatched
unit fails, qty/price tolerance boundaries, None handling); end-to-end
`build_eval_set` over a tmp project → N items + manifest.

**Out of scope:** scope-from-PDF extraction, sub-bid pairs, a live-model runner.

---

## Plan 2 — RAG index

**Goal:** a local semantic index over proposals/bid-docs/arch-specs exposing
`retrieve(query) -> top-k chunks with provenance`. sqlite-vec in `construction.db`,
sentence-transformers/MPS embeddings, LlamaParse-parsed text.

### Two-stage, quota-safe pipeline

**Stage 1 — parse (networked, quota-metered, run deliberately):**
`scripts/parse_documents.py`
- `Parser` protocol: `LlamaParseParser` (cloud) + `PypdfParser` / python-docx
  (local fallback). Dependency-injected so tests never touch the network.
- For each in-scope PDF: skip if already cached; else LlamaParse → write markdown to
  durable **`training-data/_derived/rag_parsed/<project>/<doc>.md`** (gitignored).
  Fall back to `pypdf` on failure / offline / quota-exhausted. docx parsed locally
  (saves quota).
- **Quota guardrails** (metering assumed per-page, 20k first month / 10k after):
  - `--estimate` dry-run counts pages **before** spending, for confirmation,
  - `--max-pages` hard budget cap; stops cleanly when hit,
  - running pages-consumed tally printed,
  - **never re-parses a cached doc** (idempotent),
  - API key via `LLAMA_CLOUD_API_KEY` env var; never committed.

**Stage 2+3 — index (local, freely re-runnable, zero quota):**
`scripts/build_rag_index.py`
- `extract.py` — chunk cached markdown: char-window (~1000 chars, ~150 overlap;
  deterministic, dep-free). (Stage-1 parsing also lives here behind the `Parser`
  protocol.)
- `embed.py` — `Embedder` protocol + `SentenceTransformerEmbedder` (lazy-load, MPS,
  default `BAAI/bge-small-en-v1.5`). DI'd so tests use a deterministic
  `StubEmbedder` (hash-based vectors) — no model download, no MPS in CI.
- `index.py` — sqlite-vec schema in `construction.db`: `rag_chunks (id, project,
  source_path, ordinal, text)` + `rag_vec USING vec0(embedding float[N])`
  (rowid-aligned; `N` = the embedder's dimension, taken from `embedder.dim` — 384
  for `bge-small-en-v1.5`, so the schema isn't hard-coded to one model).
  `build_index(parsed_root, db, embedder)` chunks→embeds→inserts;
  `retrieve(db, query, embedder, k) -> [{text, project, source_path, score}]`.
  Manages only `rag_*` tables — never touches `catalog`/`subbid_priors`.

### Corpus & deps
- Scope filter: parent folder in `{contract_proposal, bid_docs, arch_admin}`; file
  types pdf + docx (no `.msg` in v1).
- New `rag` optional-deps group: `llama-parse`, `pypdf`, `python-docx`,
  `sentence-transformers`, `sqlite-vec`.

**Tests** (`tests/rag/`, tmp_path + StubEmbedder + a local/stub parser):
extraction/chunking incl. overlap; `Parser` fallback path (LlamaParse stub fails →
pypdf); cache idempotence (cached doc not re-parsed); index build + `retrieve()`
returns the nearest chunk by cosine; provenance round-trips. A real-embedder /
real-LlamaParse test is `skipif` deps/key unavailable.

**Out of scope:** wiring `retrieve()` into opencode agent tools; a live-model eval
runner; fuzzy catalog dedup; vision/BIM.

---

## Sequencing

1. **Eval-set builder** first (it measures everything, including RAG's impact).
2. **RAG index** second.

Each is an independent plan → execution cycle, following the foundation's pattern
(TDD, atomic commits, ruff line-length 99, Pydantic v2, gitignored `_derived/`).
