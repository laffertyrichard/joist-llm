# Local OCR / Document Parsing — Project SEED (not yet brainstormed)

**Date:** 2026-06-03
**Status:** CAPTURED — needs its own full brainstorm → spec → plan cycle.
**Sequencing decision:** Park here. Finish the RAG-grounded-chat plan first
(`2026-06-03-rag-grounded-joist-chat-design.md`), then brainstorm this.
**Scope decision:** **Unified** — one local OCR/parsing capability targeting *both*
cloud cost drivers below.

> This is a seed, not a design. It records the idea, the concrete hooks already in
> the codebase, and the open questions — so the future brainstorm starts warm.
> Do not implement from this document.

---

## The idea

Benchmark **local vision/OCR-capable models** as a replacement for the cloud
document parsers. Two payoffs:
1. **Cost** — kill the per-page cloud spend (the original "big cost driver").
2. **Training-data flywheel** — every doc a local model parses becomes
   training/eval data; the existing cloud outputs serve as silver labels.

## The two cloud cost drivers (unified target)

| # | Where | Parser | Nature | Notes |
|---|-------|--------|--------|-------|
| 1 | `joist-llm` RAG corpus | **LlamaParse v2 (cloud, agentic OCR)** | True image/OCR | `scripts/parse_documents.py` — "spends LlamaParse quota and sends client docs to the cloud." Cost **and** privacy leak. |
| 2 | `mccully-construction-suite` | **Claude (text, no vision)** | Text-extraction after a text-layer parse | `claude_client.py` has no image path. Entry point to confirm: `analytics-intelligence/src/extraction/client_proposal_extractor.py` + `scripts/phase17_ingest_proposal.py`. |

Implication: "OCR" splits into two sub-capabilities — **(a) pixels→markdown**
(replaces LlamaParse, needs a *vision* model) and **(b) markdown/text→structured
fields** (replaces suite Claude, a *text* model — overlaps the chat project's stack).
The unified project likely benchmarks both stages.

## Free assets already in the repo (the gold set)

- **~2,696 docs already parsed** by LlamaParse → `training-data/_derived/rag_parsed/`.
  These are **silver labels** for scoring a local parser.
- **The known image-only/scanned subset** that pypdf left empty — the OCR-*hard*
  cases, already identified by the `--reparse-empty` logic
  (`src/joist_llm/rag/extract.py:136`). A pre-labeled hard-eval set, free.
- **Existing benchmark harness** — `benchmarks/` (cleanup-suite, reasoning-suite)
  with an established scorer/runner pattern. The OCR-suite slots in beside them.

## Candidate models (different axis than the text benchmarks)

Needs **vision-capable** local models — NOT the Qwen3.x text models benchmarked so
far. Starting candidates: Qwen2.5-VL family, and whatever MLX vision builds exist.
Note the earlier finding that `qwen2.5vl:7b` was a memory/latency hog (52 GB VRAM,
25–35 s/image, hung on complex drawings — `docs/model-directory.md:107`) — so
viability is an open question, not a given.

## Open design questions (for the brainstorm)

1. **Metric.** Raw markdown fidelity vs. field-extraction accuracy vs. *downstream
   RAG-retrieval quality* (does a doc parsed locally answer questions as well?).
   The last is the most honest end-to-end metric and reuses the chat project.
2. **Silver-label imperfection.** LlamaParse output is not ground truth. Need a
   small human-verified gold subset to calibrate, or a label-agnostic metric.
3. **Two-stage vs. one.** Benchmark pixels→markdown and text→fields separately, or
   one end-to-end score?
4. **Memory budget.** Vision models + the chat/coding MLX servers vs. the 64 GB /
   ~61 GB OOM ceiling (same constraint as the chat project, §8 there).
5. **Privacy framing.** Local parsing also removes the client-doc cloud upload —
   may be a bigger driver than $ for client confidentiality.

## Entry points to trace (read-only) when this starts

- `joist-llm`: `scripts/parse_documents.py`, `src/joist_llm/rag/extract.py`
  (`LlamaParseParser`, empty-detection / `--reparse-empty`), `benchmarks/` runners.
- `suite` (no writes): `analytics-intelligence/src/extraction/client_proposal_extractor.py`,
  `analytics-intelligence/scripts/phase17_ingest_proposal.py`,
  `document-intelligence-pipeline/` (research-stage, no prod system yet).
