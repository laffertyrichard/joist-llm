# Phase C Follow-Up — Targeted LlamaParse Re-Parse of Empty (Unextractable) Docs — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** After the local pypdf pass, a meaningful share of in-scope docs (~25–30% — image-only drawings, scanned/signed/redlined PDFs, photo spec sheets) cached as **near-empty markdown** because pypdf has no OCR. This plan adds a **targeted, quota-aware re-parse of only those empty docs** via LlamaParse cloud (which OCRs scans), overwriting the empty cache entries in place, then rebuilds the index. It reuses the existing two-stage architecture and the idempotent cache; pypdf-handled docs are never re-sent.

**Why a separate pass:** `parse_documents` skips any doc whose cache file already exists — and the empties *do* exist (as ~2-byte `.md` files), so a plain `--parser llamaparse` run would skip them as `skipped_cached`. We need to detect "cached-but-empty" and re-parse exactly those.

**Privacy/cost:** This pass **uploads client docs to LlamaIndex's cloud and spends LlamaParse quota** — the accepted, recorded tradeoff. Critically: the empties are page-heavy (a single `Original Drawings ... full set.pdf` can be dozens of pages), so **few files can be a large page spend.** Always `--estimate` the empties' page total and cap with `--max-pages` before a metered run.

**Tech stack:** unchanged (`llama-parse`, `pypdf`/`python-docx`, `sqlite-vec`, `sentence-transformers`/MPS). Adds `python-dotenv` only if we choose the dotenv-loading option (see Task 0).

**Builds on:** `docs/superpowers/plans/2026-06-03-phase-c-rag-index.md` (the `joist_llm.rag` subpackage and the two CLIs already exist and are reviewed).

---

## ⚠️ OPEN ITEM — LlamaParse OCR/parse-mode (BLOCKS Task 2's parser config)

The empties are **scanned/image PDFs**. Our existing `LlamaParseParser` (in `src/joist_llm/rag/extract.py`) constructs `LlamaParse(api_key=..., result_type="markdown")` and calls `.load_data(path)` — it does **not** enable any OCR / premium / high-fidelity parse mode. For scanned docs, default mode may return little better than pypdf did.

**Needed from the LlamaParse docs you're providing:** the correct constructor options for OCR/scanned-document parsing (e.g. `parse_mode` / `premium_mode` / `result_type` / language / `skip_diagonal_text` / page-image settings), any **rate-limit / concurrency** guidance, the **per-page cost** of premium vs. standard mode (premium pages often cost more quota per page — this changes the budget math), and the recommended **error/retry** behavior. **Until those are pasted, Task 2 below uses a `# CONFIRM` placeholder for the parser-mode kwargs — do not invent them.**

---

## Task 0: Decide how `LLAMA_CLOUD_API_KEY` reaches the process (.env handling)

The CLI reads `os.environ.get("LLAMA_CLOUD_API_KEY")`. A `.env` file is **not** auto-loaded. Pick one:

- [ ] **Option A (no new dependency, recommended):** document and use shell sourcing. No code change.
  ```bash
  set -a; source .env; set +a    # exports every var in .env into the environment
  ```
  Add this line to the run instructions in Task 3. Confirm `.env` is gitignored (`git check-ignore .env` must print `.env`; if not, add it to `.gitignore`).

- [ ] **Option B (auto-load):** add `python-dotenv` to the `rag-cloud` extra and load it at the top of `scripts/parse_documents.py`:
  ```python
  try:
      from dotenv import load_dotenv
      load_dotenv()
  except ModuleNotFoundError:
      pass
  ```
  Pro: `.env` "just works". Con: adds a dependency and implicit env mutation.

**Decision:** default to **Option A** unless the operator prefers auto-load. Either way, **verify `.env` is gitignored before proceeding** — the key must never be committed.

---

## Task 1: `find_empty_cached` + `reparse_empty` (library, offline-tested)

**Files:** Modify `src/joist_llm/rag/extract.py`; modify `tests/rag/test_extract.py`.

Add a detector and a targeted re-parse that **inverts** the normal skip logic: it processes only docs whose cache entry is missing-or-tiny, overwrites that entry, and never touches a non-empty cache.

- [ ] **Step 1: Failing tests** (append to `tests/rag/test_extract.py`; `find_empty_cached`/`reparse_empty` added to the top import):

```python
def test_find_empty_cached_lists_only_tiny_cache_entries(tmp_path):
    _make_doc(tmp_path, "p", "bid_docs", "drawing.pdf")   # will be "empty"
    _make_doc(tmp_path, "p", "bid_docs", "scope.pdf")     # will be real
    cache = tmp_path / "_derived" / "rag_parsed"
    # simulate a prior pypdf pass: one empty, one real
    (cache / "p" / "bid_docs").mkdir(parents=True)
    (cache / "p" / "bid_docs" / "drawing.pdf.md").write_text("")
    (cache / "p" / "bid_docs" / "scope.pdf.md").write_text("real extracted text here")
    empties = find_empty_cached(tmp_path, cache, min_bytes=50)
    assert [p.name for p in empties] == ["drawing.pdf"]


def test_reparse_empty_overwrites_only_empties(tmp_path):
    _make_doc(tmp_path, "p", "bid_docs", "drawing.pdf")
    _make_doc(tmp_path, "p", "bid_docs", "scope.pdf")
    cache = tmp_path / "_derived" / "rag_parsed"
    (cache / "p" / "bid_docs").mkdir(parents=True)
    (cache / "p" / "bid_docs" / "drawing.pdf.md").write_text("")
    (cache / "p" / "bid_docs" / "scope.pdf.md").write_text("real extracted text here")
    stats = reparse_empty(tmp_path, cache, FakeParser(text="ocr text"), min_bytes=50)
    assert stats["reparsed"] == 1
    assert stats["still_empty"] == 0
    assert (cache / "p" / "bid_docs" / "drawing.pdf.md").read_text().startswith("ocr text")
    # the real doc was untouched
    assert (cache / "p" / "bid_docs" / "scope.pdf.md").read_text() == "real extracted text here"


def test_reparse_empty_counts_still_empty(tmp_path):
    # OCR also yields nothing (truly blank/illegible) -> counted, not silently dropped
    _make_doc(tmp_path, "p", "bid_docs", "blank.pdf")
    cache = tmp_path / "_derived" / "rag_parsed"
    (cache / "p" / "bid_docs").mkdir(parents=True)
    (cache / "p" / "bid_docs" / "blank.pdf.md").write_text("")
    stats = reparse_empty(tmp_path, cache, FakeParser(text=""), min_bytes=50)
    assert stats["reparsed"] == 0
    assert stats["still_empty"] == 1


def test_reparse_empty_respects_max_pages(tmp_path):
    _make_doc(tmp_path, "p", "bid_docs", "a.docx")  # 1 page (non-pdf)
    _make_doc(tmp_path, "p", "bid_docs", "b.docx")
    cache = tmp_path / "_derived" / "rag_parsed"
    d = cache / "p" / "bid_docs"; d.mkdir(parents=True)
    (d / "a.docx.md").write_text(""); (d / "b.docx.md").write_text("")
    stats = reparse_empty(tmp_path, cache, FakeParser(text="x"), min_bytes=50, max_pages=1)
    assert stats["reparsed"] == 1
```

- [ ] **Step 2: Run → fail** (`ImportError: find_empty_cached`).

- [ ] **Step 3: Implement** in `src/joist_llm/rag/extract.py` (reuses `_in_scope`, `_cache_path`, `_page_count`):

```python
def find_empty_cached(root: Path, cache: Path, min_bytes: int = 50) -> list[Path]:
    """In-scope source docs whose cache markdown is missing or smaller than min_bytes
    (i.e. pypdf extracted ~nothing — image-only/scanned). These are the OCR candidates.
    """
    out: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not _in_scope(path):
            continue
        cp = _cache_path(root, cache, path)
        if not cp.exists() or cp.stat().st_size < min_bytes:
            out.append(path)
    return out


def reparse_empty(
    root: Path,
    cache: Path,
    parser: Parser,
    min_bytes: int = 50,
    max_docs: int | None = None,
    max_pages: int | None = None,
) -> dict:
    """Re-parse ONLY the empty/missing cache entries (via an OCR-capable parser),
    overwriting them in place. Non-empty cache is never touched. A doc that still
    yields < min_bytes after re-parse is counted as still_empty, not silently dropped.
    """
    reparsed = still_empty = failed = pages_used = 0
    for path in find_empty_cached(root, cache, min_bytes):
        if max_docs is not None and reparsed >= max_docs:
            break
        pages = _page_count(path)
        if max_pages is not None and pages_used + pages > max_pages:
            break
        try:
            markdown = parser.to_markdown(path)
        except Exception:
            failed += 1
            continue
        cp = _cache_path(root, cache, path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(markdown, encoding="utf-8")
        pages_used += pages
        if len(markdown.strip()) < min_bytes:
            still_empty += 1
        else:
            reparsed += 1
    return {
        "reparsed": reparsed,
        "still_empty": still_empty,
        "failed": failed,
        "pages_used": pages_used,
    }
```

- [ ] **Step 4: Run → pass.** Wire `find_empty_cached`, `reparse_empty` into `src/joist_llm/rag/__init__.py` re-exports if desired (optional — CLIs import from `extract` directly).
- [ ] **Step 5: Lint + commit** `extract.py` + `test_extract.py` only:
  `feat(rag): detect+reparse cached-but-empty docs (OCR candidates)`

---

## Task 2: `--reparse-empty` mode on the parse CLI (+ OCR parser config)

**Files:** Modify `scripts/parse_documents.py`.

- [ ] **Step 1:** Add `--reparse-empty` (store_true) and `--min-bytes` (int, default 50) arguments.
- [ ] **Step 2:** Add an **estimate path for empties**: when `--reparse-empty --estimate`, print the count of empty docs AND their total page count (sum of `_page_count` over `find_empty_cached(...)`) — so the operator sees the real cloud spend before committing. (Few files, possibly many pages.)
- [ ] **Step 3:** When `--reparse-empty` (non-estimate): force the LlamaParse parser (this mode is pointless with pypdf — it's the same engine that produced the empties), apply the same **missing-key** and **uncapped-refusal** guards as the normal cloud path, then call `reparse_empty(root, cache, primary, min_bytes=, max_docs=, max_pages=)` and print `reparsed=… still_empty=… failed=… pages_used=…`.
- [ ] **Step 4 — `# CONFIRM` from LlamaParse docs:** configure the parser for OCR/scanned docs. Pending the pasted docs, this is a placeholder — **do not invent kwargs**:
  ```python
  # CONFIRM against LlamaParse docs: OCR/premium parse-mode kwargs for scanned PDFs.
  # Likely something like LlamaParse(api_key=..., result_type="markdown", parse_mode=..., ...)
  # If the docs confirm the default LlamaParseParser is sufficient, use it as-is.
  primary = LlamaParseParser(api_key=os.environ.get("LLAMA_CLOUD_API_KEY"))
  ```
  If the docs require new constructor kwargs, extend `LlamaParseParser.__init__` to accept/pass them (small, additive change to `extract.py`, with a test that the kwargs are forwarded).
- [ ] **Step 5:** `--help` sanity, lint, commit:
  `feat(rag): --reparse-empty CLI mode for OCR re-parse of unextractable docs`

---

## Task 3: Metered re-parse run (GATED — quota + upload)

> Spends LlamaParse quota and uploads scanned client docs. `--estimate` first; cap with `--max-pages`.

- [ ] **Step 1:** Ensure key is in the env (Task 0): `set -a; source .env; set +a`; verify: `python -c "import os;print(bool(os.environ.get('LLAMA_CLOUD_API_KEY')))"` → `True`. Install cloud deps if needed: `pip install -e ".[rag-cloud]"`.
- [ ] **Step 2 (free):** estimate the empties' spend:
  ```bash
  python scripts/parse_documents.py --reparse-empty --estimate \
    --root /Users/mccully/projects/joist-llm/training-data \
    --cache /Users/mccully/projects/joist-llm/training-data/_derived/rag_parsed
  ```
  Confirm the page total against the quota budget. **STOP and report the number for go-ahead before any metered run.**
- [ ] **Step 3 (metered, capped):** re-parse a bounded batch:
  ```bash
  python scripts/parse_documents.py --reparse-empty --max-pages <BUDGET> \
    --root .../training-data --cache .../training-data/_derived/rag_parsed
  ```
  Idempotent: re-running re-targets whatever is still empty (no re-spend on now-filled docs).
- [ ] **Step 4:** Rebuild the index over the enriched cache (local, free):
  `python scripts/build_rag_index.py --parsed .../rag_parsed --db .../construction.db`
- [ ] **Step 5:** Smoke-test retrieval against a query that should hit a previously-empty (drawing/scan) doc; confirm it now returns content.
- [ ] **Step 6:** Confirm `catalog`/`subbid_priors` untouched (same check as the base plan's Task 6 Step 6).

---

## Notes / scope
- **Out of scope:** changing the local pypdf pass; fuzzy dedup; opencode wiring.
- **Idempotency contract:** `reparse_empty` only ever writes docs that are currently empty; once a doc is filled it's no longer a target, so re-runs don't re-spend quota — same guarantee as the base cache.
- **Honesty:** `still_empty` distinguishes "OCR also got nothing" (truly blank/illegible) from `failed` (parser error) — neither is silently dropped, both are reported.
