# Phase C Follow-Up — Targeted LlamaParse (v2, Agentic) Re-Parse of Empty Docs — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** The local pypdf pass left **473 in-scope docs (~18%) cached as near-empty markdown** — image-only drawings, scanned/signed/redlined PDFs, photo spec sheets — because pypdf has no OCR. This plan re-parses **only those empties** via **LlamaParse v2 (Agentic tier, OCR-capable)**, overwrites the empty cache entries in place, and rebuilds the index. pypdf-handled docs are never re-sent.

**Why a separate pass:** `parse_documents` skips any doc whose cache file already exists — and the empties *do* exist (as ~2-byte `.md` files), so a plain re-run would skip them. We must detect "cached-but-empty" and re-parse exactly those.

**Privacy/cost:** This pass **uploads client docs to LlamaIndex's cloud and spends LlamaParse credits** — the accepted, recorded tradeoff. Spend is bounded and now measured (see Decisions).

---

## Decisions (locked 2026-06-03)

- **SDK:** LlamaParse **v2** — the `llama_cloud` `LlamaCloud` client (`files.create` → `parsing.parse(tier=…, expand=["markdown"])` → `result.markdown.pages[].markdown`). This **replaces** the legacy `from llama_parse import LlamaParse` / `.load_data()` implementation currently in `extract.py` (never run; safe to replace). Dep `llama-parse` is swapped out of the `rag-cloud` extra.
  - ⚠️ **Verify at implementation, do not guess:** the exact v2 **package name + import** (`llama_cloud` vs `llama-cloud-services`), whether `parsing.parse(...)` is **synchronous or returns a job to poll**, and the exact **result accessor**. The Task 2 real-doc integration test is what proves these against the live SDK.
- **Tier:** **`tier="agentic"`** (10 credits/page) — LlamaParse's recommended tier for complex/image-heavy/scanned docs.
- **Measured spend:** empties = **1,231 pages** → 12,310 credits → **≈ $15.39** at $1.25/1,000 credits. (Fast=1cr is text-only and won't OCR; Agentic Plus=45cr ≈ $69 is overkill here.)
- **Rate limits:** Parse upload 50 QPS/org (free-tier orgs 20 req/min); `429` on breach → batch/backoff. Single-threaded sequential parsing stays well under this.
- **`.env`:** **operator sources it** before metered runs — no code change, no new dep:
  ```bash
  set -a; source .env; set +a
  ```
  **Before any run, verify `.env` is gitignored:** `git check-ignore .env` must print `.env` (add to `.gitignore` if not). The key must never be committed.

**Builds on:** `docs/superpowers/plans/2026-06-03-phase-c-rag-index.md` (the `joist_llm.rag` subpackage + CLIs, merged to `main`). The real local pypdf index already exists at `training-data/_derived/construction.db` (39,874 chunks).

---

## Task 1: `find_empty_cached` + `reparse_empty` (library, offline-tested)

Pure logic, no cloud — depends only on an injected `Parser`. Do this first; it's independent of the v2 SDK.

**Files:** Modify `src/joist_llm/rag/extract.py`; modify `tests/rag/test_extract.py`.

- [ ] **Step 1: Failing tests** (append to `tests/rag/test_extract.py`; add `find_empty_cached, reparse_empty` to the top-of-file import from `joist_llm.rag.extract`):

```python
def test_find_empty_cached_lists_only_tiny_cache_entries(tmp_path):
    _make_doc(tmp_path, "p", "bid_docs", "drawing.pdf")
    _make_doc(tmp_path, "p", "bid_docs", "scope.pdf")
    cache = tmp_path / "_derived" / "rag_parsed"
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
    assert (cache / "p" / "bid_docs" / "scope.pdf.md").read_text() == "real extracted text here"


def test_reparse_empty_counts_still_empty(tmp_path):
    _make_doc(tmp_path, "p", "bid_docs", "blank.pdf")
    cache = tmp_path / "_derived" / "rag_parsed"
    (cache / "p" / "bid_docs").mkdir(parents=True)
    (cache / "p" / "bid_docs" / "blank.pdf.md").write_text("")
    stats = reparse_empty(tmp_path, cache, FakeParser(text=""), min_bytes=50)
    assert stats["reparsed"] == 0
    assert stats["still_empty"] == 1


def test_reparse_empty_respects_max_pages(tmp_path):
    _make_doc(tmp_path, "p", "bid_docs", "a.docx")
    _make_doc(tmp_path, "p", "bid_docs", "b.docx")
    cache = tmp_path / "_derived" / "rag_parsed"
    d = cache / "p" / "bid_docs"; d.mkdir(parents=True)
    (d / "a.docx.md").write_text(""); (d / "b.docx.md").write_text("")
    stats = reparse_empty(tmp_path, cache, FakeParser(text="x"), min_bytes=50, max_pages=1)
    assert stats["reparsed"] == 1
```

- [ ] **Step 2: Run → fail** (`ImportError`).
- [ ] **Step 3: Implement** in `extract.py` (reuses `_in_scope`, `_cache_path`, `_page_count`):

```python
def find_empty_cached(root: Path, cache: Path, min_bytes: int = 50) -> list[Path]:
    """In-scope source docs whose cache markdown is missing or smaller than min_bytes
    (pypdf extracted ~nothing — image-only/scanned). These are the OCR candidates.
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
    return {"reparsed": reparsed, "still_empty": still_empty,
            "failed": failed, "pages_used": pages_used}
```

- [ ] **Step 4: Run → pass.** Lint + commit `extract.py` + `test_extract.py` only:
  `feat(rag): detect + reparse cached-but-empty docs (OCR candidates)`

---

## Task 2: Rewrite `LlamaParseParser` to the v2 `llama_cloud` client (Agentic) + dep swap

Replaces the never-run legacy implementation. Keeps the `Parser` protocol (`to_markdown(path) -> str`) so `reparse_empty` and the CLI are unaffected.

**Files:** Modify `src/joist_llm/rag/extract.py`, `pyproject.toml`; add a real-doc integration test to `tests/rag/test_extract.py` (or `tests/rag/test_llamaparse_v2.py`).

- [ ] **Step 1: Swap the dependency** in `pyproject.toml` `rag-cloud` extra: remove `"llama-parse>=0.5"`, add the **verified** v2 package (confirm exact name/version against the docs — likely `llama-cloud` or `llama-cloud-services`). Keep `sentence-transformers>=3.0`.
- [ ] **Step 2: Reimplement `LlamaParseParser`** using the v2 flow and `tier="agentic"` default. **Confirm the import, sync-vs-poll, and result accessor against the live SDK — adjust if the docs differ from this shape:**

```python
class LlamaParseParser:
    """LlamaParse v2 (cloud) -> markdown. Uploads the doc to LlamaIndex's cloud and
    parses it with the given tier. `tier="agentic"` is OCR-capable, for the scanned /
    image-only docs pypdf could not read. Sends client documents to the cloud.
    """

    def __init__(self, api_key: str | None = None, tier: str = "agentic",
                 version: str = "latest"):
        from llama_cloud import LlamaCloud  # VERIFY exact v2 package/import vs docs

        self._client = LlamaCloud(api_key=api_key)  # also reads LLAMA_CLOUD_API_KEY
        self._tier = tier
        self._version = version

    def to_markdown(self, path: Path) -> str:
        file = self._client.files.create(file=str(path), purpose="parse")
        result = self._client.parsing.parse(
            file_id=file.id, tier=self._tier, version=self._version,
            expand=["markdown"],
        )
        # VERIFY accessor + whether parse() must be polled to completion first.
        return "\n\n".join(p.markdown for p in result.markdown.pages)
```

- [ ] **Step 3: Real-doc integration test** (this is what validates the v2 wiring), `skipif` no key + `@pytest.mark.slow`:

```python
import os
import importlib.util
import pytest

@pytest.mark.slow
@pytest.mark.skipif(
    not os.environ.get("LLAMA_CLOUD_API_KEY")
    or importlib.util.find_spec("llama_cloud") is None,  # match the verified package
    reason="needs LLAMA_CLOUD_API_KEY + v2 SDK (rag-cloud extra)",
)
def test_llamaparse_v2_agentic_on_one_scanned_doc(tmp_path):
    from joist_llm.rag.extract import LlamaParseParser
    # point at one known image-only doc from the corpus and assert OCR text returns
    sample = tmp_path / "sample.pdf"  # copy in a small scanned PDF for the test
    md = LlamaParseParser(tier="agentic").to_markdown(sample)
    assert len(md.strip()) > 50
```

- [ ] **Step 4:** Lint + commit `extract.py` + `pyproject.toml` + the test:
  `feat(rag): LlamaParse v2 client (agentic/OCR) replacing legacy load_data`

---

## Task 3: `--reparse-empty` mode on the parse CLI

**Files:** Modify `scripts/parse_documents.py`.

- [ ] **Step 1:** Add `--reparse-empty` (store_true), `--min-bytes` (int, default 50), and `--tier` (default `"agentic"`).
- [ ] **Step 2: Estimate path** — `--reparse-empty --estimate` prints the count of empties AND their total page count (`sum(_page_count(p) for p in find_empty_cached(...))`) and the implied credit/$ spend at the chosen tier (10 cr/pg × pages, ÷1000 × $1.25). Spends nothing.
- [ ] **Step 3: Run path** — `--reparse-empty` forces the v2 LlamaParse parser at `--tier` (pypdf is pointless — it's what produced the empties), applies the same missing-key + uncapped-refusal guards as the cloud path, then calls `reparse_empty(root, cache, primary, min_bytes=, max_docs=, max_pages=)` and prints `reparsed=… still_empty=… failed=… pages_used=…`.
- [ ] **Step 4:** `--help` sanity, lint, commit:
  `feat(rag): --reparse-empty CLI mode (v2 agentic OCR re-parse of empties)`

---

## Task 4: Metered re-parse run (GATED — quota + upload)

> Uploads ~473 scanned client docs to LlamaIndex cloud; ~1,231 pages @ agentic ≈ **$15.39**. `--estimate` first, confirm, then cap.

- [ ] **Step 1:** `git check-ignore .env` → `.env`; `set -a; source .env; set +a`; verify `python -c "import os;print(bool(os.environ.get('LLAMA_CLOUD_API_KEY')))"` → `True`. `pip install -e ".[rag-cloud]"`.
- [ ] **Step 2 (free):** estimate, confirm the page count + $ against expectation (~1,231 pages / ~$15.39):
  ```bash
  python scripts/parse_documents.py --reparse-empty --estimate \
    --root /Users/mccully/projects/joist-llm/training-data \
    --cache /Users/mccully/projects/joist-llm/training-data/_derived/rag_parsed
  ```
  **STOP and report the number for go-ahead before any metered run.**
- [ ] **Step 3 (metered):** re-parse (optionally cap with `--max-pages` for a first batch; idempotent — re-runs only re-target what's still empty):
  ```bash
  python scripts/parse_documents.py --reparse-empty --tier agentic \
    --root .../training-data --cache .../training-data/_derived/rag_parsed
  ```
- [ ] **Step 4:** Rebuild the index over the enriched cache (local, free):
  `python scripts/build_rag_index.py --parsed .../rag_parsed --db .../construction.db`
- [ ] **Step 5:** Smoke-test a query that should now hit a previously-empty drawing/scan doc; confirm content returns.
- [ ] **Step 6:** Confirm `catalog`/`subbid_priors` row counts unchanged (561 / 2,100) — RAG build still only touches `rag_*`.

---

## Notes / scope
- **Out of scope:** changing the local pypdf pass; fuzzy dedup; opencode wiring.
- **Idempotency:** `reparse_empty` only writes currently-empty docs; once filled, a doc is no longer a target — re-runs never re-spend credits.
- **Honesty:** `still_empty` (OCR also got nothing) is distinguished from `failed` (parser/upload error); neither is silently dropped.
- **Verify-don't-guess flags** carried into implementation: exact v2 package/import, sync-vs-poll on `parsing.parse`, and the result accessor — all pinned by the Task 2 real-doc test.
