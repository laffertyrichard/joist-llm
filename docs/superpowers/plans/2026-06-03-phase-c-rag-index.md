# Phase C Follow-Up — Local RAG Index (LlamaParse → sqlite-vec) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local semantic index over the proposal/bid/spec doc corpus and expose `retrieve(query) -> top-k chunks with provenance`, using a cached LlamaParse parse stage (cloud, quota-metered, pypdf fallback) and a local sqlite-vec store in the existing `construction.db`.

**Architecture:** A new `joist_llm.rag` subpackage with a strict two-stage split. **Stage 1 (parse)** is networked, quota-metered, and cached to durable markdown under the gitignored `_derived/`; it runs deliberately and never re-parses a cached doc. **Stage 2+3 (index)** is local, free, and freely re-runnable: it chunks the cached markdown, embeds, and writes sqlite-vec tables. Both the `Parser` and the `Embedder` are dependency-injected behind protocols, so every test runs offline with a `FakeParser`/`StubEmbedder` — no model download, no MPS, no network.

**Tech Stack:** Python 3.11, Pydantic-free pure functions + stdlib `sqlite3`, `sqlite-vec` (vector store), `pypdf` + `python-docx` (local extraction), `llama-parse` (cloud), `sentence-transformers` on MPS (`BAAI/bge-small-en-v1.5`). pytest, ruff (line-length 99).

**Spec:** `docs/superpowers/specs/2026-06-03-phase-c-rag-eval-followups-design.md` (Plan 2). **Privacy:** Stage 1 sends client docs to LlamaParse cloud — an accepted, recorded tradeoff.

---

## File Structure

- `src/joist_llm/rag/__init__.py` — subpackage marker, re-exports public API.
- `src/joist_llm/rag/extract.py` — `chunk_text`; `Parser` protocol + `LlamaParseParser` (cloud), `PypdfParser`/`DocxParser` (local); `parse_documents` (stage 1 cache + quota).
- `src/joist_llm/rag/embed.py` — `Embedder` protocol + `SentenceTransformerEmbedder` (lazy, MPS).
- `src/joist_llm/rag/index.py` — sqlite-vec schema, `build_index`, `retrieve`.
- `scripts/parse_documents.py` — stage-1 CLI (networked, quota-metered).
- `scripts/build_rag_index.py` — stage-2+3 CLI (local, re-runnable).
- `tests/rag/__init__.py`, `tests/rag/stubs.py` (FakeParser/StubEmbedder), `tests/rag/test_extract.py`, `tests/rag/test_index.py`.
- Modify: `pyproject.toml` — add `rag` (light: sqlite-vec/pypdf/python-docx) and `rag-cloud` (heavy: sentence-transformers/llama-parse) optional-dep groups.

**Dependency split rationale:** tests need only the light `rag` group (they use `FakeParser`/`StubEmbedder`); the heavy cloud/ML deps in `rag-cloud` are required only for real parse/index runs. CI installs `.[dev,domain,rag]`; real runs additionally need `.[rag-cloud]`.

---

### Task 1: Subpackage scaffold + dependency groups + `chunk_text`

**Files:**
- Create: `src/joist_llm/rag/__init__.py`, `tests/rag/__init__.py`
- Create: `src/joist_llm/rag/extract.py` (chunking only this task)
- Modify: `pyproject.toml`
- Test: `tests/rag/test_extract.py`

- [ ] **Step 1: Add the dependency groups**

In `pyproject.toml`, under `[project.optional-dependencies]`, add after the `domain` group:

```toml
rag = [
    "sqlite-vec>=0.1.6",
    "pypdf>=5.0",
    "python-docx>=1.1",
]
rag-cloud = [
    "sentence-transformers>=3.0",
    "llama-parse>=0.5",
]
```

- [ ] **Step 2: Install the light group**

Run: `pip install -e ".[dev,domain,rag]"`
Expected: installs `sqlite-vec`, `pypdf`, `python-docx`; no errors.

- [ ] **Step 3: Create package markers**

Create `tests/rag/__init__.py` (empty):

```python
```

Create `src/joist_llm/rag/__init__.py`:

```python
"""Phase C follow-up: local RAG over the proposal/bid/spec corpus.

Two stages: parse_documents (cloud LlamaParse -> cached markdown) then
build_index/retrieve (local sqlite-vec). Parser and Embedder are injected so the
pipeline is testable offline.
"""
from __future__ import annotations

from joist_llm.rag.extract import chunk_text

__all__ = [
    "chunk_text",
    "parse_documents",
    "build_index",
    "retrieve",
]
```

`__all__` is the forward-declared public contract; `parse_documents` (Task 2) and `build_index`/`retrieve` (Task 4) are appended to the re-exports as those modules/functions are created, so importing the package never references a not-yet-existing symbol. This task only re-exports `chunk_text`, created below.

- [ ] **Step 4: Write the failing chunk test**

Create `tests/rag/test_extract.py`:

```python
from joist_llm.rag.extract import chunk_text


def test_chunk_text_short_returns_single():
    assert chunk_text("a short line") == ["a short line"]
    assert chunk_text("   ") == []


def test_chunk_text_windows_with_overlap():
    text = "x" * 2500
    chunks = chunk_text(text, size=1000, overlap=150)
    assert len(chunks) == 3
    assert all(len(c) <= 1000 for c in chunks)
    # consecutive chunks overlap by `overlap` characters
    assert chunks[0][-150:] == chunks[1][:150]
```

- [ ] **Step 5: Run the test to verify it fails**

Run: `python -m pytest tests/rag/test_extract.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'joist_llm.rag.extract'`.

- [ ] **Step 6: Write `chunk_text` (the rest of `extract.py` comes in Task 2)**

Create `src/joist_llm/rag/extract.py`:

```python
"""Local text extraction + chunking, and the quota-metered parse cache (Task 2).

This task adds only chunk_text; the Parser protocol and parse_documents are added in
Task 2 so the module grows in reviewable steps.
"""
from __future__ import annotations


def chunk_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Split text into overlapping character windows. Deterministic, dep-free."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    step = size - overlap
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks
```

- [ ] **Step 7: Run the test to verify it passes**

Run: `python -m pytest tests/rag/test_extract.py -v`
Expected: PASS (2 tests).

- [ ] **Step 8: Lint and commit**

Run: `ruff check src/joist_llm/rag/extract.py tests/rag/test_extract.py pyproject.toml` (ruff skips the toml; that's fine — lint the py files).
Use: `ruff check src/joist_llm/rag/ tests/rag/`
Expected: no errors.

```bash
git add src/joist_llm/rag/__init__.py src/joist_llm/rag/extract.py tests/rag/__init__.py tests/rag/test_extract.py pyproject.toml
git commit -m "feat(rag): scaffold rag subpackage + dep groups + chunk_text"
```

---

### Task 2: Parsers + quota-metered parse cache (stage 1)

**Files:**
- Modify: `src/joist_llm/rag/extract.py`
- Create: `tests/rag/stubs.py`
- Modify: `tests/rag/test_extract.py`

- [ ] **Step 1: Create the test stubs**

Create `tests/rag/stubs.py`:

```python
"""Offline test doubles for the injected Parser and Embedder."""
from __future__ import annotations

import math
from pathlib import Path


class FakeParser:
    """Returns canned markdown; optionally raises to exercise the fallback path."""

    def __init__(self, text: str = "fake markdown", fail: bool = False):
        self._text = text
        self._fail = fail
        self.calls: list[str] = []

    def to_markdown(self, path: Path) -> str:
        self.calls.append(str(path))
        if self._fail:
            raise RuntimeError("parser unavailable")
        return f"{self._text} :: {path.name}"


class StubEmbedder:
    """Deterministic bag-of-tokens embedder — no model, no network."""

    dim = 16

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            v = [0.0] * self.dim
            for tok in t.lower().split():
                v[hash(tok) % self.dim] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out
```

- [ ] **Step 2: Write the failing parse-cache tests**

First, replace the import block at the **top** of `tests/rag/test_extract.py` so all imports stay at the top (ruff E402):

```python
from pathlib import Path

from joist_llm.rag.extract import chunk_text, parse_documents
from tests.rag.stubs import FakeParser
```

Then append the new test functions to the **bottom** of `tests/rag/test_extract.py` (no imports down here):

```python
def _make_doc(root: Path, project: str, folder: str, name: str):
    d = root / project / folder
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text("doc bytes")


def test_parse_documents_caches_in_scope_only(tmp_path):
    _make_doc(tmp_path, "2513R_a", "contract_proposal", "prop.pdf")  # in scope
    _make_doc(tmp_path, "2513R_a", "invoices", "inv.pdf")           # out of scope
    cache = tmp_path / "_derived" / "rag_parsed"
    parser = FakeParser()

    stats = parse_documents(tmp_path, cache, parser)
    assert stats["parsed"] == 1
    assert (cache / "2513R_a" / "prop.md").read_text().startswith("fake markdown")
    assert not (cache / "2513R_a" / "inv.md").exists()


def test_parse_documents_skips_cached(tmp_path):
    _make_doc(tmp_path, "2513R_a", "bid_docs", "b.pdf")
    cache = tmp_path / "_derived" / "rag_parsed"
    parser = FakeParser()
    parse_documents(tmp_path, cache, parser)
    second = parse_documents(tmp_path, cache, parser)  # already cached
    assert second["parsed"] == 0
    assert second["skipped_cached"] == 1


def test_parse_documents_falls_back_on_failure(tmp_path):
    _make_doc(tmp_path, "2513R_a", "arch_admin", "spec.pdf")
    cache = tmp_path / "_derived" / "rag_parsed"
    primary = FakeParser(fail=True)
    fallback = FakeParser(text="local fallback")
    stats = parse_documents(tmp_path, cache, primary, fallback=fallback)
    assert stats["parsed"] == 1
    assert (cache / "2513R_a" / "spec.md").read_text().startswith("local fallback")


def test_parse_documents_respects_max_docs(tmp_path):
    _make_doc(tmp_path, "2513R_a", "contract_proposal", "a.pdf")
    _make_doc(tmp_path, "2513R_a", "contract_proposal", "b.pdf")
    cache = tmp_path / "_derived" / "rag_parsed"
    stats = parse_documents(tmp_path, cache, FakeParser(), max_docs=1)
    assert stats["parsed"] == 1
```

- [ ] **Step 2b: Run to verify the new tests fail**

Run: `python -m pytest tests/rag/test_extract.py -v`
Expected: FAIL with `ImportError: cannot import name 'parse_documents'`.

- [ ] **Step 3: Add the parsers + `parse_documents` to `extract.py`**

First, add these imports directly under the existing `from __future__ import annotations` line at the **top** of `src/joist_llm/rag/extract.py` (keeps imports at the top — ruff E402):

```python
from pathlib import Path
from typing import Protocol
```

Then append the constants, parsers, and functions to the **bottom** of `src/joist_llm/rag/extract.py` (below `chunk_text`):

```python
_SCOPE_FOLDERS = {"contract_proposal", "bid_docs", "arch_admin"}
_DOC_SUFFIXES = {".pdf", ".docx"}


class Parser(Protocol):
    def to_markdown(self, path: Path) -> str: ...


class PypdfParser:
    """Local PDF text extraction (fallback / offline)."""

    def to_markdown(self, path: Path) -> str:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)


class DocxParser:
    """Local .docx text extraction."""

    def to_markdown(self, path: Path) -> str:
        import docx

        document = docx.Document(str(path))
        return "\n".join(p.text for p in document.paragraphs)


class LlamaParseParser:
    """Cloud LlamaParse -> markdown. Sends the document to LlamaIndex's cloud."""

    def __init__(self, api_key: str | None = None, result_type: str = "markdown"):
        from llama_parse import LlamaParse

        self._parser = LlamaParse(api_key=api_key, result_type=result_type)

    def to_markdown(self, path: Path) -> str:
        docs = self._parser.load_data(str(path))
        return "\n\n".join(d.text for d in docs)


def _in_scope(path: Path) -> bool:
    parts = {p.lower() for p in path.parts}
    return bool(_SCOPE_FOLDERS & parts) and path.suffix.lower() in _DOC_SUFFIXES


def _page_count(path: Path) -> int:
    """Best-effort page count for quota budgeting (1 for non-pdf / unreadable)."""
    if path.suffix.lower() != ".pdf":
        return 1
    try:
        from pypdf import PdfReader

        return max(1, len(PdfReader(str(path)).pages))
    except Exception:
        return 1


def estimate_pages(root: Path, cache: Path) -> int:
    """Total pages of in-scope, not-yet-cached docs — run before spending quota."""
    total = 0
    for path in sorted(root.rglob("*")):
        if not _in_scope(path):
            continue
        project = path.relative_to(root).parts[0]
        if (cache / project / (path.stem + ".md")).exists():
            continue
        total += _page_count(path)
    return total


def parse_documents(
    root: Path,
    cache: Path,
    parser: Parser,
    fallback: Parser | None = None,
    max_docs: int | None = None,
    max_pages: int | None = None,
) -> dict:
    """Parse in-scope docs to cached markdown. Idempotent (skips cached). Honors a
    per-run doc and/or page budget. Falls back to `fallback` when `parser` raises.
    """
    parsed = skipped_cached = failed = pages_used = 0
    for path in sorted(root.rglob("*")):
        if not _in_scope(path):
            continue
        project = path.relative_to(root).parts[0]
        cache_path = cache / project / (path.stem + ".md")
        if cache_path.exists():
            skipped_cached += 1
            continue
        if max_docs is not None and parsed >= max_docs:
            break
        pages = _page_count(path)
        if max_pages is not None and pages_used + pages > max_pages:
            break
        try:
            markdown = parser.to_markdown(path)
        except Exception:
            if fallback is None:
                failed += 1
                continue
            try:
                markdown = fallback.to_markdown(path)
            except Exception:
                failed += 1
                continue
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(markdown)
        parsed += 1
        pages_used += pages
    return {
        "parsed": parsed,
        "skipped_cached": skipped_cached,
        "failed": failed,
        "pages_used": pages_used,
    }
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/rag/test_extract.py -v`
Expected: PASS (6 tests total).

- [ ] **Step 5: Wire `parse_documents` into the package API**

Edit `src/joist_llm/rag/__init__.py` — change the extract import line to:

```python
from joist_llm.rag.extract import chunk_text, parse_documents
```

- [ ] **Step 6: Lint and commit**

Run: `ruff check src/joist_llm/rag/extract.py tests/rag/test_extract.py tests/rag/stubs.py src/joist_llm/rag/__init__.py`
Expected: no errors.

```bash
git add src/joist_llm/rag/extract.py tests/rag/test_extract.py tests/rag/stubs.py src/joist_llm/rag/__init__.py
git commit -m "feat(rag): parsers + quota-metered, cached parse stage (LlamaParse + fallback)"
```

---

### Task 3: Embedder (sentence-transformers / MPS)

**Files:**
- Create: `src/joist_llm/rag/embed.py`
- Test: `tests/rag/test_embed.py`

- [ ] **Step 1: Write the tests**

Create `tests/rag/test_embed.py`:

```python
import importlib.util

import pytest

from joist_llm.rag.embed import Embedder
from tests.rag.stubs import StubEmbedder


def test_stub_satisfies_embedder_protocol():
    emb: Embedder = StubEmbedder()
    vecs = emb.embed(["hello world", "hello"])
    assert len(vecs) == 2
    assert all(len(v) == emb.dim for v in vecs)


@pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is None,
    reason="sentence-transformers not installed (rag-cloud extra)",
)
def test_sentence_transformer_embedder_real():
    from joist_llm.rag.embed import SentenceTransformerEmbedder

    emb = SentenceTransformerEmbedder()
    vecs = emb.embed(["a roof framing bid"])
    assert len(vecs) == 1
    assert len(vecs[0]) == emb.dim
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/rag/test_embed.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'joist_llm.rag.embed'`.

- [ ] **Step 3: Write `embed.py`**

Create `src/joist_llm/rag/embed.py`:

```python
"""Embedding behind a protocol so the index/retrieve pipeline is testable offline.
The real embedder runs sentence-transformers on MPS; tests inject a stub.
"""
from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Local embeddings via sentence-transformers on MPS. Lazy-loads the model."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", device: str = "mps"):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device=device)

    @property
    def dim(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [list(map(float, v)) for v in vectors]
```

- [ ] **Step 4: Run to verify it passes**

Run: `python -m pytest tests/rag/test_embed.py -v`
Expected: PASS — the protocol test passes; the real test is SKIPPED unless `rag-cloud` is installed.

- [ ] **Step 5: Lint and commit**

Run: `ruff check src/joist_llm/rag/embed.py tests/rag/test_embed.py`
Expected: no errors.

```bash
git add src/joist_llm/rag/embed.py tests/rag/test_embed.py
git commit -m "feat(rag): Embedder protocol + sentence-transformers/MPS embedder"
```

---

### Task 4: sqlite-vec index + retrieve (stage 2+3)

**Files:**
- Create: `src/joist_llm/rag/index.py`
- Test: `tests/rag/test_index.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/rag/test_index.py`:

```python
from pathlib import Path

from joist_llm.rag.index import build_index, retrieve
from tests.rag.stubs import StubEmbedder


def _parsed(root: Path, project: str, name: str, text: str):
    d = root / project
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(text)


def test_build_and_retrieve(tmp_path):
    parsed = tmp_path / "rag_parsed"
    _parsed(parsed, "2513R_a", "proposal.md", "demolition of the existing kitchen tile")
    _parsed(parsed, "2599R_b", "spec.md", "install new roof framing and trusses")
    db = tmp_path / "construction.db"
    emb = StubEmbedder()

    n = build_index(parsed, db, emb, chunk_size=1000, overlap=150)
    assert n == 2  # one short chunk per file

    hits = retrieve(db, "roof framing and trusses", emb, k=1)
    assert len(hits) == 1
    top = hits[0]
    assert "roof framing" in top["text"]
    assert top["project"] == "2599R_b"
    assert top["source_path"].endswith("spec.md")
    assert "score" in top


def test_retrieve_orders_by_similarity(tmp_path):
    parsed = tmp_path / "rag_parsed"
    _parsed(parsed, "p", "a.md", "kitchen cabinets and countertops")
    _parsed(parsed, "p", "b.md", "electrical panel upgrade")
    db = tmp_path / "construction.db"
    emb = StubEmbedder()
    build_index(parsed, db, emb)
    hits = retrieve(db, "kitchen cabinets and countertops", emb, k=2)
    assert hits[0]["text"].startswith("kitchen cabinets")  # nearest first
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/rag/test_index.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'joist_llm.rag.index'`.

- [ ] **Step 3: Write `index.py`**

Create `src/joist_llm/rag/index.py`:

```python
"""sqlite-vec index over cached markdown chunks, written into construction.db.
Manages only the rag_* tables; never touches catalog/subbid_priors. The Embedder is
injected so build/retrieve are testable with a stub.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import sqlite_vec

from joist_llm.rag.embed import Embedder
from joist_llm.rag.extract import chunk_text


def _connect(db: Path) -> sqlite3.Connection:
    con = sqlite3.connect(db)
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    con.enable_load_extension(False)
    return con


def build_index(
    parsed_root: Path,
    db: Path,
    embedder: Embedder,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> int:
    """Chunk every cached .md under parsed_root, embed, write rag_* tables. Returns
    chunk count. Re-runnable: drops and rebuilds the rag_* tables only.
    """
    chunks: list[tuple[str, str, int, str]] = []
    for md in sorted(parsed_root.rglob("*.md")):
        project = md.relative_to(parsed_root).parts[0]
        text = md.read_text()
        for ordinal, piece in enumerate(chunk_text(text, chunk_size, overlap)):
            chunks.append((project, str(md), ordinal, piece))

    db.parent.mkdir(parents=True, exist_ok=True)
    con = _connect(db)
    try:
        con.execute("DROP TABLE IF EXISTS rag_chunks")
        con.execute("DROP TABLE IF EXISTS rag_vec")
        con.execute(
            "CREATE TABLE rag_chunks (id INTEGER PRIMARY KEY, project TEXT, "
            "source_path TEXT, ordinal INTEGER, text TEXT)"
        )
        con.execute(f"CREATE VIRTUAL TABLE rag_vec USING vec0(embedding float[{embedder.dim}])")
        vectors = embedder.embed([c[3] for c in chunks]) if chunks else []
        for (project, source_path, ordinal, text), vec in zip(chunks, vectors):
            cur = con.execute(
                "INSERT INTO rag_chunks (project, source_path, ordinal, text) VALUES (?,?,?,?)",
                (project, source_path, ordinal, text),
            )
            con.execute(
                "INSERT INTO rag_vec (rowid, embedding) VALUES (?, ?)",
                (cur.lastrowid, sqlite_vec.serialize_float32(vec)),
            )
        con.commit()
    finally:
        con.close()
    return len(chunks)


def retrieve(db: Path, query: str, embedder: Embedder, k: int = 5) -> list[dict]:
    """Return the k nearest chunks to `query` with provenance and distance score."""
    con = _connect(db)
    try:
        con.row_factory = sqlite3.Row
        qvec = embedder.embed([query])[0]
        rows = con.execute(
            "SELECT c.project, c.source_path, c.ordinal, c.text, v.distance "
            "FROM rag_vec v JOIN rag_chunks c ON c.id = v.rowid "
            "WHERE v.embedding MATCH ? AND k = ? ORDER BY v.distance",
            (sqlite_vec.serialize_float32(qvec), k),
        ).fetchall()
    finally:
        con.close()
    return [
        {
            "project": r["project"],
            "source_path": r["source_path"],
            "ordinal": r["ordinal"],
            "text": r["text"],
            "score": r["distance"],
        }
        for r in rows
    ]
```

- [ ] **Step 4: Run to verify it passes**

Run: `python -m pytest tests/rag/test_index.py -v`
Expected: PASS (2 tests).

> **Environment note:** `retrieve`/`build_index` require Python's `sqlite3` to allow extension loading (`enable_load_extension`). The Anaconda Python used by this project supports it. If you hit `AttributeError: enable_load_extension`, the active interpreter was built without extension support — switch to the Anaconda interpreter before running.

- [ ] **Step 5: Wire `build_index`/`retrieve` into the package API**

Edit `src/joist_llm/rag/__init__.py` — add below the extract import line:

```python
from joist_llm.rag.index import build_index, retrieve
```

- [ ] **Step 6: Verify the package-root API resolves**

Run: `python -c "import joist_llm.rag; print(joist_llm.rag.__all__)"`
Expected: prints `['chunk_text', 'parse_documents', 'build_index', 'retrieve']` (now that all modules exist and are re-exported).

- [ ] **Step 7: Lint and commit**

Run: `ruff check src/joist_llm/rag/index.py tests/rag/test_index.py src/joist_llm/rag/__init__.py`
Expected: no errors.

```bash
git add src/joist_llm/rag/index.py tests/rag/test_index.py src/joist_llm/rag/__init__.py
git commit -m "feat(rag): sqlite-vec build_index + retrieve (top-k chunks w/ provenance)"
```

---

### Task 5: CLIs — parse (stage 1) and index (stage 2+3)

**Files:**
- Create: `scripts/parse_documents.py`
- Create: `scripts/build_rag_index.py`

- [ ] **Step 1: Write the parse CLI (stage 1, networked, quota-metered)**

Create `scripts/parse_documents.py`:

```python
"""Stage 1: parse the in-scope doc corpus (contract_proposal/bid_docs/arch_admin) to
cached markdown under training-data/_derived/rag_parsed/. Uses LlamaParse (cloud)
with a local pypdf/docx fallback. THIS SPENDS LLAMAPARSE QUOTA and sends client docs
to LlamaIndex's cloud.

Set LLAMA_CLOUD_API_KEY in the environment.

Usage:
    python scripts/parse_documents.py --estimate            # count pages, spend nothing
    python scripts/parse_documents.py --max-pages 2000      # parse up to a page budget
    python scripts/parse_documents.py --parser pypdf        # local only, no cloud/quota
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from joist_llm.rag.extract import (
    DocxParser,
    LlamaParseParser,
    PypdfParser,
    estimate_pages,
    parse_documents,
)


class _LocalParser:
    """Routes .docx to DocxParser, everything else to PypdfParser."""

    def __init__(self) -> None:
        self._pdf = PypdfParser()
        self._docx = DocxParser()

    def to_markdown(self, path: Path) -> str:
        return self._docx.to_markdown(path) if path.suffix.lower() == ".docx" else self._pdf.to_markdown(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="training-data")
    ap.add_argument("--cache", default="training-data/_derived/rag_parsed")
    ap.add_argument("--parser", choices=["llamaparse", "pypdf"], default="llamaparse")
    ap.add_argument("--max-pages", type=int, default=None)
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--estimate", action="store_true", help="count pages to parse, then exit")
    args = ap.parse_args()

    root, cache = Path(args.root), Path(args.cache)

    if args.estimate:
        print(f"pages to parse (in-scope, uncached): {estimate_pages(root, cache)}")
        return

    local = _LocalParser()
    if args.parser == "pypdf":
        primary: object = local
        fallback = None
    else:
        primary = LlamaParseParser(api_key=os.environ.get("LLAMA_CLOUD_API_KEY"))
        fallback = local

    stats = parse_documents(
        root, cache, primary, fallback=fallback, max_docs=args.max_docs, max_pages=args.max_pages
    )
    print(
        f"parsed={stats['parsed']}  cached(skipped)={stats['skipped_cached']}  "
        f"failed={stats['failed']}  pages_used={stats['pages_used']}"
    )
    print(f"cache: {cache}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Write the index CLI (stage 2+3, local, re-runnable)**

Create `scripts/build_rag_index.py`:

```python
"""Stage 2+3: chunk the cached markdown -> embed -> sqlite-vec, into construction.db.
Local, free, re-runnable; costs no LlamaParse quota.

Usage:
    python scripts/build_rag_index.py
    python scripts/build_rag_index.py --parsed training-data/_derived/rag_parsed \
        --db training-data/_derived/construction.db
"""
from __future__ import annotations

import argparse
from pathlib import Path

from joist_llm.rag.embed import SentenceTransformerEmbedder
from joist_llm.rag.index import build_index


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parsed", default="training-data/_derived/rag_parsed")
    ap.add_argument("--db", default="training-data/_derived/construction.db")
    args = ap.parse_args()

    embedder = SentenceTransformerEmbedder()
    n = build_index(Path(args.parsed), Path(args.db), embedder)
    print(f"indexed {n} chunks into {args.db}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Lint and commit (no real run yet — Task 6 does the metered run)**

Run: `ruff check scripts/parse_documents.py scripts/build_rag_index.py`
Expected: no errors.

```bash
git add scripts/parse_documents.py scripts/build_rag_index.py
git commit -m "feat(rag): parse (stage 1) and index (stage 2+3) CLIs"
```

---

### Task 6: Real-data run — estimate, parse a budget, index, retrieve

> **Worktree gotcha:** `training-data/` is gitignored and absent in a worktree. Use ABSOLUTE paths into the main checkout. Never `git add` under `training-data/`.
> **Cost gotcha:** Task 6 spends LlamaParse quota. Always `--estimate` first and confirm the number against your 20k/10k page budget before a metered run. Requires `pip install -e ".[rag-cloud]"` and `LLAMA_CLOUD_API_KEY` set.

- [ ] **Step 1: Install the cloud/ML deps**

Run: `pip install -e ".[dev,domain,rag,rag-cloud]"`
Expected: installs `sentence-transformers` (+ torch) and `llama-parse`; no errors.

- [ ] **Step 2: Estimate the page spend (no quota used)**

Run (absolute paths):
```bash
python scripts/parse_documents.py --estimate \
  --root /Users/mccully/projects/joist-llm/training-data \
  --cache /Users/mccully/projects/joist-llm/training-data/_derived/rag_parsed
```
Expected: prints the in-scope, uncached page total. **Confirm this fits your quota before continuing.** If it exceeds the budget you want to spend, proceed with a `--max-pages` cap in Step 3.

- [ ] **Step 3: Parse a bounded first batch (spends quota)**

Run (absolute paths; pick a `--max-pages` you're comfortable spending, e.g. 1000 for a first pass):
```bash
LLAMA_CLOUD_API_KEY=$LLAMA_CLOUD_API_KEY python scripts/parse_documents.py \
  --root /Users/mccully/projects/joist-llm/training-data \
  --cache /Users/mccully/projects/joist-llm/training-data/_derived/rag_parsed \
  --max-pages 1000
```
Expected: prints `parsed=<n> cached(skipped)=<m> failed=<f> pages_used=<=1000`. Cached markdown lands under the gitignored `_derived/rag_parsed/`. Re-running is safe — cached docs are skipped (zero additional quota).

- [ ] **Step 4: Build the index from the cache (local, free)**

Run (absolute paths):
```bash
python scripts/build_rag_index.py \
  --parsed /Users/mccully/projects/joist-llm/training-data/_derived/rag_parsed \
  --db /Users/mccully/projects/joist-llm/training-data/_derived/construction.db
```
Expected: prints `indexed <N> chunks into …/construction.db` with N > 0.

- [ ] **Step 5: Smoke-test retrieval against the real index**

Run:
```bash
python -c "
from pathlib import Path
from joist_llm.rag.embed import SentenceTransformerEmbedder
from joist_llm.rag.index import retrieve
db = Path('/Users/mccully/projects/joist-llm/training-data/_derived/construction.db')
emb = SentenceTransformerEmbedder()
for h in retrieve(db, 'roof framing scope and allowance', emb, k=3):
    print(f\"[{h['score']:.3f}] {h['project']}  {Path(h['source_path']).name}\")
    print('   ', h['text'][:160].replace(chr(10),' '))
"
```
Expected: 3 results with plausible provenance (project + source doc) and on-topic text. Confirms parse→chunk→embed→retrieve works end to end against real client docs.

- [ ] **Step 6: Confirm the catalog/subbid tables are untouched**

Run:
```bash
python -c "
import sqlite3
con = sqlite3.connect('/Users/mccully/projects/joist-llm/training-data/_derived/construction.db')
print('tables:', sorted(r[0] for r in con.execute(\"SELECT name FROM sqlite_master WHERE type='table'\")))
print('catalog rows:', con.execute('SELECT COUNT(*) FROM catalog').fetchone()[0])
print('subbid rows:', con.execute('SELECT COUNT(*) FROM subbid_priors').fetchone()[0])
con.close()
"
```
Expected: lists `catalog`, `rag_chunks`, `subbid_priors` (+ the `rag_vec` shadow tables) with the foundation's catalog/subbid counts intact — proving the RAG build only added `rag_*` tables.

- [ ] **Step 7: Full rag suite + lint**

Run: `python -m pytest tests/rag/ -v`
Expected: PASS (the real-embedder test runs now that `rag-cloud` is installed; everything else uses stubs).

Run: `ruff check src/joist_llm/rag/ scripts/parse_documents.py scripts/build_rag_index.py`
Expected: no errors.

- [ ] **Step 8: Commit any final touch-ups**

If Steps 1–7 required no code changes, there is nothing to commit (the metered run produces only gitignored artifacts under `training-data/`). Otherwise commit the fix with an explicit `git add` of the changed source file(s) only. Confirm `git status` shows nothing staged under `training-data/`.

---

## Self-Review

**Spec coverage (Plan 2):**
- Cached, quota-safe LlamaParse stage + pypdf fallback (design Plan 2, stage 1) → Task 2 + Task 5 (`parse_documents.py`) ✓
- Quota guardrails: `--estimate`, `--max-pages`, idempotent cache → Task 2 (`estimate_pages`, `max_pages`, skip-cached) + Task 6 ✓
- sentence-transformers/MPS embedder, DI'd → Task 3 ✓
- sqlite-vec in construction.db, `rag_*` tables only, `build_index`/`retrieve` w/ provenance → Task 4 + Task 6 Step 6 ✓
- Corpus scope = contract_proposal/bid_docs/arch_admin, pdf+docx → Task 2 (`_in_scope`) ✓
- Offline-testable via FakeParser/StubEmbedder → Tasks 2–4 ✓
- Out of scope (opencode wiring, live-model runner, .msg, fuzzy dedup) → correctly absent ✓

**Placeholder scan:** No TBD/TODO; every code step shows complete code; every command has an expected result. ✓

**Type consistency:** `Parser.to_markdown(path)->str` is implemented by `PypdfParser`/`DocxParser`/`LlamaParseParser`/`FakeParser` and consumed by `parse_documents`. `Embedder` (`dim` property + `embed(texts)->list[list[float]]`) is implemented by `SentenceTransformerEmbedder`/`StubEmbedder` and consumed by `build_index`/`retrieve`. `chunk_text(text,size,overlap)` signature is identical in `extract.py` and `index.py`'s call. `parse_documents` return dict keys (`parsed/skipped_cached/failed/pages_used`) match the CLI's print. ✓

**Dependency hygiene:** light `rag` group (sqlite-vec/pypdf/python-docx) carries imports needed at module-load + test time; heavy `rag-cloud` group (sentence-transformers/llama-parse) is imported lazily inside class `__init__`/methods and only needed for real runs. Tests pass with `.[dev,domain,rag]` alone. ✓
