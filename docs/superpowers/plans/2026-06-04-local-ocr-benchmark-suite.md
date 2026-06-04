# Local OCR Benchmark Suite (vision stage) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an OCR benchmark suite in `benchmarks/` that scores local vision models (pixels→markdown) against the 2,696 LlamaParse silver labels, to decide whether a local model can replace LlamaParse v2 on the joist-llm RAG corpus.

**Architecture:** Five focused modules that extend the existing `run_vision_mlx.py` infrastructure — a `pypdfium2` PDF renderer, a deterministic fact-agreement scorer, an eval-set builder that recomputes the OCR-hard subset, an OCR prompt, and a runner that wires them through the existing MLX-VLM subprocess worker. Scoring is field/content-agreement F1 (robust to formatting churn), with a markdown-similarity diagnostic and a human-verified gold anchor.

**Tech Stack:** Python 3.11, `pypdfium2` (PDF raster, already installed), `Pillow`, `pytest` (+ `slow` marker for hardware), `ruff` (line-length 99), reuse of `benchmarks/run_vision_mlx.py` (`run_one`, `_mlx_vlm_worker.py`) and `src/joist_llm/rag/extract.py` (`_in_scope`, `_cache_path`, `_page_count`, `PypdfParser`, `DocxParser`).

**Spec:** `docs/superpowers/specs/2026-06-04-local-ocr-document-parsing-design.md`

---

## File Structure

| File | Responsibility |
|---|---|
| `benchmarks/ocr_render.py` (create) | PDF → per-page PNG via pypdfium2; page count; downscale-to-ceiling for memory safety. |
| `benchmarks/ocr_scorer.py` (create) | Deterministic `extract_facts`, `fact_f1`, `markdown_similarity`. The metric. No IO. |
| `benchmarks/build_ocr_eval_set.py` (create) | Recompute OCR-hard subset (fresh pypdf scan), stratified text-layer sample, gold candidates, silver-path mapping → writes `ocr_eval_manifest.json`. |
| `benchmarks/prompts/ocr_extract.txt` (create) | The page→markdown OCR instruction. |
| `benchmarks/prompts/ocr_eval_manifest.json` (generated) | Output of the builder; consumed by the runner. Not hand-written. |
| `benchmarks/run_ocr_mlx.py` (create) | Runner: per doc → render pages → MLX-VLM per page → join → score vs silver/gold → results JSON. Reuses `run_vision_mlx.run_one`. |
| `tests/test_ocr_render.py` (create) | Renderer unit tests (authored blank PDF fixture). |
| `tests/test_ocr_scorer.py` (create) | Scorer unit tests incl. silver-noisier-than-local case. |
| `tests/test_ocr_eval_set.py` (create) | OCR-hard classification predicate + builder smoke test. |
| `tests/test_ocr_runner.py` (create) | `slow`-marked one-doc end-to-end integration smoke test. |

**Notes on two spec refinements (intentional, bounded):**
- The spec says "tile pages whose long side exceeds the ceiling." v1 implements **downscale-to-ceiling** instead of multi-tile stitching — it bounds peak memory equally and avoids markdown-stitching complexity. Multi-tile is a logged follow-up if dense-table fidelity proves insufficient.
- `convert_pdf_page` already exists in `run_benchmarks.py` but uses `pdf2image` (needs the poppler system binary). We deliberately use `pypdfium2` (pure-wheel, already installed, no system dep) for the multi-page OCR path.

---

## Task 1: PDF renderer (`ocr_render.py`)

**Files:**
- Create: `benchmarks/ocr_render.py`
- Test: `tests/test_ocr_render.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ocr_render.py
from __future__ import annotations

from pathlib import Path

import pypdfium2 as pdfium
import pytest
from PIL import Image

from benchmarks.ocr_render import page_count, render_page, render_pdf_to_pngs


@pytest.fixture
def blank_pdf(tmp_path: Path) -> Path:
    """A 2-page US-Letter blank PDF (no text layer)."""
    doc = pdfium.PdfDocument.new()
    doc.new_page(612, 792)
    doc.new_page(612, 792)
    out = tmp_path / "blank.pdf"
    doc.save(str(out))
    doc.close()
    return out


def test_page_count(blank_pdf: Path) -> None:
    assert page_count(blank_pdf) == 2


def test_render_page_returns_image(blank_pdf: Path) -> None:
    img = render_page(blank_pdf, 1, dpi=100)
    assert isinstance(img, Image.Image)
    # 612pt @ 100dpi = 850px long side, under the 2048 ceiling -> unscaled
    assert max(img.size) == 1100


def test_render_page_downscales_above_ceiling(blank_pdf: Path) -> None:
    img = render_page(blank_pdf, 1, dpi=400, max_side=1000)
    assert max(img.size) == 1000


def test_render_pdf_to_pngs_writes_one_per_page(blank_pdf: Path, tmp_path: Path) -> None:
    out = render_pdf_to_pngs(blank_pdf, tmp_path / "pages", dpi=100)
    assert len(out) == 2
    assert all(p.exists() and p.suffix == ".png" for p in out)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ocr_render.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'benchmarks.ocr_render'`

- [ ] **Step 3: Write minimal implementation**

```python
# benchmarks/ocr_render.py
"""Render PDF pages to PNGs for the OCR benchmark, via pypdfium2 (pure-wheel, no
poppler/system dep). One PNG per page bounds peak memory to a single page; pages
whose long side exceeds `max_side` are downscaled to the ceiling for memory safety.
"""
from __future__ import annotations

from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image


def page_count(pdf_path: Path) -> int:
    """Number of pages in a PDF."""
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        return len(doc)
    finally:
        doc.close()


def render_page(pdf_path: Path, page: int, dpi: int = 200, max_side: int = 2048) -> Image.Image:
    """Render a 1-based page to an RGB PIL image at `dpi`, downscaled so the long
    side is at most `max_side`."""
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        pil = doc[page - 1].render(scale=dpi / 72).to_pil().convert("RGB")
    finally:
        doc.close()
    w, h = pil.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        pil = pil.resize((int(w * scale), int(h * scale)))
    return pil


def render_pdf_to_pngs(
    pdf_path: Path,
    out_dir: Path,
    dpi: int = 200,
    max_side: int = 2048,
    max_pages: int | None = None,
) -> list[Path]:
    """Render each page (up to `max_pages`) to `out_dir/<stem>_pNNN.png`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = page_count(pdf_path)
    if max_pages is not None:
        n = min(n, max_pages)
    paths: list[Path] = []
    for i in range(1, n + 1):
        img = render_page(pdf_path, i, dpi=dpi, max_side=max_side)
        out = out_dir / f"{pdf_path.stem}_p{i:03d}.png"
        img.save(out, "PNG")
        paths.append(out)
    return paths
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_ocr_render.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Lint and commit**

```bash
ruff format benchmarks/ocr_render.py tests/test_ocr_render.py
ruff check --fix benchmarks/ocr_render.py tests/test_ocr_render.py
git add benchmarks/ocr_render.py tests/test_ocr_render.py
git commit -m "feat(ocr): pypdfium2 PDF page renderer for OCR benchmark"
```

---

## Task 2: Fact-agreement scorer (`ocr_scorer.py`)

The metric. Pure functions, no IO — the unit-tested heart of the suite.

**Files:**
- Create: `benchmarks/ocr_scorer.py`
- Test: `tests/test_ocr_scorer.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ocr_scorer.py
from __future__ import annotations

import pytest

from benchmarks.ocr_scorer import extract_facts, fact_f1, markdown_similarity


def test_extract_facts_pulls_numbers_dates_codes_words() -> None:
    facts = extract_facts("Foundation slab $1,250.00 due 03/18/25 per drawing DC2102.")
    assert "cur:1250.00" in facts
    assert "date:03/18/25" in facts
    assert "code:dc2102" in facts
    assert "w:foundation" in facts


def test_identical_markdown_scores_one() -> None:
    md = "Wall detail: 16 studs @ $24.50 each, dated 05/12/26."
    assert fact_f1(md, md)["f1"] == 1.0


def test_reordered_lines_score_one() -> None:
    a = "Line one: 12 joists.\nLine two: $300 total."
    b = "Line two: $300 total.\nLine one: 12 joists."
    assert fact_f1(a, b)["f1"] == 1.0


def test_numeric_difference_lowers_score() -> None:
    a = "Total contract value $250,000.00."
    b = "Total contract value $260,000.00."
    assert fact_f1(a, b)["f1"] < 1.0


def test_both_empty_scores_one_local_empty_scores_zero() -> None:
    assert fact_f1("", "")["f1"] == 1.0
    assert fact_f1("", "Roof load 40 psf.")["f1"] == 0.0


def test_gold_beats_noisy_silver_when_local_is_correct() -> None:
    """The gold anchor surfaces local-beats-silver: local matches truth (gold);
    silver carries an OCR digit error, so local agrees with gold more than silver."""
    gold = "Amount due $1,250.00 on 03/18/25."
    silver = "Amount due $1,260.00 on 03/18/25."  # OCR misread 5 -> 6
    local = gold  # local read it correctly
    assert fact_f1(local, gold)["f1"] > fact_f1(local, silver)["f1"]


def test_markdown_similarity_is_ratio() -> None:
    assert markdown_similarity("abcd", "abcd") == 1.0
    assert 0.0 <= markdown_similarity("abcd", "abxy") < 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ocr_scorer.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'benchmarks.ocr_scorer'`

- [ ] **Step 3: Write minimal implementation**

```python
# benchmarks/ocr_scorer.py
"""Field/content-agreement scorer for the OCR benchmark.

Primary metric: F1 between the normalized "fact bag" extracted from a local parse
and the same bag from the LlamaParse silver label. Robust to formatting/reordering;
not hostage to LlamaParse's exact prose. `markdown_similarity` is a diagnostic only.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

_STOP = {
    "the", "and", "for", "with", "this", "that", "from", "shall", "page", "are",
    "was", "will", "not", "all", "any", "per", "inc", "llc", "sub", "one", "two",
    "into", "such", "have", "been", "they", "their", "which", "shall", "each",
}
_CURRENCY = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?")
_DATE = re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b")
_NUM = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")
_CODE = re.compile(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b")
_WORD = re.compile(r"\b[a-z]{4,}\b")


def _norm_num(tok: str) -> str:
    return tok.replace("$", "").replace(",", "").replace(" ", "").rstrip(".")


def extract_facts(md: str) -> set[str]:
    """Normalized bag of facts: currency, dates, alphanumeric codes, bare numbers,
    and significant words. Each is namespaced so a number never collides with a word.
    """
    if not md:
        return set()
    facts: set[str] = set()
    for m in _CURRENCY.findall(md):
        facts.add("cur:" + _norm_num(m))
    for m in _DATE.findall(md):
        facts.add("date:" + m.replace("-", "/").replace(".", "/"))
    for m in _CODE.findall(md):
        if any(c.isdigit() for c in m) and any(c.isalpha() for c in m):
            facts.add("code:" + m.lower())
    for m in _NUM.findall(md):
        facts.add("num:" + _norm_num(m))
    for m in _WORD.findall(md.lower()):
        if m not in _STOP:
            facts.add("w:" + m)
    return facts


def fact_f1(local_md: str, silver_md: str) -> dict:
    """Precision/recall/F1 of the local fact bag against the silver fact bag.
    Two empty parses agree perfectly (1.0); an empty local vs non-empty silver = 0.0.
    """
    a, b = extract_facts(local_md), extract_facts(silver_md)
    if not a and not b:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0,
                "local_facts": 0, "silver_facts": 0, "overlap": 0}
    inter = a & b
    precision = len(inter) / len(a) if a else 0.0
    recall = len(inter) / len(b) if b else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "local_facts": len(a), "silver_facts": len(b),
            "overlap": len(inter)}


def markdown_similarity(a: str, b: str) -> float:
    """Diagnostic only: raw character-sequence similarity ratio in [0, 1]."""
    return round(SequenceMatcher(None, a or "", b or "").ratio(), 4)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_ocr_scorer.py -v`
Expected: PASS (7 passed)

- [ ] **Step 5: Lint and commit**

```bash
ruff format benchmarks/ocr_scorer.py tests/test_ocr_scorer.py
ruff check --fix benchmarks/ocr_scorer.py tests/test_ocr_scorer.py
git add benchmarks/ocr_scorer.py tests/test_ocr_scorer.py
git commit -m "feat(ocr): fact-agreement scorer (F1 over normalized fact bag)"
```

---

## Task 3: Eval-set builder (`build_ocr_eval_set.py`)

Recomputes the OCR-hard subset, draws a deterministic stratified text-layer sample,
selects gold candidates, and writes the manifest the runner consumes.

**Files:**
- Create: `benchmarks/build_ocr_eval_set.py`
- Test: `tests/test_ocr_eval_set.py`
- Reads (no modify): `src/joist_llm/rag/extract.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ocr_eval_set.py
from __future__ import annotations

from pathlib import Path

import pypdfium2 as pdfium

from benchmarks.build_ocr_eval_set import build_manifest, is_ocr_hard, silver_path


def test_is_ocr_hard_predicate() -> None:
    # pypdf got ~nothing, silver has content -> OCR-hard
    assert is_ocr_hard(local_text="", silver_text="x" * 200, min_bytes=50) is True
    # pypdf got text -> text-layer, not OCR-hard
    assert is_ocr_hard(local_text="y" * 200, silver_text="x" * 200, min_bytes=50) is False
    # silver also empty -> fully-failed, excluded (not OCR-hard)
    assert is_ocr_hard(local_text="", silver_text="", min_bytes=50) is False


def test_silver_path_mirrors_source(tmp_path: Path) -> None:
    root = tmp_path / "training-data"
    cache = root / "_derived" / "rag_parsed"
    src = root / "(01) proj" / "bid_docs" / "plan.pdf"
    assert silver_path(src, root, cache) == cache / "(01) proj" / "bid_docs" / "plan.pdf.md"


def test_build_manifest_classifies_blank_pdf_as_ocr_hard(tmp_path: Path) -> None:
    root = tmp_path / "training-data"
    cache = root / "_derived" / "rag_parsed"
    src_dir = root / "(01) proj" / "bid_docs"
    src_dir.mkdir(parents=True)
    # a blank (text-less) PDF source -> pypdf empty
    doc = pdfium.PdfDocument.new()
    doc.new_page(612, 792)
    doc.save(str(src_dir / "scan.pdf"))
    doc.close()
    # its silver label has real content (LlamaParse filled it)
    sp = cache / "(01) proj" / "bid_docs" / "scan.pdf.md"
    sp.parent.mkdir(parents=True)
    sp.write_text("# Scan\nFoundation $1,000.00 on 03/18/25.\n" * 5)

    manifest = build_manifest(root, cache, sample_size=0, gold_size=0)
    hard = [d for d in manifest["docs"] if d["tier"] == "ocr_hard"]
    assert len(hard) == 1
    assert hard[0]["source"].endswith("scan.pdf")
    assert manifest["counts"]["ocr_hard"] == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ocr_eval_set.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'benchmarks.build_ocr_eval_set'`

- [ ] **Step 3: Write minimal implementation**

```python
# benchmarks/build_ocr_eval_set.py
"""Build the OCR benchmark eval manifest.

Recomputes the OCR-hard subset (in-scope sources whose local pypdf parse is ~empty
but whose LlamaParse silver label has content), draws a deterministic stratified
text-layer sample, and lists gold candidates. Writes ocr_eval_manifest.json, which
run_ocr_mlx.py consumes. Reuses src/joist_llm/rag/extract.py for scope/cache/parse
logic so source->silver mapping stays consistent with the parse pipeline.

Usage:
    python benchmarks/build_ocr_eval_set.py            # default sample/gold sizes
    python benchmarks/build_ocr_eval_set.py --sample 60 --gold 25
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # repo root, for the joist_llm pkg
from joist_llm.rag.extract import (  # noqa: E402  (installed editable; import works from root)
    DocxParser,
    PypdfParser,
    _cache_path,
    _in_scope,
    _page_count,
)

MANIFEST = Path(__file__).parent / "prompts" / "ocr_eval_manifest.json"
_FOLDERS = ("contract_proposal", "bid_docs", "arch_admin")


def is_ocr_hard(local_text: str, silver_text: str, min_bytes: int = 50) -> bool:
    """OCR-hard = local parse ~empty AND silver has real content (cloud OCR added
    value). If silver is also empty, the doc is fully-failed, not OCR-hard."""
    return len(local_text.strip()) < min_bytes and len(silver_text.strip()) >= min_bytes


def silver_path(source: Path, root: Path, cache: Path) -> Path:
    """Silver markdown path for a source doc (mirrors the parse cache layout)."""
    return _cache_path(root, cache, source)


def _folder_of(path: Path) -> str:
    parts = {p.lower() for p in path.parts}
    for f in _FOLDERS:
        if f in parts:
            return f
    return "other"


def _local_text(path: Path) -> str:
    parser = DocxParser() if path.suffix.lower() == ".docx" else PypdfParser()
    try:
        return parser.to_markdown(path)
    except Exception:
        return ""  # unreadable; treated below


def build_manifest(root: Path, cache: Path, sample_size: int = 60, gold_size: int = 25,
                   min_bytes: int = 50) -> dict:
    """Classify in-scope sources into ocr_hard / text_layer, draw a stratified
    sample + gold candidates, and assemble the manifest dict."""
    ocr_hard: list[dict] = []
    text_layer: list[dict] = []
    unreadable = 0

    for src in sorted(root.rglob("*")):
        if not _in_scope(src):
            continue
        sp = silver_path(src, root, cache)
        silver_text = sp.read_text(encoding="utf-8", errors="ignore") if sp.exists() else ""
        local_text = _local_text(src)
        if not local_text and not silver_text.strip():
            unreadable += 1
            continue
        rec = {
            "source": str(src),
            "silver": str(sp),
            "folder": _folder_of(src),
            "pages": _page_count(src),
        }
        if is_ocr_hard(local_text, silver_text, min_bytes):
            rec["tier"] = "ocr_hard"
            ocr_hard.append(rec)
        elif silver_text.strip():
            text_layer.append(rec)

    sample = _stratified(text_layer, sample_size)
    sample_srcs = {d["source"] for d in sample}
    for d in sample:
        d["tier"] = "sample"
    gold = _stratified([d for d in ocr_hard + sample] , gold_size)
    gold_srcs = {d["source"] for d in gold}

    docs = ocr_hard + sample
    for d in docs:
        if d["source"] in gold_srcs:
            d["gold_candidate"] = True

    return {
        "in_scope_sources": len(ocr_hard) + len(text_layer) + unreadable,
        "counts": {
            "ocr_hard": len(ocr_hard),
            "text_layer": len(text_layer),
            "unreadable": unreadable,
            "sample": len(sample),
            "gold_candidates": len(gold_srcs),
        },
        "docs": docs,
    }


def _stratified(records: list[dict], size: int) -> list[dict]:
    """Deterministic stratified pick across folders: round-robin by folder, evenly
    strided within each folder's sorted list. No randomness (reproducible)."""
    if size <= 0 or not records:
        return []
    by_folder: dict[str, list[dict]] = {}
    for r in sorted(records, key=lambda d: d["source"]):
        by_folder.setdefault(r["folder"], []).append(r)
    picked: list[dict] = []
    folders = sorted(by_folder)
    per = max(1, size // max(len(folders), 1))
    for f in folders:
        group = by_folder[f]
        if len(group) <= per:
            picked.extend(group)
            continue
        stride = len(group) / per
        picked.extend(group[int(i * stride)] for i in range(per))
    return picked[:size]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="training-data")
    ap.add_argument("--cache", default="training-data/_derived/rag_parsed")
    ap.add_argument("--sample", type=int, default=60)
    ap.add_argument("--gold", type=int, default=25)
    ap.add_argument("--out", default=str(MANIFEST))
    args = ap.parse_args()

    manifest = build_manifest(Path(args.root), Path(args.cache), args.sample, args.gold)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(manifest, indent=1))
    print(f"counts: {manifest['counts']}")
    print(f"wrote {len(manifest['docs'])} docs to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_ocr_eval_set.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Lint and commit**

```bash
ruff format benchmarks/build_ocr_eval_set.py tests/test_ocr_eval_set.py
ruff check --fix benchmarks/build_ocr_eval_set.py tests/test_ocr_eval_set.py
git add benchmarks/build_ocr_eval_set.py tests/test_ocr_eval_set.py
git commit -m "feat(ocr): eval-set builder — recompute OCR-hard subset + stratified sample"
```

---

## Task 4: OCR prompt (`ocr_extract.txt`)

**Files:**
- Create: `benchmarks/prompts/ocr_extract.txt`

- [ ] **Step 1: Write the prompt file**

```text
You are an OCR and document-transcription engine. Transcribe the page in this image
to GitHub-flavored Markdown.

Rules:
- Output ONLY the transcription. No preamble, no commentary, no explanation.
- Preserve every number, dollar amount, date, dimension, and code EXACTLY as printed.
- Reproduce tables as Markdown tables, keeping every cell. Keep headings as headings.
- Preserve reading order top-to-bottom, left-to-right.
- If a region is illegible, write [illegible] rather than guessing.
- Do not summarize, reformat units, or omit fine print.
```

- [ ] **Step 2: Verify it loads via the existing loader**

Run:
```bash
python -c "import sys; sys.path.insert(0,'.'); from benchmarks.run_benchmarks import load_prompt; print(load_prompt('ocr_extract')[:60])"
```
Expected: prints the first line of the prompt (no `FileNotFoundError`).

- [ ] **Step 3: Commit**

```bash
git add benchmarks/prompts/ocr_extract.txt
git commit -m "feat(ocr): page->markdown OCR prompt"
```

---

## Task 5: Runner (`run_ocr_mlx.py`)

Wires renderer + worker + scorer over the manifest. Reuses `run_vision_mlx.run_one`
(subprocess-per-page kill/timeout, think-block handling) so model invocation logic
is not duplicated.

**Files:**
- Create: `benchmarks/run_ocr_mlx.py`
- Test: `tests/test_ocr_runner.py`
- Reads (no modify): `benchmarks/run_vision_mlx.py`

- [ ] **Step 1: Write the core function (extracted so it is unit-testable without a model)**

Create `benchmarks/run_ocr_mlx.py` with a `score_doc` function that takes an
already-produced local markdown string and a silver path, so scoring is testable
without invoking a model:

```python
# benchmarks/run_ocr_mlx.py
"""OCR-suite runner for MLX vision-language models.

For each doc in ocr_eval_manifest.json: render its pages to PNGs (pypdfium2),
transcribe each page with the model via the existing MLX-VLM subprocess worker,
join the page markdown, and score the result against the LlamaParse silver label
with the fact-agreement metric. Applies an explicit, LOGGED per-doc page budget and
Tier-B doc cap — no silent truncation.

Usage:
    python benchmarks/run_ocr_mlx.py --tier ocr_hard --max-docs 20
    python benchmarks/run_ocr_mlx.py --model mlx-community/<ocr-model> --tier sample
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmarks.ocr_render import render_pdf_to_pngs  # noqa: E402
from benchmarks.ocr_scorer import fact_f1, markdown_similarity  # noqa: E402
from benchmarks.run_benchmarks import RESULTS_DIR, load_prompt  # noqa: E402
from benchmarks.run_vision_mlx import DEFAULT_MODEL, run_one  # noqa: E402

MANIFEST = Path(__file__).parent / "prompts" / "ocr_eval_manifest.json"


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def score_doc(local_md: str, silver_path: Path) -> dict:
    """Score one doc's joined local markdown against its silver label."""
    silver_md = silver_path.read_text(encoding="utf-8", errors="ignore") if silver_path.exists() else ""
    out = fact_f1(local_md, silver_md)
    out["md_similarity"] = markdown_similarity(local_md, silver_md)
    return out


def transcribe_doc(model: str, source: Path, prompt: str, *, dpi: int, max_side: int,
                   max_pages: int, timeout_s: int) -> tuple[str, list[dict]]:
    """Render + transcribe a doc; return (joined_markdown, per_page_cells)."""
    with tempfile.TemporaryDirectory() as td:
        pages = render_pdf_to_pngs(source, Path(td), dpi=dpi, max_side=max_side,
                                   max_pages=max_pages)
        parts: list[str] = []
        cells: list[dict] = []
        for png in pages:
            r = run_one(model, png, prompt, max_tokens=4096, timeout_s=timeout_s)
            parts.append(r.get("answer", ""))
            cells.append({"page": png.name, "error": r.get("error", ""),
                          "wall_s": r.get("wall_s"), "stats": r.get("stats", {})})
        return "\n\n".join(parts), cells


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tier", default="ocr_hard",
                    choices=["ocr_hard", "sample", "gold_candidate", "all"])
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--max-docs", type=int, default=None, help="Tier-B/run doc cap")
    ap.add_argument("--max-pages", type=int, default=8, help="Per-doc page budget")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--max-side", type=int, default=2048)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    docs = manifest["docs"]
    if args.tier == "gold_candidate":
        docs = [d for d in docs if d.get("gold_candidate")]
    elif args.tier != "all":
        docs = [d for d in docs if d["tier"] == args.tier]

    total = len(docs)
    if args.max_docs is not None and len(docs) > args.max_docs:
        log(f"CAP: tier={args.tier} has {total} docs; running first {args.max_docs} "
            f"(skipping {total - args.max_docs}). Not silent — see results JSON.")
        docs = docs[: args.max_docs]

    prompt = load_prompt("ocr_extract")
    results: list[dict] = []
    log(f"Model: {args.model}  tier={args.tier}  docs={len(docs)}/{total}  "
        f"max_pages={args.max_pages}  dpi={args.dpi}")

    for i, d in enumerate(docs, 1):
        source = Path(d["source"])
        print(f"  [{i}/{len(docs)}] {source.name} ({d['pages']}p)...", end=" ", flush=True)
        if not source.exists():
            print("MISSING source")
            results.append({**d, "error": "missing source"})
            continue
        local_md, cells = transcribe_doc(
            args.model, source, prompt, dpi=args.dpi, max_side=args.max_side,
            max_pages=args.max_pages, timeout_s=args.timeout)
        sc = score_doc(local_md, Path(d["silver"]))
        page_errors = sum(1 for c in cells if c["error"])
        row = {**d, **sc, "pages_run": len(cells), "page_errors": page_errors,
               "cells": cells}
        results.append(row)
        print(f"f1={sc['f1']} sim={sc['md_similarity']} page_err={page_errors}")

    ok = [r for r in results if "f1" in r]
    mean_f1 = round(sum(r["f1"] for r in ok) / len(ok), 4) if ok else 0.0
    print("\n" + "=" * 70)
    print(f"OCR-SUITE (MLX) — {args.model}  tier={args.tier}")
    print(f"  docs scored: {len(ok)}/{len(docs)} (of {total} in tier)   mean F1: {mean_f1}")
    print("=" * 70)

    RESULTS_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"ocr-suite-mlx-{ts}.json"
    out.write_text(json.dumps({
        "runtime": "mlx-vlm", "model": args.model, "tier": args.tier,
        "tier_total": total, "docs_run": len(docs), "dpi": args.dpi,
        "max_pages": args.max_pages, "mean_f1": mean_f1, "results": results,
    }, indent=1))
    print(f"saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Write the failing test (scores without a model)**

```python
# tests/test_ocr_runner.py
from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.run_ocr_mlx import score_doc


def test_score_doc_against_silver(tmp_path: Path) -> None:
    silver = tmp_path / "doc.pdf.md"
    silver.write_text("Foundation $1,250.00 due 03/18/25. 16 joists.")
    out = score_doc("Foundation $1,250.00 due 03/18/25. 16 joists.", silver)
    assert out["f1"] == 1.0
    assert "md_similarity" in out


def test_score_doc_missing_silver_is_zero(tmp_path: Path) -> None:
    out = score_doc("some text 123", tmp_path / "nope.md")
    assert out["f1"] == 0.0


@pytest.mark.slow
def test_end_to_end_one_doc(tmp_path: Path) -> None:
    """Hardware/model-dependent: render -> MLX-VLM -> score on one blank PDF.
    Skipped unless `-m slow` and an MLX model is available."""
    import pypdfium2 as pdfium

    from benchmarks.run_ocr_mlx import transcribe_doc

    src = tmp_path / "scan.pdf"
    doc = pdfium.PdfDocument.new()
    doc.new_page(612, 792)
    doc.save(str(src))
    doc.close()
    from benchmarks.run_vision_mlx import DEFAULT_MODEL, MLX_VLM_PYTHON

    if not MLX_VLM_PYTHON.exists():
        pytest.skip("mlx-vlm not installed")
    md, cells = transcribe_doc(DEFAULT_MODEL, src, "Transcribe.", dpi=100,
                               max_side=1024, max_pages=1, timeout_s=120)
    assert len(cells) == 1
```

- [ ] **Step 3: Run the fast tests to verify they pass (slow test deselected)**

Run: `python -m pytest tests/test_ocr_runner.py -v -m "not slow"`
Expected: PASS (2 passed, 1 deselected)

- [ ] **Step 4: Lint and commit**

```bash
ruff format benchmarks/run_ocr_mlx.py tests/test_ocr_runner.py
ruff check --fix benchmarks/run_ocr_mlx.py tests/test_ocr_runner.py
git add benchmarks/run_ocr_mlx.py tests/test_ocr_runner.py
git commit -m "feat(ocr): MLX OCR-suite runner — render, transcribe, score vs silver"
```

---

## Task 6: Generate the manifest and run the full suite (manual, hardware-dependent)

This task produces the real eval manifest and the first benchmark numbers. It is
operational (spends time/GPU), not a code change — no new tests.

- [ ] **Step 1: Generate the real manifest**

Run: `python benchmarks/build_ocr_eval_set.py --sample 60 --gold 25`
Expected: prints `counts: {'ocr_hard': 505, ...}` (matches the spec's measured scan)
and writes `benchmarks/prompts/ocr_eval_manifest.json`.

- [ ] **Step 2: Verify the full fast test suite is green**

Run: `python -m pytest tests/test_ocr_render.py tests/test_ocr_scorer.py tests/test_ocr_eval_set.py tests/test_ocr_runner.py -v -m "not slow"`
Expected: all pass.

- [ ] **Step 3: Smoke-test each candidate model on ONE doc before any full run**

For each candidate model (general VLM first — Kimi-VL-A3B is proven to fit; then the
dedicated doc-OCR models, each only if an mlx-vlm build exists):

Run: `python benchmarks/run_ocr_mlx.py --model <model-id> --tier ocr_hard --max-docs 1 --max-pages 2`
Expected: a non-error `f1=…` line and a saved results JSON. If a model has no MLX
build or OOMs, drop it from the roster with a one-line note in the run log (no silent
omission, per the spec).

- [ ] **Step 4: Run the budgeted tiers per surviving model**

```bash
# Tier B (OCR-hard) — all 29 contract_proposal + a capped draw from the rest
python benchmarks/run_ocr_mlx.py --model <model-id> --tier ocr_hard --max-docs 80 --max-pages 8
# Tier C (stratified text-layer sample)
python benchmarks/run_ocr_mlx.py --model <model-id> --tier sample --max-pages 8
# Gold candidates (after the ~25 hand-verified gold .md files exist; see Step 5)
python benchmarks/run_ocr_mlx.py --model <model-id> --tier gold_candidate --max-pages 8
```
Expected: one `ocr-suite-mlx-<ts>.json` per run with a `mean_f1` and per-doc rows.

- [ ] **Step 5: Hand-verify the gold anchor (calibration)**

For the ~25 gold candidates flagged in the manifest, create human-verified markdown
under `benchmarks/prompts/ocr_gold/<doc-id>.md` (transcribe the source by hand /
correct the silver). Then compare, for each model, `fact_f1(local, gold)` vs
`fact_f1(silver, gold)` to confirm whether silver-agreement tracks truth and whether
any local model beats LlamaParse on the OCR-hard cases. Record findings in
`docs/` (a new `ocr-benchmark-findings.md`), mirroring the reasoning/cleanup-suite
findings write-ups.

---

## Self-Review

**Spec coverage:**
- Renderer (pypdfium2, per-page, downscale-to-ceiling) → Task 1. ✓
- Field/content-agreement metric + diagnostic similarity → Task 2. ✓
- Gold anchor (validate proxy, surface local-beats-silver) → Task 2 test + Task 6 Step 5. ✓
- OCR-hard recompute + stratified sample + silver mapping → Task 3. ✓
- Tier B explicit logged budget / no silent truncation → Task 5 (`CAP:` log) + Task 6 Step 4. ✓
- 26 unreadable PDFs excluded → Task 3 (`unreadable` count, skipped). ✓
- Model roster, smoke-test-before-full-run, drop-with-note → Task 6 Steps 3–4. ✓
- One page per subprocess bounds memory → Task 5 (`run_one` per page). ✓
- Error handling (timeout/exit/no-result → failure cell) → inherited from `run_one`; per-page errors counted in Task 5. ✓
- Tier-2 downstream RAG (finalist-only, deferred) → not built (correctly deferred per spec). ✓

**Placeholder scan:** No TBD/TODO; every code step shows complete code; commands have expected output. ✓

**Type consistency:** `fact_f1`/`score_doc` return dicts with `f1`; runner reads `r["answer"]`/`r["error"]`/`r["wall_s"]`/`r["stats"]` exactly as `run_vision_mlx.run_one` returns them; `render_pdf_to_pngs` signature matches its call in `transcribe_doc`; `is_ocr_hard`/`silver_path`/`build_manifest` signatures match their tests. ✓
