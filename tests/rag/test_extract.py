import importlib.util
import os
import types
from pathlib import Path

import pytest

from joist_llm.rag.extract import (
    _join_markdown_pages,
    chunk_text,
    find_empty_cached,
    parse_documents,
    reparse_empty,
)
from tests.rag.stubs import FakeParser


def test_chunk_text_short_returns_single():
    assert chunk_text("a short line") == ["a short line"]
    assert chunk_text("   ") == []


def test_chunk_text_windows_with_overlap():
    text = "".join(chr(33 + (i % 90)) for i in range(2500))
    chunks = chunk_text(text, size=1000, overlap=150)
    assert len(chunks) == 3
    assert all(len(c) <= 1000 for c in chunks)
    # window 2 starts at step = size - overlap = 850
    assert chunks[1] == text[850:1850]
    # consecutive chunks overlap by exactly `overlap` characters
    assert chunks[0][-150:] == chunks[1][:150]


def test_chunk_text_rejects_overlap_ge_size():
    with pytest.raises(ValueError):
        chunk_text("anything", size=100, overlap=100)


def _make_doc(root: Path, project: str, folder: str, name: str):
    d = root / project / folder
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text("doc bytes")


def test_parse_documents_caches_in_scope_only(tmp_path):
    _make_doc(tmp_path, "2513R_a", "contract_proposal", "prop.pdf")  # in scope
    _make_doc(tmp_path, "2513R_a", "invoices", "inv.pdf")  # out of scope
    cache = tmp_path / "_derived" / "rag_parsed"
    parser = FakeParser()

    stats = parse_documents(tmp_path, cache, parser)
    assert stats["parsed"] == 1
    assert (
        (cache / "2513R_a" / "contract_proposal" / "prop.pdf.md")
        .read_text()
        .startswith("fake markdown")
    )
    assert not (cache / "2513R_a" / "invoices" / "inv.pdf.md").exists()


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
    assert (
        (cache / "2513R_a" / "arch_admin" / "spec.pdf.md").read_text().startswith("local fallback")
    )
    assert stats["fallback_used"] == 1


def test_parse_documents_respects_max_docs(tmp_path):
    _make_doc(tmp_path, "2513R_a", "contract_proposal", "a.pdf")
    _make_doc(tmp_path, "2513R_a", "contract_proposal", "b.pdf")
    cache = tmp_path / "_derived" / "rag_parsed"
    stats = parse_documents(tmp_path, cache, FakeParser(), max_docs=1)
    assert stats["parsed"] == 1


def test_parse_documents_respects_max_pages(tmp_path):
    # non-pdf docs count as 1 page each; budget of 1 admits exactly one
    _make_doc(tmp_path, "2513R_a", "contract_proposal", "a.docx")
    _make_doc(tmp_path, "2513R_a", "contract_proposal", "b.docx")
    cache = tmp_path / "_derived" / "rag_parsed"
    stats = parse_documents(tmp_path, cache, FakeParser(), max_pages=1)
    assert stats["parsed"] == 1
    assert stats["pages_used"] == 1


def test_parse_documents_counts_failures_without_fallback(tmp_path):
    _make_doc(tmp_path, "2513R_a", "bid_docs", "x.pdf")
    cache = tmp_path / "_derived" / "rag_parsed"
    stats = parse_documents(tmp_path, cache, FakeParser(fail=True))  # no fallback
    assert stats["parsed"] == 0
    assert stats["failed"] == 1


def test_parse_documents_distinguishes_same_stem_across_folders(tmp_path):
    # same project + stem in two scope folders must NOT collide (both parsed)
    _make_doc(tmp_path, "2513R_a", "bid_docs", "spec.pdf")
    _make_doc(tmp_path, "2513R_a", "arch_admin", "spec.pdf")
    cache = tmp_path / "_derived" / "rag_parsed"
    stats = parse_documents(tmp_path, cache, FakeParser())
    assert stats["parsed"] == 2
    assert (cache / "2513R_a" / "bid_docs" / "spec.pdf.md").exists()
    assert (cache / "2513R_a" / "arch_admin" / "spec.pdf.md").exists()


def test_parse_documents_distinguishes_same_stem_different_suffix(tmp_path):
    # pdf + docx with identical stem in one folder must NOT collide
    _make_doc(tmp_path, "2513R_a", "contract_proposal", "deal.pdf")
    _make_doc(tmp_path, "2513R_a", "contract_proposal", "deal.docx")
    cache = tmp_path / "_derived" / "rag_parsed"
    stats = parse_documents(tmp_path, cache, FakeParser())
    assert stats["parsed"] == 2
    assert (cache / "2513R_a" / "contract_proposal" / "deal.pdf.md").exists()
    assert (cache / "2513R_a" / "contract_proposal" / "deal.docx.md").exists()


def test_find_empty_cached_lists_only_tiny_cache_entries(tmp_path):
    _make_doc(tmp_path, "p", "bid_docs", "drawing.pdf")
    _make_doc(tmp_path, "p", "bid_docs", "scope.pdf")
    cache = tmp_path / "_derived" / "rag_parsed"
    (cache / "p" / "bid_docs").mkdir(parents=True)
    (cache / "p" / "bid_docs" / "drawing.pdf.md").write_text("")
    (cache / "p" / "bid_docs" / "scope.pdf.md").write_text(
        "real extracted scope text that is well over the fifty byte threshold"
    )
    empties = find_empty_cached(tmp_path, cache, min_bytes=50)
    assert [p.name for p in empties] == ["drawing.pdf"]


def test_reparse_empty_overwrites_only_empties(tmp_path):
    _make_doc(tmp_path, "p", "bid_docs", "drawing.pdf")
    _make_doc(tmp_path, "p", "bid_docs", "scope.pdf")
    cache = tmp_path / "_derived" / "rag_parsed"
    (cache / "p" / "bid_docs").mkdir(parents=True)
    scope_text = "real extracted scope text that is well over the fifty byte threshold"
    (cache / "p" / "bid_docs" / "drawing.pdf.md").write_text("")
    (cache / "p" / "bid_docs" / "scope.pdf.md").write_text(scope_text)
    ocr_text = "ocr text recovered from the scanned drawing well over fifty bytes long"
    stats = reparse_empty(tmp_path, cache, FakeParser(text=ocr_text), min_bytes=50)
    assert stats["reparsed"] == 1
    assert stats["still_empty"] == 0
    assert (cache / "p" / "bid_docs" / "drawing.pdf.md").read_text().startswith(ocr_text)
    assert (cache / "p" / "bid_docs" / "scope.pdf.md").read_text() == scope_text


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
    d = cache / "p" / "bid_docs"
    d.mkdir(parents=True)
    (d / "a.docx.md").write_text("")
    (d / "b.docx.md").write_text("")
    ocr_text = "recovered ocr text that comfortably exceeds the fifty byte minimum here"
    stats = reparse_empty(tmp_path, cache, FakeParser(text=ocr_text), min_bytes=50, max_pages=1)
    assert stats["reparsed"] == 1


def test_find_empty_cached_includes_uncached_docs(tmp_path):
    _make_doc(tmp_path, "p", "bid_docs", "never_parsed.pdf")
    cache = tmp_path / "_derived" / "rag_parsed"
    cache.mkdir(parents=True)
    empties = find_empty_cached(tmp_path, cache, min_bytes=50)
    assert [p.name for p in empties] == ["never_parsed.pdf"]


def test_join_markdown_pages_joins_success_skips_failed():
    """_join_markdown_pages must short-circuit on success=False before touching .markdown."""
    fake = types.SimpleNamespace(
        pages=[
            types.SimpleNamespace(success=True, markdown="page one text"),
            # Failed page has no .markdown attribute — filter must not touch it.
            types.SimpleNamespace(success=False, error="ocr failed"),
            types.SimpleNamespace(success=True, markdown="page three text"),
        ]
    )
    assert _join_markdown_pages(fake) == "page one text\n\npage three text"


def test_reparse_empty_max_docs_caps_attempts_including_still_empty(tmp_path):
    """max_docs must cap attempt count — still_empty docs count as attempts."""
    cache = tmp_path / "_derived" / "rag_parsed"
    d = cache / "p" / "bid_docs"
    d.mkdir(parents=True)
    for name in ("a.pdf", "b.pdf", "c.pdf"):
        _make_doc(tmp_path, "p", "bid_docs", name)
        (d / f"{name}.md").write_text("")
    # FakeParser(text="") -> ":: <name>" after strip ~8 bytes < 50 -> still_empty
    parser = FakeParser(text="")
    stats = reparse_empty(tmp_path, cache, parser, min_bytes=50, max_docs=2)
    assert stats["still_empty"] == 2
    assert stats["reparsed"] == 0
    # Exactly 2 parse attempts were made
    assert len(parser.calls) == 2
    # The 3rd doc (sorted last: c.pdf) was never attempted — cache still empty string
    assert (d / "c.pdf.md").read_text() == ""


def test_reparse_empty_counts_failed(tmp_path):
    """A parser that always raises should be counted as failed, not still_empty or reparsed."""
    _make_doc(tmp_path, "p", "bid_docs", "broken.pdf")
    cache = tmp_path / "_derived" / "rag_parsed"
    d = cache / "p" / "bid_docs"
    d.mkdir(parents=True)
    (d / "broken.pdf.md").write_text("")
    stats = reparse_empty(tmp_path, cache, FakeParser(fail=True), min_bytes=50)
    assert stats["failed"] == 1
    assert stats["reparsed"] == 0
    assert stats["still_empty"] == 0


@pytest.mark.slow
@pytest.mark.skipif(
    not os.environ.get("LLAMA_CLOUD_API_KEY")
    or importlib.util.find_spec("llama_cloud") is None
    or not Path(os.environ.get("LLAMAPARSE_TEST_DOC", "")).is_file(),
    reason="needs LLAMA_CLOUD_API_KEY + llama-cloud SDK + LLAMAPARSE_TEST_DOC pointing to a real file",
)
def test_llamaparse_v2_agentic_extracts_markdown():
    """Live check that the v2 agentic parser returns OCR markdown for a scanned doc.
    Set LLAMAPARSE_TEST_DOC to a known image-only PDF path and set LLAMA_CLOUD_API_KEY.
    """
    from joist_llm.rag.extract import LlamaParseParser

    sample = Path(os.environ["LLAMAPARSE_TEST_DOC"])
    md = LlamaParseParser(tier="agentic").to_markdown(sample)
    assert len(md.strip()) > 50
