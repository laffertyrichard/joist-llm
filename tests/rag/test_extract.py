from pathlib import Path

import pytest

from joist_llm.rag.extract import chunk_text, parse_documents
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
    _make_doc(tmp_path, "2513R_a", "invoices", "inv.pdf")           # out of scope
    cache = tmp_path / "_derived" / "rag_parsed"
    parser = FakeParser()

    stats = parse_documents(tmp_path, cache, parser)
    assert stats["parsed"] == 1
    assert (cache / "2513R_a" / "contract_proposal" / "prop.pdf.md").read_text().startswith("fake markdown")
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
    assert (cache / "2513R_a" / "arch_admin" / "spec.pdf.md").read_text().startswith("local fallback")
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
