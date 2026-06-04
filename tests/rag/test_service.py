import sqlite3
from pathlib import Path

import pytest

from joist_llm.rag.index import build_index
from joist_llm.rag.service import IndexUnavailableError, format_context, Retriever
from tests.rag.stubs import StubEmbedder


def test_format_context_labels_each_hit_with_provenance():
    hits = [
        {
            "project": "2599R_b",
            "source_path": "/x/spec.md",
            "ordinal": 0,
            "text": "install new roof framing",
            "score": 0.1,
        },
        {
            "project": "2513R_a",
            "source_path": "/y/proposal.md",
            "ordinal": 3,
            "text": "demolition of kitchen tile",
            "score": 0.4,
        },
    ]
    block = format_context(hits)
    assert "[1]" in block and "[2]" in block
    assert "2599R_b" in block and "spec.md" in block
    assert "install new roof framing" in block
    assert block.startswith("[1] 2599R_b :: spec.md #0\n")  # exact label shape + ordinal
    assert "\n\n" in block  # entries are double-newline separated
    assert "#3" in block  # second hit's ordinal rendered


def test_format_context_empty_is_empty_string():
    assert format_context([]) == ""


def _fixture_db(tmp_path: Path) -> Path:
    parsed = tmp_path / "rag_parsed"
    (parsed / "2599R_b").mkdir(parents=True)
    (parsed / "2599R_b" / "spec.md").write_text("install new roof framing and trusses")
    (parsed / "2513R_a").mkdir(parents=True)
    (parsed / "2513R_a" / "proposal.md").write_text("demolition of the existing kitchen tile")
    db = tmp_path / "construction.db"
    build_index(parsed, db, StubEmbedder())
    return db


def test_retrieve_context_returns_grounded_block_and_sources(tmp_path):
    db = _fixture_db(tmp_path)
    r = Retriever(db, StubEmbedder(), top_k=1)
    ctx = r.retrieve_context("roof framing and trusses")
    assert ctx.grounded is True
    assert "roof framing" in ctx.block
    assert len(ctx.sources) == 1
    assert ctx.sources[0]["project"] == "2599R_b"
    assert "source" in ctx.sources[0]
    assert "score" in ctx.sources[0]


def test_retrieve_context_missing_index_raises_index_unavailable(tmp_path):
    empty = tmp_path / "no_index.db"  # file does not exist -> file-missing branch
    r = Retriever(empty, StubEmbedder())
    with pytest.raises(IndexUnavailableError):
        r.retrieve_context("anything")


def test_retrieve_context_existing_db_without_rag_tables_raises_index_unavailable(tmp_path):
    db = tmp_path / "bare.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE other_table (id INTEGER)")
    con.commit()
    con.close()
    r = Retriever(db, StubEmbedder())
    with pytest.raises(IndexUnavailableError):
        r.retrieve_context("anything")


def test_retrieve_context_empty_index_is_not_grounded(tmp_path):
    parsed = tmp_path / "rag_parsed"
    parsed.mkdir()
    db = tmp_path / "empty.db"
    build_index(parsed, db, StubEmbedder())
    r = Retriever(db, StubEmbedder(), top_k=5)
    ctx = r.retrieve_context("anything")
    assert ctx.grounded is False
    assert ctx.block == ""
    assert ctx.sources == []
