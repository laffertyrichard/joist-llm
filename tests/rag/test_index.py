import sqlite3
from pathlib import Path

from joist_llm.rag.extract import parse_documents
from joist_llm.rag.index import build_index, retrieve
from tests.rag.stubs import FakeParser, StubEmbedder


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


def test_build_index_idempotent_and_preserves_foreign_tables(tmp_path):
    parsed = tmp_path / "rag_parsed"
    _parsed(parsed, "p", "a.md", "kitchen cabinets and countertops")
    _parsed(parsed, "p", "b.md", "electrical panel upgrade")
    db = tmp_path / "construction.db"

    # a pre-existing foundation table that build_index must never touch
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE catalog (id INTEGER PRIMARY KEY, sku TEXT)")
    con.execute("INSERT INTO catalog (sku) VALUES ('joist-2x10')")
    con.commit()
    con.close()

    emb = StubEmbedder()
    first = build_index(parsed, db, emb)
    second = build_index(parsed, db, emb)  # re-run must not double or corrupt
    assert first == second == 2

    con = sqlite3.connect(db)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "catalog" in tables and "rag_chunks" in tables
        assert con.execute("SELECT COUNT(*) FROM catalog").fetchone()[0] == 1
        assert con.execute("SELECT sku FROM catalog").fetchone()[0] == "joist-2x10"
    finally:
        con.close()


def _corpus_doc(root: Path, project: str, folder: str, name: str):
    d = root / project / folder
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text("doc bytes")


def test_parse_to_index_to_retrieve_seam(tmp_path):
    # parse_documents output must feed build_index directly; same-stem docs in two
    # scope folders must survive end to end as two distinct, retrievable chunks.
    corpus = tmp_path / "corpus"
    _corpus_doc(corpus, "2513R_a", "bid_docs", "spec.pdf")
    _corpus_doc(corpus, "2513R_a", "arch_admin", "spec.pdf")
    cache = tmp_path / "_derived" / "rag_parsed"
    pstats = parse_documents(corpus, cache, FakeParser(text="roof framing scope"))
    assert pstats["parsed"] == 2

    db = tmp_path / "construction.db"
    emb = StubEmbedder()
    n = build_index(cache, db, emb)
    assert n == 2  # both docs chunked, neither silently dropped

    hits = retrieve(db, "roof framing scope", emb, k=2)
    assert len(hits) == 2
    assert all(h["project"] == "2513R_a" for h in hits)  # project derivation survives nesting
    names = sorted(Path(h["source_path"]).name for h in hits)
    assert names == ["spec.pdf.md", "spec.pdf.md"]
