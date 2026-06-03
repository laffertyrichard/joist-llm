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
