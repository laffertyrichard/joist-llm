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
        text = md.read_text(encoding="utf-8")  # round-trips Task 2's UTF-8 cache write
        for ordinal, piece in enumerate(chunk_text(text, chunk_size, overlap)):
            chunks.append((project, str(md), ordinal, piece))

    vectors = embedder.embed([c[3] for c in chunks]) if chunks else []
    if len(vectors) != len(chunks):
        raise ValueError(
            f"embedder returned {len(vectors)} vectors for {len(chunks)} chunks"
        )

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
    """Return the k nearest chunks to `query` with provenance and distance score.

    Raises sqlite3.OperationalError if the index has not been built yet (no rag_* tables).
    """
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
