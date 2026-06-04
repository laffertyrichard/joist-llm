"""Shared retrieval seam: load embedder + index once, return grounded context.

Both /query and /chat depend on this so corpus knowledge reaches the model from
one place. See docs/superpowers/specs/2026-06-03-rag-grounded-joist-chat-design.md.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from joist_llm.rag.embed import Embedder
from joist_llm.rag.index import retrieve


class IndexUnavailableError(RuntimeError):
    """Raised when the RAG index has not been built (rag_* tables absent)."""


@dataclass
class RetrievedContext:
    block: str
    sources: list[dict]
    grounded: bool


def format_context(hits: list[dict]) -> str:
    """Render retrieved chunks into a labelled, promptable block. Deterministic."""
    if not hits:
        return ""
    parts = []
    for i, h in enumerate(hits, 1):
        label = f"[{i}] {h['project']} :: {Path(h['source_path']).name} #{h['ordinal']}"
        parts.append(f"{label}\n{h['text']}")
    return "\n\n".join(parts)


class Retriever:
    """Holds the embedder + index path; retrieves grounded context per query.

    Construct once and reuse — the embedder is expensive to build. Endpoints get
    the shared instance via joist_llm.main.get_retriever().
    """

    def __init__(self, db_path: Path, embedder: Embedder, top_k: int = 5) -> None:
        self._db = Path(db_path)
        self._embedder = embedder
        self._k = top_k

    def retrieve_context(self, question: str, k: int | None = None) -> RetrievedContext:
        if not self._db.exists():
            raise IndexUnavailableError(f"RAG index not found at {self._db}")
        try:
            hits = retrieve(self._db, question, self._embedder, self._k if k is None else k)
        except sqlite3.OperationalError as e:  # rag_* tables absent or DB unreadable
            raise IndexUnavailableError(str(e)) from e
        sources = [
            {
                "project": h["project"],
                "source": h["source_path"],
                "ordinal": h["ordinal"],
                "score": h["score"],
            }
            for h in hits
        ]
        return RetrievedContext(block=format_context(hits), sources=sources, grounded=bool(hits))
