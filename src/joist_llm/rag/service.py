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
