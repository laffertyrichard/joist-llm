"""Phase C follow-up: local RAG over the proposal/bid/spec corpus.

Two stages: parse_documents (cloud LlamaParse -> cached markdown) then
build_index/retrieve (local sqlite-vec). Parser and Embedder are injected so the
pipeline is testable offline.
"""
from __future__ import annotations

from joist_llm.rag.extract import chunk_text, parse_documents
from joist_llm.rag.index import build_index, retrieve

__all__ = [
    "chunk_text",
    "parse_documents",
    "build_index",
    "retrieve",
]
