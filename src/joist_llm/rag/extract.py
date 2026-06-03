"""Local text extraction + chunking, and the quota-metered parse cache (Task 2).

This task adds only chunk_text; the Parser protocol and parse_documents are added in
Task 2 so the module grows in reviewable steps.
"""
from __future__ import annotations


def chunk_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Split text into overlapping character windows. Deterministic, dep-free."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    step = size - overlap
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks
