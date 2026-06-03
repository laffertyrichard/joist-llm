"""Embedding behind a protocol so the index/retrieve pipeline is testable offline.
The real embedder runs sentence-transformers on MPS; tests inject a stub.
"""
from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Local embeddings via sentence-transformers on MPS. Lazy-loads the model."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", device: str = "mps"):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device=device)

    @property
    def dim(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [list(map(float, v)) for v in vectors]
