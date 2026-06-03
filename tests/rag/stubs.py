"""Offline test doubles for the injected Parser and Embedder."""
from __future__ import annotations

import math
from pathlib import Path


class FakeParser:
    """Returns canned markdown; optionally raises to exercise the fallback path."""

    def __init__(self, text: str = "fake markdown", fail: bool = False):
        self._text = text
        self._fail = fail
        self.calls: list[str] = []

    def to_markdown(self, path: Path) -> str:
        self.calls.append(str(path))
        if self._fail:
            raise RuntimeError("parser unavailable")
        return f"{self._text} :: {path.name}"


class StubEmbedder:
    """Deterministic bag-of-tokens embedder — no model, no network."""

    dim = 16

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            v = [0.0] * self.dim
            for tok in t.lower().split():
                v[hash(tok) % self.dim] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out
