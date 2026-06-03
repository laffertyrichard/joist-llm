import importlib.util

import pytest

from joist_llm.rag.embed import Embedder
from tests.rag.stubs import StubEmbedder


def test_stub_satisfies_embedder_protocol():
    emb: Embedder = StubEmbedder()
    vecs = emb.embed(["hello world", "hello"])
    assert len(vecs) == 2
    assert all(len(v) == emb.dim for v in vecs)


@pytest.mark.slow
@pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is None,
    reason="sentence-transformers not installed (rag-cloud extra)",
)
def test_sentence_transformer_embedder_real():
    from joist_llm.rag.embed import SentenceTransformerEmbedder

    emb = SentenceTransformerEmbedder()
    vecs = emb.embed(["a roof framing bid"])
    assert len(vecs) == 1
    assert len(vecs[0]) == emb.dim
