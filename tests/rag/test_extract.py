import pytest

from joist_llm.rag.extract import chunk_text


def test_chunk_text_short_returns_single():
    assert chunk_text("a short line") == ["a short line"]
    assert chunk_text("   ") == []


def test_chunk_text_windows_with_overlap():
    text = "".join(chr(33 + (i % 90)) for i in range(2500))
    chunks = chunk_text(text, size=1000, overlap=150)
    assert len(chunks) == 3
    assert all(len(c) <= 1000 for c in chunks)
    # window 2 starts at step = size - overlap = 850
    assert chunks[1] == text[850:1850]
    # consecutive chunks overlap by exactly `overlap` characters
    assert chunks[0][-150:] == chunks[1][:150]


def test_chunk_text_rejects_overlap_ge_size():
    with pytest.raises(ValueError):
        chunk_text("anything", size=100, overlap=100)
