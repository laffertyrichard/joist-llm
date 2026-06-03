from joist_llm.rag.extract import chunk_text


def test_chunk_text_short_returns_single():
    assert chunk_text("a short line") == ["a short line"]
    assert chunk_text("   ") == []


def test_chunk_text_windows_with_overlap():
    text = "x" * 2500
    chunks = chunk_text(text, size=1000, overlap=150)
    assert len(chunks) == 3
    assert all(len(c) <= 1000 for c in chunks)
    # consecutive chunks overlap by `overlap` characters
    assert chunks[0][-150:] == chunks[1][:150]
