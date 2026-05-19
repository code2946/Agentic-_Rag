from agentic_rag.ingest.chunker import chunk_text


def test_empty_returns_empty():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_short_text_single_chunk():
    out = chunk_text("hello world", chunk_size=100, chunk_overlap=10)
    assert out == ["hello world"]


def test_long_text_splits():
    text = ("Para one. " * 50) + "\n\n" + ("Para two. " * 50)
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 400 for c in chunks)  # generous bound after overlap


def test_overlap_must_be_smaller_than_size():
    import pytest
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, chunk_overlap=10)
