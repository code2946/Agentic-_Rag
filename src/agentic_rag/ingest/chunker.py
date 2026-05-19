"""Recursive character chunker. Standalone — no langchain dependency for testability."""

from __future__ import annotations

DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    separators: list[str] | None = None,
) -> list[str]:
    """Split text into overlapping chunks, preferring semantic boundaries."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    text = (text or "").strip()
    if not text:
        return []
    seps = separators or DEFAULT_SEPARATORS
    return _split(text, chunk_size, chunk_overlap, seps)


def _split(text: str, size: int, overlap: int, seps: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    sep = next((s for s in seps if s and s in text), "")
    pieces = text.split(sep) if sep else [text[i : i + size] for i in range(0, len(text), size)]

    chunks: list[str] = []
    buf = ""
    for piece in pieces:
        candidate = (buf + sep + piece) if buf else piece
        if len(candidate) <= size:
            buf = candidate
            continue
        if buf:
            chunks.append(buf)
        if len(piece) > size:
            chunks.extend(_split(piece, size, overlap, seps[1:] or [""]))
            buf = ""
        else:
            buf = piece
    if buf:
        chunks.append(buf)

    if overlap > 0 and len(chunks) > 1:
        overlapped: list[str] = [chunks[0]]
        for prev, cur in zip(chunks, chunks[1:], strict=False):
            tail = prev[-overlap:]
            overlapped.append((tail + " " + cur).strip())
        chunks = overlapped
    return [c for c in chunks if c]
