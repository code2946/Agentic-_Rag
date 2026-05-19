"""PDF text extraction via pypdf."""

from __future__ import annotations

import io

from pypdf import PdfReader


def extract_text(pdf_bytes: bytes, max_pages: int = 40) -> str:
    """Extract plain text from a PDF byte blob. Stops at ``max_pages`` to bound work."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    parts: list[str] = []
    for i, page in enumerate(reader.pages):
        if i >= max_pages:
            break
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            continue
    text = "\n".join(parts)
    return _clean(text)


def _clean(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines)
