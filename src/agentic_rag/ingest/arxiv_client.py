"""arXiv API client. Uses the Atom feed at export.arxiv.org/api/query."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import feedparser
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

ARXIV_BASE = "https://export.arxiv.org/api/query"


@dataclass(slots=True)
class ArxivPaper:
    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    pdf_url: str
    published_at: datetime | None


def _parse_entry(entry) -> ArxivPaper:
    raw_id = entry.id.rsplit("/", 1)[-1]
    arxiv_id = raw_id.split("v")[0] if "v" in raw_id else raw_id
    pdf_url = next(
        (link.href for link in entry.links if getattr(link, "type", "") == "application/pdf"),
        f"https://arxiv.org/pdf/{arxiv_id}.pdf",
    )
    try:
        published = datetime.fromisoformat(entry.published.replace("Z", "+00:00"))
    except Exception:
        published = None
    return ArxivPaper(
        arxiv_id=arxiv_id,
        title=entry.title.strip().replace("\n", " "),
        authors=[a.name for a in entry.get("authors", [])],
        abstract=entry.summary.strip().replace("\n", " "),
        categories=[t.term for t in entry.get("tags", [])],
        pdf_url=pdf_url,
        published_at=published,
    )


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
def search(category: str, max_results: int = 30, start: int = 0) -> list[ArxivPaper]:
    """Query arXiv for the most recent papers in a category."""
    params = {
        "search_query": f"cat:{category}",
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "start": str(start),
        "max_results": str(max_results),
    }
    with httpx.Client(timeout=30.0) as client:
        r = client.get(ARXIV_BASE, params=params)
        r.raise_for_status()
        feed = feedparser.parse(r.text)
    return [_parse_entry(e) for e in feed.entries]


def fetch_pdf(url: str) -> bytes:
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        r = client.get(url)
        r.raise_for_status()
        return r.content
