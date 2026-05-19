"""Ingestion pipeline: arXiv → Postgres → OpenSearch.

CLI:
    python -m agentic_rag.ingest --category cs.AI --max 30
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime

from sqlalchemy import select

from agentic_rag.db.models import Chunk, Paper
from agentic_rag.db.session import session_scope
from agentic_rag.ingest.arxiv_client import ArxivPaper, fetch_pdf, search
from agentic_rag.ingest.chunker import chunk_text
from agentic_rag.ingest.pdf_parser import extract_text
from agentic_rag.search.embedder import get_embedder
from agentic_rag.search.opensearch_client import get_client

log = logging.getLogger("ingest")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")


def _existing_ids(session, arxiv_ids: list[str]) -> set[str]:
    if not arxiv_ids:
        return set()
    rows = session.execute(
        select(Paper.arxiv_id).where(Paper.arxiv_id.in_(arxiv_ids))
    ).scalars().all()
    return set(rows)


def _persist_paper(session, paper: ArxivPaper, chunks: list[str]) -> Paper:
    row = Paper(
        arxiv_id=paper.arxiv_id,
        title=paper.title,
        authors=", ".join(paper.authors),
        abstract=paper.abstract,
        categories=", ".join(paper.categories),
        pdf_url=paper.pdf_url,
        published_at=paper.published_at,
    )
    session.add(row)
    session.flush()
    for i, content in enumerate(chunks):
        session.add(Chunk(paper_id=row.id, chunk_index=i, content=content))
    return row


def _index_chunks(client, index: str, paper: Paper, chunks: list[str], embedder) -> None:
    if not chunks:
        return
    vectors = embedder.encode(chunks)
    bulk: list[dict] = []
    for i, (content, vec) in enumerate(zip(chunks, vectors, strict=False)):
        doc_id = f"{paper.arxiv_id}-{i}"
        bulk.append({"index": {"_index": index, "_id": doc_id}})
        bulk.append(
            {
                "arxiv_id": paper.arxiv_id,
                "title": paper.title,
                "authors": paper.authors,
                "categories": paper.categories,
                "chunk_index": i,
                "content": content,
                "embedding": vec,
                "published_at": (
                    paper.published_at.isoformat() if paper.published_at else None
                ),
            }
        )
    client.bulk(body=bulk, refresh=False)


def run(category: str, max_results: int) -> None:
    log.info("fetching %d papers from arXiv (category=%s)", max_results, category)
    papers = search(category=category, max_results=max_results)
    log.info("got %d entries", len(papers))

    embedder = get_embedder()
    os_client = get_client()
    index = os_client.index_name

    with session_scope() as session:
        already = _existing_ids(session, [p.arxiv_id for p in papers])
        for paper in papers:
            if paper.arxiv_id in already:
                log.info("skip %s (already ingested)", paper.arxiv_id)
                continue
            try:
                log.info("downloading %s — %s", paper.arxiv_id, paper.title[:80])
                pdf_bytes = fetch_pdf(paper.pdf_url)
                body = extract_text(pdf_bytes)
                full = f"{paper.title}\n\n{paper.abstract}\n\n{body}".strip()
                chunks = chunk_text(full)
                if not chunks:
                    log.warning("no chunks for %s, abstract-only", paper.arxiv_id)
                    chunks = [f"{paper.title}\n\n{paper.abstract}"]
                row = _persist_paper(session, paper, chunks)
                _index_chunks(os_client.client, index, row, chunks, embedder)
                log.info("ingested %s (%d chunks)", paper.arxiv_id, len(chunks))
            except Exception as exc:  # pragma: no cover
                log.exception("failed %s: %s", paper.arxiv_id, exc)

    os_client.client.indices.refresh(index=index)
    log.info("done at %s", datetime.utcnow().isoformat())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="cs.AI")
    parser.add_argument("--max", dest="max_results", type=int, default=30)
    args = parser.parse_args()
    run(args.category, args.max_results)


if __name__ == "__main__":
    main()
