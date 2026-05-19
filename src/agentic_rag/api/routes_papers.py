from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentic_rag.db.models import Paper
from agentic_rag.db.session import get_db

router = APIRouter(prefix="/papers", tags=["papers"])


def _to_dict(p: Paper) -> dict:
    return {
        "arxiv_id": p.arxiv_id,
        "title": p.title,
        "authors": p.authors,
        "abstract": p.abstract,
        "categories": p.categories,
        "pdf_url": p.pdf_url,
        "published_at": p.published_at.isoformat() if p.published_at else None,
    }


@router.get("")
def list_papers(limit: int = 50, db: Session = Depends(get_db)) -> list[dict]:
    rows = db.execute(select(Paper).order_by(Paper.ingested_at.desc()).limit(limit)).scalars().all()
    return [_to_dict(p) for p in rows]


@router.get("/{arxiv_id}")
def get_paper(arxiv_id: str, db: Session = Depends(get_db)) -> dict:
    paper = db.execute(select(Paper).where(Paper.arxiv_id == arxiv_id)).scalar_one_or_none()
    if not paper:
        raise HTTPException(status_code=404, detail="paper not found")
    return _to_dict(paper)
