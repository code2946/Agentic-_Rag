from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from agentic_rag.search.hybrid import hybrid_search

router = APIRouter(prefix="/search", tags=["search"])


class SearchRequest(BaseModel):
    q: str = Field(..., min_length=1)
    k: int = Field(default=8, ge=1, le=50)


@router.post("")
def search(req: SearchRequest) -> dict:
    results = hybrid_search(req.q, k=req.k)
    return {
        "query": req.q,
        "results": [
            {
                "arxiv_id": r.arxiv_id,
                "title": r.title,
                "chunk_index": r.chunk_index,
                "content": r.content,
                "score": r.score,
                "sources": r.sources,
            }
            for r in results
        ],
    }
