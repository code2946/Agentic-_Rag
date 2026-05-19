from __future__ import annotations

from fastapi import APIRouter, Response
from pydantic import BaseModel, Field

from agentic_rag.agent.graph import answer as agent_answer
from agentic_rag.cache.redis_cache import get_cache

router = APIRouter(prefix="/ask", tags=["ask"])


class AskRequest(BaseModel):
    q: str = Field(..., min_length=1)


@router.post("")
def ask(req: AskRequest, response: Response) -> dict:
    cache = get_cache()
    key = cache.key("ask", req.q)
    cached = cache.get(key)
    if cached:
        response.headers["X-Cache"] = "HIT"
        return cached
    result = agent_answer(req.q)
    cache.set(key, result)
    response.headers["X-Cache"] = "MISS"
    return result
