"""LangGraph nodes for the agentic RAG flow."""

from __future__ import annotations

import json
import logging
import re
from typing import TypedDict

from agentic_rag.agent import prompts
from agentic_rag.agent.llm import get_llm
from agentic_rag.search.hybrid import RetrievedChunk, hybrid_search

log = logging.getLogger("agent")

MAX_REWRITES = 2


class AgentState(TypedDict, total=False):
    question: str
    original_question: str
    is_research: bool
    docs: list[RetrievedChunk]
    sufficient: bool
    rewrites: int
    answer: str
    citations: list[dict]
    refused: bool


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def analyze(state: AgentState) -> AgentState:
    q = state["question"]
    llm = get_llm(temperature=0.0)
    raw = llm.invoke(prompts.ANALYZE_PROMPT.format(question=q)).content
    parsed = _extract_json(str(raw))
    is_research = bool(parsed.get("is_research", True))
    log.info("analyze: is_research=%s", is_research)
    return {"is_research": is_research, "original_question": q, "rewrites": 0}


def retrieve(state: AgentState) -> AgentState:
    docs = hybrid_search(state["question"], k=8)
    log.info("retrieve: got %d docs", len(docs))
    return {"docs": docs}


def grade(state: AgentState) -> AgentState:
    docs = state.get("docs") or []
    if not docs:
        return {"sufficient": False}
    passages = "\n\n".join(f"[{d.arxiv_id}] {d.content[:600]}" for d in docs[:5])
    llm = get_llm(temperature=0.0)
    raw = llm.invoke(
        prompts.GRADE_PROMPT.format(question=state["question"], passages=passages)
    ).content
    parsed = _extract_json(str(raw))
    sufficient = bool(parsed.get("sufficient", True))
    log.info("grade: sufficient=%s", sufficient)
    return {"sufficient": sufficient}


def rewrite(state: AgentState) -> AgentState:
    llm = get_llm(temperature=0.3)
    new_q = llm.invoke(
        prompts.REWRITE_PROMPT.format(question=state["question"])
    ).content
    new_q = str(new_q).strip().strip('"')
    rewrites = state.get("rewrites", 0) + 1
    log.info("rewrite #%d: %s", rewrites, new_q)
    return {"question": new_q, "rewrites": rewrites}


def generate(state: AgentState) -> AgentState:
    docs = state.get("docs") or []
    passages = "\n\n".join(f"[{d.arxiv_id}] {d.content[:700]}" for d in docs[:6])
    llm = get_llm(temperature=0.2)
    answer = llm.invoke(
        prompts.GENERATE_PROMPT.format(
            question=state.get("original_question", state["question"]),
            passages=passages,
        )
    ).content
    citations = [
        {
            "arxiv_id": d.arxiv_id,
            "title": d.title,
            "chunk_index": d.chunk_index,
            "excerpt": d.content[:240],
            "score": d.score,
            "sources": d.sources,
        }
        for d in docs[:6]
    ]
    return {"answer": str(answer), "citations": citations}


def refuse(state: AgentState) -> AgentState:
    return {"answer": prompts.REFUSE_MESSAGE, "citations": [], "refused": True}
