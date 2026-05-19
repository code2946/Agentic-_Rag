"""LangGraph StateGraph wiring."""

from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from agentic_rag.agent.nodes import (
    MAX_REWRITES,
    AgentState,
    analyze,
    generate,
    grade,
    refuse,
    retrieve,
    rewrite,
)


def _route_after_analyze(state: AgentState) -> str:
    return "retrieve" if state.get("is_research", True) else "refuse"


def _route_after_grade(state: AgentState) -> str:
    if state.get("sufficient"):
        return "generate"
    if state.get("rewrites", 0) >= MAX_REWRITES:
        return "generate"
    return "rewrite"


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("analyze", analyze)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("rewrite", rewrite)
    g.add_node("generate", generate)
    g.add_node("refuse", refuse)

    g.add_edge(START, "analyze")
    g.add_conditional_edges(
        "analyze", _route_after_analyze, {"retrieve": "retrieve", "refuse": "refuse"}
    )
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges(
        "grade", _route_after_grade, {"generate": "generate", "rewrite": "rewrite"}
    )
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", END)
    g.add_edge("refuse", END)
    return g.compile()


@lru_cache
def get_graph():
    return build_graph()


def answer(question: str) -> dict:
    graph = get_graph()
    final = graph.invoke({"question": question})
    return {
        "question": question,
        "answer": final.get("answer", ""),
        "citations": final.get("citations", []),
        "refused": bool(final.get("refused", False)),
        "rewrites": final.get("rewrites", 0),
    }
