"""Test the LangGraph flow with all external calls stubbed."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from agentic_rag.search.hybrid import RetrievedChunk


def _fake_doc(arxiv_id: str = "2401.00001") -> RetrievedChunk:
    return RetrievedChunk(
        arxiv_id=arxiv_id,
        title="A Test Paper",
        content="This paper proves that 2 + 2 = 4 using formal methods.",
        chunk_index=0,
        score=1.0,
        sources=["bm25", "vector"],
    )


def _stub_llm_responses(*messages):
    """Return a fake LLM whose .invoke yields each message in order."""
    llm = MagicMock()
    msgs = list(messages)

    def _invoke(_prompt):
        m = MagicMock()
        m.content = msgs.pop(0) if msgs else ""
        return m

    llm.invoke.side_effect = _invoke
    return llm


def test_research_question_happy_path():
    from agentic_rag.agent import graph as graph_mod

    llm = _stub_llm_responses(
        '{"is_research": true, "reason": "asks about RLHF"}',
        '{"sufficient": true, "reason": "passages discuss RLHF"}',
        "RLHF is reinforcement learning from human feedback [2401.00001].",
    )

    with patch("agentic_rag.agent.nodes.get_llm", return_value=llm), patch(
        "agentic_rag.agent.nodes.hybrid_search", return_value=[_fake_doc()]
    ):
        graph_mod.get_graph.cache_clear()
        result = graph_mod.answer("What is RLHF?")

    assert "RLHF" in result["answer"]
    assert result["refused"] is False
    assert len(result["citations"]) == 1
    assert result["citations"][0]["arxiv_id"] == "2401.00001"


def test_out_of_scope_is_refused():
    from agentic_rag.agent import graph as graph_mod

    llm = _stub_llm_responses(
        '{"is_research": false, "reason": "weather question"}',
    )

    with patch("agentic_rag.agent.nodes.get_llm", return_value=llm), patch(
        "agentic_rag.agent.nodes.hybrid_search", return_value=[]
    ) as retrieval:
        graph_mod.get_graph.cache_clear()
        result = graph_mod.answer("What's the weather in Mumbai?")

    assert result["refused"] is True
    assert result["citations"] == []
    retrieval.assert_not_called()


def test_rewrite_loop_caps_at_max():
    from agentic_rag.agent import graph as graph_mod
    from agentic_rag.agent.nodes import MAX_REWRITES

    # analyze -> ok, then grade returns insufficient twice, rewrite twice, then generate.
    llm = _stub_llm_responses(
        '{"is_research": true}',
        '{"sufficient": false}',
        "rewritten one",
        '{"sufficient": false}',
        "rewritten two",
        '{"sufficient": false}',
        "final answer",
    )

    with patch("agentic_rag.agent.nodes.get_llm", return_value=llm), patch(
        "agentic_rag.agent.nodes.hybrid_search", return_value=[_fake_doc()]
    ):
        graph_mod.get_graph.cache_clear()
        result = graph_mod.answer("Tell me about X")

    assert result["rewrites"] == MAX_REWRITES
    assert result["answer"] == "final answer"
