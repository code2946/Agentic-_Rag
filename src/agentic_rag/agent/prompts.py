"""Prompt templates for the agentic RAG flow."""

ANALYZE_PROMPT = """You are a router that classifies user questions for a research paper assistant.

Decide if the question is a legitimate question about scientific or technical research
that could plausibly be answered from arXiv papers (machine learning, AI, computer science,
mathematics, physics, statistics, etc.).

Return strictly one JSON object: {{"is_research": true | false, "reason": "..."}}.

Question: {question}
"""

GRADE_PROMPT = """You are a strict relevance grader.

Given a question and a set of retrieved passages, decide whether the passages collectively
contain enough relevant information to answer the question.

Return strictly one JSON object: {{"sufficient": true | false, "reason": "..."}}.

Question: {question}

Passages:
{passages}
"""

REWRITE_PROMPT = """The original question failed to retrieve sufficient context.
Rewrite it to be more specific, expand key acronyms, and add likely synonyms used in
academic writing. Return only the rewritten question — no preamble.

Original: {question}
"""

GENERATE_PROMPT = """You are a research assistant. Answer the question using ONLY the
provided passages. If the passages do not contain the answer, say so honestly.

Cite sources inline as [arxiv_id]. Be concise (3–6 sentences).

Question: {question}

Passages:
{passages}
"""

REFUSE_MESSAGE = (
    "I'm a research-paper assistant for arXiv content (CS, ML, math, physics, etc.). "
    "Your question doesn't appear to be about that domain, so I can't answer it here."
)
