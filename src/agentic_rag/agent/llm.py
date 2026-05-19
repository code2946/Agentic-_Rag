"""Groq LLM wrapper via langchain-groq."""

from __future__ import annotations

from functools import lru_cache

from langchain_groq import ChatGroq

from agentic_rag.config import get_settings


@lru_cache
def get_llm(temperature: float = 0.2):
    s = get_settings()
    if not s.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to .env.")
    return ChatGroq(model=s.groq_model, temperature=temperature, api_key=s.groq_api_key)
