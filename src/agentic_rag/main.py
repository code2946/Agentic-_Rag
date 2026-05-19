"""FastAPI app factory."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agentic_rag import __version__
from agentic_rag.api import routes_ask, routes_health, routes_papers, routes_search


def create_app() -> FastAPI:
    app = FastAPI(
        title="Agentic RAG over arXiv",
        version=__version__,
        description="Hybrid (BM25 + vector) retrieval and LangGraph agentic answers over arXiv papers.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    prefix = "/api/v1"
    app.include_router(routes_health.router, prefix=prefix)
    app.include_router(routes_papers.router, prefix=prefix)
    app.include_router(routes_search.router, prefix=prefix)
    app.include_router(routes_ask.router, prefix=prefix)
    return app


app = create_app()
