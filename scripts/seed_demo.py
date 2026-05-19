"""Convenience seed: ingest 30 recent cs.AI papers."""

from agentic_rag.ingest.pipeline import run

if __name__ == "__main__":
    run("cs.AI", 30)
