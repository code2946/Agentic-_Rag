"""Create the OpenSearch index if missing. Idempotent."""

from __future__ import annotations

from agentic_rag.search.index_schema import build_mapping
from agentic_rag.search.opensearch_client import get_client


def ensure_index() -> None:
    os_client = get_client()
    name = os_client.index_name
    if not os_client.client.indices.exists(index=name):
        os_client.client.indices.create(index=name, body=build_mapping())
        print(f"[bootstrap] created index '{name}'")
    else:
        print(f"[bootstrap] index '{name}' already exists")


if __name__ == "__main__":
    ensure_index()
