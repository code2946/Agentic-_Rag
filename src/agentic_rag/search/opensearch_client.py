"""OpenSearch client wrapper."""

from __future__ import annotations

from functools import lru_cache

from opensearchpy import OpenSearch

from agentic_rag.config import get_settings


class OpenSearchClient:
    def __init__(self) -> None:
        s = get_settings()
        self.index_name = s.opensearch_index
        self.client = OpenSearch(
            hosts=[{"host": s.opensearch_host, "port": s.opensearch_port}],
            http_compress=True,
            use_ssl=False,
            verify_certs=False,
            ssl_show_warn=False,
        )


@lru_cache
def get_client() -> OpenSearchClient:
    return OpenSearchClient()
