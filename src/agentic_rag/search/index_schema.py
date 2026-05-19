"""OpenSearch index mapping with both BM25 fields and a knn_vector."""

from __future__ import annotations

from agentic_rag.config import get_settings


def build_mapping() -> dict:
    dim = get_settings().embed_dim
    return {
        "settings": {
            "index": {
                "knn": True,
                "knn.algo_param.ef_search": 100,
                "number_of_shards": 1,
                "number_of_replicas": 0,
            },
            "analysis": {
                "analyzer": {
                    "default": {
                        "type": "standard",
                    }
                }
            },
        },
        "mappings": {
            "properties": {
                "arxiv_id": {"type": "keyword"},
                "title": {"type": "text", "analyzer": "english"},
                "authors": {"type": "text"},
                "categories": {"type": "keyword"},
                "chunk_index": {"type": "integer"},
                "content": {"type": "text", "analyzer": "english"},
                "embedding": {
                    "type": "knn_vector",
                    "dimension": dim,
                    "method": {
                        "name": "hnsw",
                        "space_type": "cosinesimil",
                        "engine": "lucene",
                        "parameters": {"ef_construction": 128, "m": 16},
                    },
                },
                "published_at": {"type": "date"},
            }
        },
    }
