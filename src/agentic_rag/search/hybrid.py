"""Hybrid retrieval: BM25 + dense kNN, fused with Reciprocal Rank Fusion."""

from __future__ import annotations

from dataclasses import dataclass

from agentic_rag.search.embedder import get_embedder
from agentic_rag.search.opensearch_client import get_client

RRF_K = 60


@dataclass(slots=True)
class RetrievedChunk:
    arxiv_id: str
    title: str
    content: str
    chunk_index: int
    score: float
    sources: list[str]


def _bm25_query(q: str, size: int) -> dict:
    return {
        "size": size,
        "query": {
            "multi_match": {
                "query": q,
                "fields": ["title^2", "content"],
                "type": "best_fields",
            }
        },
        "_source": ["arxiv_id", "title", "content", "chunk_index"],
    }


def _knn_query(vector: list[float], size: int) -> dict:
    return {
        "size": size,
        "query": {"knn": {"embedding": {"vector": vector, "k": size}}},
        "_source": ["arxiv_id", "title", "content", "chunk_index"],
    }


def _rrf(rank_lists: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranks in rank_lists:
        for rank, doc_id in enumerate(ranks):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


def hybrid_search(query: str, k: int = 8, per_branch: int = 20) -> list[RetrievedChunk]:
    """Run BM25 and kNN in OpenSearch and fuse results via RRF."""
    os_client = get_client()
    embedder = get_embedder()
    index = os_client.index_name

    vec = embedder.encode_one(query)
    bm25_res = os_client.client.search(index=index, body=_bm25_query(query, per_branch))
    knn_res = os_client.client.search(index=index, body=_knn_query(vec, per_branch))

    bm25_hits = bm25_res["hits"]["hits"]
    knn_hits = knn_res["hits"]["hits"]
    bm25_ids = [h["_id"] for h in bm25_hits]
    knn_ids = [h["_id"] for h in knn_hits]

    fused = _rrf([bm25_ids, knn_ids])
    bm25_set, knn_set = set(bm25_ids), set(knn_ids)

    by_id: dict[str, dict] = {}
    for h in bm25_hits + knn_hits:
        by_id.setdefault(h["_id"], h["_source"])

    ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
    out: list[RetrievedChunk] = []
    for doc_id, score in ranked:
        src = by_id.get(doc_id, {})
        sources = []
        if doc_id in bm25_set:
            sources.append("bm25")
        if doc_id in knn_set:
            sources.append("vector")
        out.append(
            RetrievedChunk(
                arxiv_id=src.get("arxiv_id", ""),
                title=src.get("title", ""),
                content=src.get("content", ""),
                chunk_index=int(src.get("chunk_index", 0)),
                score=float(score),
                sources=sources,
            )
        )
    return out
