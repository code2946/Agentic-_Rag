"""sentence-transformers wrapper. Singleton to keep the model in memory."""

from __future__ import annotations

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from agentic_rag.config import get_settings


class Embedder:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]

    def encode_one(self, text: str) -> list[float]:
        return self.encode([text])[0]


@lru_cache
def get_embedder() -> Embedder:
    return Embedder(get_settings().embed_model)
