"""Query embedding plus similarity search."""

from app.config import Backend, Settings
from app.embeddings.embedding_model import EmbeddingModel
from app.models import SearchResult
from app.vectorstore.manager import VectorStoreManager


class Retriever:
    def __init__(self, settings: Settings, embedder: EmbeddingModel, store: VectorStoreManager):
        self.settings, self.embedder, self.store = settings, embedder, store

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        threshold: float | None = None,
        backend: Backend | None = None,
    ) -> list[SearchResult]:
        """Return the best chunks, using configured defaults for omitted options."""
        if not self.store.chunks:
            return []
        return self.store.search(
            self.embedder.embed_query(query),
            backend or self.settings.retrieval_backend,
            self.settings.top_k if top_k is None else top_k,
            self.settings.similarity_threshold if threshold is None else threshold,
        )
