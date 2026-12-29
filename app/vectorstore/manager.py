"""Keeps both search backends consistent with the metadata database."""

import logging
import threading

import numpy as np

from app.config import Backend
from app.embeddings.embedding_model import EmbeddingModel
from app.models import Chunk, Document, SearchResult
from app.storage.metadata import MetadataStore
from app.vectorstore.faiss_store import FaissStore
from app.vectorstore.numpy_store import NumpyStore

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Thread-safe facade over SQLite, NumPy and FAISS (single process only)."""

    def __init__(self, metadata: MetadataStore, embedder: EmbeddingModel, vector_dir):
        self.metadata = metadata
        self.embedder = embedder
        self.vector_dir = vector_dir
        self.lock = threading.RLock()
        self.numpy = NumpyStore(embedder.dimension)
        self.faiss = FaissStore(embedder.dimension)
        self.chunks: dict[str, Chunk] = {}
        self.load()

    def load(self) -> None:
        """Restore state at startup, re-embedding only if stored vectors are unusable."""
        with self.lock:
            rows = self.metadata.load_chunks()
            ids = [c.chunk_id for c, _ in rows]
            self.chunks = {c.chunk_id: c for c, _ in rows}
            expected = self.embedder.dimension * 4  # float32 bytes
            stale = self.metadata.get_meta("embedding_model") != self.embedder.name or any(
                len(blob) != expected for _, blob in rows
            )
            if rows and stale:
                logger.warning("Stored embeddings are stale; re-embedding %d chunks", len(rows))
                vectors = self.embedder.embed([c.text for c, _ in rows])
                self.metadata.update_embeddings(ids, vectors)
            elif rows:
                vectors = np.vstack([np.frombuffer(b, dtype=np.float32) for _, b in rows])
            else:
                vectors = np.empty((0, self.embedder.dimension), dtype=np.float32)
            self.metadata.set_meta("embedding_model", self.embedder.name)

            self.numpy.clear()
            self.numpy.add(ids, vectors)
            consistent = (
                not stale and self.faiss.load(self.vector_dir) and self.faiss.ids == ids
            )
            if not consistent:
                logger.info("Building FAISS index from stored vectors")
                self.faiss.clear()
                self.faiss.add(ids, vectors)
                self.faiss.save(self.vector_dir)

    def add(self, document: Document, chunks: list[Chunk], vectors: np.ndarray) -> None:
        with self.lock:
            self.metadata.add_document(document, chunks, vectors)
            ids = [c.chunk_id for c in chunks]
            self.chunks.update(zip(ids, chunks))
            self.numpy.add(ids, vectors)
            self.faiss.add(ids, vectors)
            self.faiss.save(self.vector_dir)

    def delete(self, document_id: str) -> None:
        with self.lock:
            self.metadata.delete_document(document_id)
            ids = {i for i, c in self.chunks.items() if c.document_id == document_id}
            for chunk_id in ids:
                del self.chunks[chunk_id]
            self.numpy.delete(ids)
            self.faiss.delete(ids)
            self.faiss.save(self.vector_dir)

    def search(
        self, query: np.ndarray, backend: Backend, top_k: int, threshold: float
    ) -> list[SearchResult]:
        with self.lock:
            store = self.faiss if backend == "faiss" else self.numpy
            return [
                SearchResult(self.chunks[i], score)
                for i, score in store.search(query, top_k, threshold)
            ]
