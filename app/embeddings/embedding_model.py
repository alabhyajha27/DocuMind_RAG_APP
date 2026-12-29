"""Lazy, reusable wrapper around a Sentence Transformers model."""

import logging
import threading
from typing import Any

import numpy as np

from app.exceptions import EmbeddingError

logger = logging.getLogger(__name__)


def normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalise rows; zero vectors stay zero."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class EmbeddingModel:
    """Loads the model once and returns validated, unit-length vectors."""

    def __init__(self, name: str, dimension: int = 384, batch_size: int = 32, model: Any = None):
        self.name = name
        self.dimension = dimension
        self.batch_size = batch_size
        self._model = model
        self._lock = threading.Lock()

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer

                    logger.info("Loading embedding model %s", self.name)
                    self._model = SentenceTransformer(self.name)
                except Exception as exc:
                    raise EmbeddingError(f"Could not load embedding model: {exc}") from exc
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed a batch into an (n, dimension) float32 matrix."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        model = self._load()
        try:
            raw = model.encode(
                texts, batch_size=self.batch_size, convert_to_numpy=True, show_progress_bar=False
            )
        except Exception as exc:
            raise EmbeddingError(f"Embedding failed: {exc}") from exc
        vectors = np.asarray(raw, dtype=np.float32)
        if vectors.shape != (len(texts), self.dimension):
            raise EmbeddingError(
                f"Expected shape {(len(texts), self.dimension)}, got {vectors.shape}"
            )
        if not np.isfinite(vectors).all():
            raise EmbeddingError("Model returned non-finite values")
        return normalize(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        """Embed one query into a 1-D unit vector."""
        return self.embed([text])[0]
