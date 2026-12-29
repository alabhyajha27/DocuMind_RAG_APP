"""Transparent exact-search baseline."""

import numpy as np

from app.embeddings.embedding_model import normalize


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between one query vector and each row of `matrix`."""
    return normalize(matrix) @ normalize(query.reshape(1, -1))[0]


class NumpyStore:
    """Vectors in a NumPy array, ids in a parallel list."""

    def __init__(self, dimension: int):
        self.dimension = dimension
        self.clear()

    def clear(self) -> None:
        self.ids: list[str] = []
        self.vectors = np.empty((0, self.dimension), dtype=np.float32)

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        if vectors.shape != (len(ids), self.dimension):
            raise ValueError("ids and vectors do not match the store dimension")
        self.ids.extend(ids)
        self.vectors = np.vstack([self.vectors, normalize(vectors)])

    def delete(self, ids: set[str]) -> None:
        keep = [i for i, chunk_id in enumerate(self.ids) if chunk_id not in ids]
        self.ids = [self.ids[i] for i in keep]
        self.vectors = self.vectors[keep]

    def search(self, query: np.ndarray, top_k: int, threshold: float = -1.0) -> list[tuple[str, float]]:
        if not self.ids or top_k <= 0:
            return []
        scores = cosine_similarity(query, self.vectors)
        # Rounded scores + stable sort: ties resolve by insertion order, as in FaissStore.
        order = np.argsort(-np.round(scores, 5), kind="stable")[:top_k]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] >= threshold]
