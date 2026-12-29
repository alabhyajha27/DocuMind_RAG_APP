"""FAISS inner-product index over normalised vectors (equals cosine similarity)."""

import json
import os
from pathlib import Path

import faiss
import numpy as np

from app.embeddings.embedding_model import normalize


class FaissStore:
    """Exact FAISS search with a position -> chunk id mapping."""

    def __init__(self, dimension: int):
        self.dimension = dimension
        self.clear()

    def clear(self) -> None:
        self.ids: list[str] = []
        self.index = faiss.IndexFlatIP(self.dimension)

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        if vectors.shape != (len(ids), self.dimension):
            raise ValueError("ids and vectors do not match the store dimension")
        if ids:
            self.index.add(normalize(vectors))
            self.ids.extend(ids)

    def delete(self, ids: set[str]) -> None:
        """Remove ids by rebuilding the index from the surviving vectors."""
        keep = [i for i, chunk_id in enumerate(self.ids) if chunk_id not in ids]
        kept_ids = [self.ids[i] for i in keep]
        vectors = (
            self.index.reconstruct_n(0, self.index.ntotal)[keep]
            if keep
            else np.empty((0, self.dimension), dtype=np.float32)
        )
        self.clear()
        self.add(kept_ids, vectors)

    def search(self, query: np.ndarray, top_k: int, threshold: float = -1.0) -> list[tuple[str, float]]:
        if not self.ids or top_k <= 0:
            return []
        scores, positions = self.index.search(
            normalize(query.reshape(1, -1)), min(top_k + 20, len(self.ids))  # extra for ties
        )
        hits = sorted(
            ((float(s), int(p)) for s, p in zip(scores[0], positions[0]) if p >= 0),
            key=lambda hit: (-round(hit[0], 5), hit[1]),
        )[:top_k]
        return [(self.ids[p], s) for s, p in hits if s >= threshold]

    def save(self, directory: Path) -> None:
        """Write index and mapping, each replaced atomically."""
        directory.mkdir(parents=True, exist_ok=True)
        index_tmp, ids_tmp = directory / "faiss.index.tmp", directory / "faiss_ids.json.tmp"
        # Serialise through Python so non-ASCII Windows paths work.
        index_tmp.write_bytes(faiss.serialize_index(self.index).tobytes())
        ids_tmp.write_text(json.dumps(self.ids), encoding="utf-8")
        os.replace(index_tmp, directory / "faiss.index")
        os.replace(ids_tmp, directory / "faiss_ids.json")

    def load(self, directory: Path) -> bool:
        """Load a saved index. Returns False if missing or unusable."""
        try:
            raw = np.frombuffer((directory / "faiss.index").read_bytes(), dtype=np.uint8)
            index = faiss.deserialize_index(raw.copy())
            ids = json.loads((directory / "faiss_ids.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, RuntimeError):
            return False
        if index.d != self.dimension or index.ntotal != len(ids):
            return False
        self.index, self.ids = index, ids
        return True
