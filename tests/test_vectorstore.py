import numpy as np
import pytest

from app.vectorstore.faiss_store import FaissStore
from app.vectorstore.numpy_store import NumpyStore, cosine_similarity

VECTORS = np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]], dtype=np.float32)


def test_cosine_similarity():
    scores = cosine_similarity(np.array([2, 0, 0]), VECTORS)
    assert np.allclose(scores, [1, 2**-0.5, 0])


@pytest.mark.parametrize("cls", [NumpyStore, FaissStore])
def test_top_k_threshold_and_delete(cls):
    store = cls(3)
    store.add(["a", "b", "c"], VECTORS)
    query = np.array([1, 0, 0], dtype=np.float32)
    assert [i for i, _ in store.search(query, 2)] == ["a", "b"]
    assert [i for i, _ in store.search(query, 3, 0.9)] == ["a"]
    store.delete({"a"})
    assert [i for i, _ in store.search(query, 3)] == ["b", "c"]


def test_backends_agree():
    rng = np.random.default_rng(7)
    vectors = rng.normal(size=(50, 8)).astype(np.float32)
    ids = [str(i) for i in range(50)]
    a, b = NumpyStore(8), FaissStore(8)
    a.add(ids, vectors)
    b.add(ids, vectors)
    left, right = a.search(vectors[3], 5), b.search(vectors[3], 5)
    assert [i for i, _ in left] == [i for i, _ in right]
    assert np.allclose([s for _, s in left], [s for _, s in right], atol=1e-5)


def test_faiss_save_and_load(tmp_path):
    store = FaissStore(3)
    store.add(["a", "b", "c"], VECTORS)
    store.save(tmp_path)
    loaded = FaissStore(3)
    assert loaded.load(tmp_path) and loaded.ids == ["a", "b", "c"]
    (tmp_path / "faiss.index").write_bytes(b"broken")
    assert not FaissStore(3).load(tmp_path)
