import numpy as np
import pytest

from app.embeddings.embedding_model import EmbeddingModel
from app.exceptions import EmbeddingError


def test_shape_and_normalisation(embedder):
    vectors = embedder.embed(["solar power", "coral reef"])
    assert vectors.shape == (2, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    assert embedder.embed([]).shape == (0, 384)


def test_dimension_mismatch_is_rejected(embedder):
    wrong = EmbeddingModel("fake", dimension=10, model=embedder._model)
    with pytest.raises(EmbeddingError):
        wrong.embed(["text"])


def test_model_is_reused(embedder):
    model = embedder._load()
    embedder.embed_query("again")
    assert embedder._load() is model
