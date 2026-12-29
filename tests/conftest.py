"""Offline fixtures: a deterministic embedder and a fake LLM."""

import hashlib
import re

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.container import build_container
from app.embeddings.embedding_model import EmbeddingModel
from app.main import create_app


class HashingModel:
    """Bag-of-words hashing stand-in for SentenceTransformer (lexical, not semantic)."""

    def encode(self, texts, **_):
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % 384] += 1
        return out


class FakeLLM:
    def __init__(self):
        self.reply = "Solar panels make power [S1]."
        self.calls: list[list[dict[str, str]]] = []
        self.error: Exception | None = None

    def complete(self, messages):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return self.reply


def make_pdf(*pages: str) -> bytes:
    with pymupdf.open() as pdf:
        for text in pages:
            page = pdf.new_page()
            if text:
                page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text)
        return pdf.tobytes()


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, data_dir=tmp_path, similarity_threshold=0.05,
                    groq_api_key=None, app_api_key=None, retrieval_backend="numpy",
                    chunk_size=180, chunk_overlap=40, top_k=5)


@pytest.fixture
def embedder():
    return EmbeddingModel("fake", model=HashingModel())


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def container(settings, embedder, llm):
    return build_container(settings, embedder, llm)


@pytest.fixture
def client(container):
    with TestClient(create_app(container)) as test_client:
        yield test_client
