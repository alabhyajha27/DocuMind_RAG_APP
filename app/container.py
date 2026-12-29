"""Wires the application's services together (dependency injection root)."""

from dataclasses import dataclass

from app.config import Settings
from app.conversation.history import HistoryStore
from app.embeddings.embedding_model import EmbeddingModel
from app.generation.llm_client import LLM, GroqClient
from app.retrieval.retriever import Retriever
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.storage.metadata import MetadataStore
from app.vectorstore.manager import VectorStoreManager


@dataclass
class Container:
    settings: Settings
    documents: DocumentService
    retriever: Retriever
    chat: ChatService
    history: HistoryStore


def build_container(
    settings: Settings, embedder: EmbeddingModel | None = None, llm: LLM | None = None
) -> Container:
    embedder = embedder or EmbeddingModel(
        settings.embedding_model, settings.embedding_dimension, settings.embedding_batch_size
    )
    store = VectorStoreManager(
        MetadataStore(settings.database_path), embedder, settings.vector_dir
    )
    retriever = Retriever(settings, embedder, store)
    history = HistoryStore(settings.history_limit, settings.max_sessions)
    chat = ChatService(settings, retriever, llm or GroqClient(settings), history)
    return Container(settings, DocumentService(settings, store), retriever, chat, history)
