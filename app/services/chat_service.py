"""Retrieval-augmented question answering."""

import logging
from dataclasses import dataclass

from app.config import Backend, Settings
from app.conversation.history import HistoryStore
from app.exceptions import LLMError
from app.generation.llm_client import LLM
from app.generation.prompt_builder import (
    CONDENSE_PROMPT,
    NOT_FOUND,
    build_messages,
    process_citations,
    select_context,
)
from app.models import SearchResult
from app.retrieval.retriever import Retriever

logger = logging.getLogger(__name__)


@dataclass
class ChatResult:
    answer: str
    sources: list[SearchResult]
    cited: list[int]
    search_query: str
    answered: bool


class ChatService:
    def __init__(self, settings: Settings, retriever: Retriever, llm: LLM, history: HistoryStore):
        self.settings, self.retriever = settings, retriever
        self.llm, self.history = llm, history

    def _search_query(self, question: str, history: list[tuple[str, str]]) -> str:
        """Make follow-ups self-contained before retrieval."""
        if not history:
            return question
        transcript = "\n".join(f"Q: {q}\nA: {a[:400]}" for q, a in history)
        try:
            return self.llm.complete(
                [
                    {"role": "system", "content": CONDENSE_PROMPT},
                    {"role": "user", "content": f"{transcript}\nLast question: {question}"},
                ]
            )[:500]
        except LLMError as exc:
            logger.warning("Query rewrite failed: %s", exc)
            return f"{history[-1][0]} {question}"

    def ask(
        self,
        question: str,
        session_id: str,
        top_k: int | None = None,
        threshold: float | None = None,
        backend: Backend | None = None,
    ) -> ChatResult:
        history = self.history.get(session_id)
        query = self._search_query(question, history) if self.retriever.store.chunks else question
        results = self.retriever.retrieve(query, top_k, threshold, backend)
        context = select_context(results, self.settings.max_context_words)

        if not context:
            answer, cited = NOT_FOUND, []
        else:
            messages = build_messages(question, context, history, self.settings.max_context_words)
            answer, cited = process_citations(self.llm.complete(messages), len(context))
        answered = NOT_FOUND.rstrip(".").lower() not in answer.lower()
        if not answered:
            cited = []
        elif not cited:
            answer += "\n\n*The model did not cite a source. Verify this against the passages.*"
        self.history.add(session_id, question, answer)
        return ChatResult(answer, context, cited, query, answered)
