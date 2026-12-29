"""In-memory, per-session conversation history (separate from document storage)."""

import threading
from collections import OrderedDict, deque


class HistoryStore:
    def __init__(self, limit: int = 5, max_sessions: int = 500):
        self.limit, self.max_sessions = limit, max_sessions
        self._sessions: OrderedDict[str, deque[tuple[str, str]]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: str) -> list[tuple[str, str]]:
        with self._lock:
            return list(self._sessions.get(session_id, ()))

    def add(self, session_id: str, question: str, answer: str) -> None:
        with self._lock:
            turns = self._sessions.setdefault(session_id, deque(maxlen=self.limit))
            turns.append((question, answer))
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
