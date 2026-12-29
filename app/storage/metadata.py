"""SQLite persistence: the single source of truth for documents, chunks and vectors."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np

from app.models import Chunk, Document

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY, filename TEXT, page_count INTEGER, chunk_count INTEGER,
    size_bytes INTEGER, created_at TEXT, empty_pages TEXT);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT REFERENCES documents(document_id) ON DELETE CASCADE,
    filename TEXT, page_number INTEGER, text TEXT, embedding BLOB);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


class MetadataStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:  # one transaction
                yield db
        finally:
            db.close()

    def add_document(self, doc: Document, chunks: list[Chunk], vectors: np.ndarray) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO documents VALUES (?,?,?,?,?,?,?)",
                (doc.document_id, doc.filename, doc.page_count, doc.chunk_count,
                 doc.size_bytes, doc.created_at, json.dumps(doc.empty_pages)),
            )
            db.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?)",
                [
                    (c.chunk_id, c.document_id, c.filename, c.page_number, c.text,
                     v.astype(np.float32).tobytes())
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )

    def delete_document(self, document_id: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))

    def list_documents(self) -> list[Document]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM documents ORDER BY created_at, filename").fetchall()
        return [Document(*r[:6], empty_pages=tuple(json.loads(r[6]))) for r in rows]

    def load_chunks(self) -> list[tuple[Chunk, bytes]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT chunk_id, document_id, filename, page_number, text, embedding "
                "FROM chunks ORDER BY rowid"
            ).fetchall()
        return [(Chunk(*r[:5]), r[5]) for r in rows]

    def update_embeddings(self, ids: list[str], vectors: np.ndarray) -> None:
        with self._connect() as db:
            db.executemany(
                "UPDATE chunks SET embedding = ? WHERE chunk_id = ?",
                [(v.astype(np.float32).tobytes(), i) for i, v in zip(ids, vectors)],
            )

    def get_meta(self, key: str) -> str | None:
        with self._connect() as db:
            row = db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._connect() as db:
            db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))
