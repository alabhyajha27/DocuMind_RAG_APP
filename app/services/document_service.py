"""Document ingestion and deletion."""

import hashlib
import logging
import re
from datetime import datetime, timezone

from app.config import Settings
from app.exceptions import (
    DocumentNotFoundError,
    DuplicateDocumentError,
    FileTooLargeError,
)
from app.ingestion.pdf_loader import extract_pages, validate_upload
from app.models import Document
from app.processing.chunker import chunk_pages
from app.vectorstore.manager import VectorStoreManager

logger = logging.getLogger(__name__)


def safe_filename(name: str) -> str:
    """Display name only; files on disk are named by content hash."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    return re.sub(r"[^\w .()\-]", "_", base).strip()[-150:] or "document.pdf"


class DocumentService:
    def __init__(self, settings: Settings, store: VectorStoreManager):
        self.settings, self.store = settings, store
        settings.upload_dir.mkdir(parents=True, exist_ok=True)

    def ingest(self, filename: str, data: bytes) -> Document:
        """Validate, extract, chunk, embed and persist one PDF."""
        if len(data) > self.settings.max_upload_mb * 1024 * 1024:
            raise FileTooLargeError(f"File exceeds the {self.settings.max_upload_mb} MB limit.")
        filename = safe_filename(filename)
        validate_upload(filename, data)
        document_id = hashlib.sha256(data).hexdigest()[:20]
        self._check_duplicate(document_id)

        pages = extract_pages(data, self.settings.max_pdf_pages)
        chunks = chunk_pages(
            pages, document_id, filename, self.settings.chunk_size, self.settings.chunk_overlap
        )
        vectors = self.store.embedder.embed([c.text for c in chunks])
        document = Document(
            document_id, filename, len(pages), len(chunks), len(data),
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            tuple(p.number for p in pages if not p.text),
        )
        with self.store.lock:
            self._check_duplicate(document_id)  # another request may have won the race
            path = self.settings.upload_dir / f"{document_id}.pdf"
            path.write_bytes(data)
            try:
                self.store.add(document, chunks, vectors)
            except Exception:
                path.unlink(missing_ok=True)
                self.store.metadata.delete_document(document_id)
                self.store.load()
                raise
        logger.info("Indexed %s (%d pages, %d chunks)", document_id, len(pages), len(chunks))
        return document

    def _check_duplicate(self, document_id: str) -> None:
        if any(d.document_id == document_id for d in self.list()):
            raise DuplicateDocumentError("This document has already been uploaded.")

    def list(self) -> list[Document]:
        return self.store.metadata.list_documents()

    def delete(self, document_id: str) -> None:
        with self.store.lock:
            # Only ids found in the database are ever used to build a path.
            if not any(d.document_id == document_id for d in self.list()):
                raise DocumentNotFoundError("Document not found.")
            self.store.delete(document_id)
            (self.settings.upload_dir / f"{document_id}.pdf").unlink(missing_ok=True)
        logger.info("Deleted %s", document_id)
