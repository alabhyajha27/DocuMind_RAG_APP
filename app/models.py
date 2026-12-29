"""Domain objects shared across the pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Page:
    number: int  # 1-based
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    text: str


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Document:
    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    size_bytes: int
    created_at: str
    empty_pages: tuple[int, ...] = ()
