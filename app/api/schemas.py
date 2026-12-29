"""Pydantic request and response models."""

from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from app.config import Backend
from app.models import SearchResult


class DocumentOut(BaseModel):
    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    size_bytes: int
    created_at: str
    empty_pages: list[int]


class UploadError(BaseModel):
    filename: str
    status_code: int
    detail: str


class UploadResponse(BaseModel):
    documents: list[DocumentOut]
    errors: list[UploadError]


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: UUID
    top_k: int | None = Field(None, ge=1, le=20)
    similarity_threshold: float | None = Field(None, ge=-1, le=1)
    backend: Backend | None = None

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class SourceOut(BaseModel):
    label: str
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    score: float
    text: str
    cited: bool = False

    @classmethod
    def from_result(cls, number: int, result: SearchResult, cited: bool = False) -> "SourceOut":
        c = result.chunk
        return cls(
            label=f"S{number}", chunk_id=c.chunk_id, document_id=c.document_id,
            filename=c.filename, page_number=c.page_number, score=round(result.score, 4),
            text=c.text, cited=cited,
        )


class ChatResponse(BaseModel):
    answer: str
    answered: bool
    search_query: str
    sources: list[SourceOut]


class HealthResponse(BaseModel):
    status: str
    documents: int
    chunks: int
    backend: str
    llm_configured: bool
    top_k: int
    similarity_threshold: float
