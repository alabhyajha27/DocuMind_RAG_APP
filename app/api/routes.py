"""HTTP routes. Business logic lives in the services."""

import secrets
from dataclasses import asdict
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, UploadFile

from app.api import schemas
from app.config import Backend
from app.container import Container
from app.exceptions import DocuMindError


def get_container(request: Request) -> Container:
    return request.app.state.container


def require_api_key(
    x_api_key: str | None = Header(None), c: Container = Depends(get_container)
) -> None:
    """Optional shared-secret check, enabled by setting APP_API_KEY."""
    expected = c.settings.app_api_key
    if expected and expected.get_secret_value():
        if not secrets.compare_digest(
            (x_api_key or "").encode(), expected.get_secret_value().encode()
        ):
            raise HTTPException(401, "Invalid or missing X-API-Key header.")


public = APIRouter()
router = APIRouter(dependencies=[Depends(require_api_key)])


@public.get("/health", response_model=schemas.HealthResponse)
def health(c: Container = Depends(get_container)):
    key = c.settings.groq_api_key
    return schemas.HealthResponse(
        status="ok",
        documents=len(c.documents.list()),
        chunks=len(c.retriever.store.chunks),
        backend=c.settings.retrieval_backend,
        top_k=c.settings.top_k,
        similarity_threshold=c.settings.similarity_threshold,
        llm_configured=bool(key and key.get_secret_value().strip()),
    )


@router.post("/documents/upload", response_model=schemas.UploadResponse, status_code=201)
def upload(files: list[UploadFile], response: Response, c: Container = Depends(get_container)):
    """201 if at least one file was indexed; otherwise the first failure's status."""
    if len(files) > 10:
        raise HTTPException(400, "Upload at most 10 files at a time.")
    limit = c.settings.max_upload_mb * 1024 * 1024
    documents, errors = [], []
    for file in files:
        name = file.filename or "document.pdf"
        try:
            documents.append(asdict(c.documents.ingest(name, file.file.read(limit + 1))))
        except DocuMindError as exc:
            errors.append({"filename": name, "status_code": exc.status_code, "detail": str(exc)})
    if not documents and errors:
        response.status_code = errors[0]["status_code"]
    return {"documents": documents, "errors": errors}


@router.get("/documents", response_model=list[schemas.DocumentOut])
def list_documents(c: Container = Depends(get_container)):
    return [asdict(d) for d in c.documents.list()]


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: str, c: Container = Depends(get_container)):
    c.documents.delete(document_id)


@router.post("/chat", response_model=schemas.ChatResponse)
def chat(body: schemas.ChatRequest, c: Container = Depends(get_container)):
    result = c.chat.ask(
        body.question, str(body.session_id), body.top_k, body.similarity_threshold, body.backend
    )
    return schemas.ChatResponse(
        answer=result.answer,
        answered=result.answered,
        search_query=result.search_query,
        sources=[
            schemas.SourceOut.from_result(n, r, n in result.cited)
            for n, r in enumerate(result.sources, 1)
        ],
    )


@router.delete("/chat/{session_id}", status_code=204)
def clear_chat(session_id: UUID, c: Container = Depends(get_container)):
    c.history.clear(str(session_id))


@router.get("/retrieval/debug", response_model=list[schemas.SourceOut])
def retrieval_debug(
    query: str = Query(min_length=1, max_length=2000),
    top_k: int | None = Query(None, ge=1, le=20),
    similarity_threshold: float | None = Query(None, ge=-1, le=1),
    backend: Backend | None = None,
    c: Container = Depends(get_container),
):
    results = c.retriever.retrieve(query, top_k, similarity_threshold, backend)
    return [schemas.SourceOut.from_result(n, r) for n, r in enumerate(results, 1)]
