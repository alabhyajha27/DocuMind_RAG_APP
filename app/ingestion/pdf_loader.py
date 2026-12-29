"""PDF validation and page-by-page text extraction."""

import logging

import pymupdf

from app.exceptions import InvalidFileError, UnreadablePDFError
from app.ingestion.text_cleaner import clean_text
from app.models import Page

logger = logging.getLogger(__name__)


def validate_upload(filename: str, data: bytes) -> None:
    """Reject files that are not plausibly PDFs."""
    if not filename.lower().endswith(".pdf"):
        raise InvalidFileError("Only .pdf files are accepted.")
    if not data:
        raise InvalidFileError("The file is empty.")
    if b"%PDF-" not in data[:1024]:
        raise InvalidFileError("The file content is not a PDF.")


def extract_pages(data: bytes, max_pages: int = 500) -> list[Page]:
    """Extract cleaned text for every page, including empty ones.

    Raises:
        UnreadablePDFError: corrupted, encrypted, oversized or image-only PDFs.
    """
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise UnreadablePDFError("Password-protected PDFs are not supported.")
            if pdf.page_count == 0:
                raise UnreadablePDFError("The PDF has no pages.")
            if pdf.page_count > max_pages:
                raise UnreadablePDFError(f"The PDF exceeds the {max_pages}-page limit.")
            pages = [
                Page(i + 1, clean_text(page.get_text("text", sort=True)))
                for i, page in enumerate(pdf)
            ]
    except UnreadablePDFError:
        raise
    except Exception as exc:  # MuPDF raises several unrelated exception types
        logger.warning("PDF parsing failed: %s", exc)
        raise UnreadablePDFError("The PDF is corrupted or could not be read.") from exc

    if not any(p.text for p in pages):
        raise UnreadablePDFError(
            "No extractable text found. This looks like a scanned PDF; run OCR on it first."
        )
    return pages
