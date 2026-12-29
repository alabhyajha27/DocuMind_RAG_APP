import pytest

from app.exceptions import InvalidFileError, UnreadablePDFError
from app.ingestion.pdf_loader import extract_pages, validate_upload
from tests.conftest import make_pdf


def test_extracts_pages_and_keeps_empty_ones():
    pages = extract_pages(make_pdf("first page", "", "third page"))
    assert [(p.number, p.text) for p in pages] == [(1, "first page"), (2, ""), (3, "third page")]


def test_image_only_or_blank_pdf_is_reported_as_scanned():
    with pytest.raises(UnreadablePDFError, match="scanned"):
        extract_pages(make_pdf("", ""))


def test_corrupted_pdf():
    with pytest.raises(UnreadablePDFError):
        extract_pages(b"%PDF-1.7 garbage")


@pytest.mark.parametrize("name,data", [("a.txt", b"%PDF-"), ("a.pdf", b""), ("a.pdf", b"hello")])
def test_validation(name, data):
    with pytest.raises(InvalidFileError):
        validate_upload(name, data)
