import pytest

from app.models import Page
from app.processing.chunker import chunk_pages, split_words


def test_overlap_and_full_coverage():
    words = " ".join(map(str, range(10)))
    assert split_words(words, 4, 2) == ["0 1 2 3", "2 3 4 5", "4 5 6 7", "6 7 8 9"]
    assert split_words("  ", 4, 2) == []


def test_invalid_overlap():
    with pytest.raises(ValueError):
        split_words("a b", 3, 3)


def test_metadata_preserved_and_ids_unique():
    chunks = chunk_pages([Page(1, "a b c"), Page(2, ""), Page(3, "d e f")], "doc", "f.pdf", 2, 1)
    assert {c.page_number for c in chunks} == {1, 3}
    assert all(c.text and c.document_id == "doc" and c.filename == "f.pdf" for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
