"""Word-window chunking that never crosses a page boundary."""

from app.models import Chunk, Page


def split_words(text: str, size: int, overlap: int) -> list[str]:
    """Split text into windows of `size` words sharing `overlap` words."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Require size > 0 and 0 <= overlap < size")
    words = text.split()
    chunks: list[str] = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def chunk_pages(
    pages: list[Page], document_id: str, filename: str, size: int = 180, overlap: int = 40
) -> list[Chunk]:
    """Create chunks that keep their document and page provenance."""
    return [
        Chunk(f"{document_id}:p{page.number}:c{i}", document_id, filename, page.number, text)
        for page in pages
        for i, text in enumerate(split_words(page.text, size, overlap))
    ]
