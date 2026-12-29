"""Retrieval metrics over (filename, page) labels, and deterministic answer checks."""

Source = tuple[str, int]


def recall_at_k(retrieved: list[Source], relevant: set[Source], k: int) -> float:
    """Fraction of relevant pages that appear in the top k chunks."""
    return len(set(retrieved[:k]) & relevant) / len(relevant) if relevant else 0.0


def precision_at_k(retrieved: list[Source], relevant: set[Source], k: int) -> float:
    """Fraction of the k slots filled by chunks from relevant pages."""
    return sum(s in relevant for s in retrieved[:k]) / k if k > 0 else 0.0


def reciprocal_rank(retrieved: list[Source], relevant: set[Source]) -> float:
    return next((1 / rank for rank, s in enumerate(retrieved, 1) if s in relevant), 0.0)


def keyword_coverage(answer: str, keywords: tuple[str, ...]) -> float:
    """Crude correctness proxy: share of expected terms present in the answer."""
    if not keywords:
        return 0.0
    return sum(k.lower() in answer.lower() for k in keywords) / len(keywords)


def citation_precision(cited: list[Source], relevant: set[Source]) -> float:
    """Share of cited pages that are labelled relevant; no citation scores 0."""
    return sum(c in relevant for c in cited) / len(cited) if cited else 0.0
