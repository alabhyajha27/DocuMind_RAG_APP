from app.container import build_container
from app.evaluation import metrics
from app.evaluation.dataset import DATASET, write_corpus
from app.evaluation.evaluate import run_experiments
from app.generation.prompt_builder import NOT_FOUND, process_citations
from tests.conftest import make_pdf

SOLAR = make_pdf("solar panels generate electricity", "batteries store energy")
CORAL = make_pdf("coral reef restoration nursery")


def ids(results):
    return [r.chunk.chunk_id for r in results]


def test_multi_document_retrieval_and_deletion(container):
    solar = container.documents.ingest("solar.pdf", SOLAR)
    container.documents.ingest("coral.pdf", CORAL)
    top = container.retriever.retrieve("coral reef", top_k=1)
    assert top[0].chunk.filename == "coral.pdf" and top[0].chunk.page_number == 1
    container.documents.delete(solar.document_id)
    for backend in ("numpy", "faiss"):
        results = container.retriever.retrieve("solar batteries coral", 10, -1, backend)
        assert {r.chunk.filename for r in results} == {"coral.pdf"}


def test_restart_reloads_without_re_embedding(container, settings, embedder, llm):
    container.documents.ingest("solar.pdf", SOLAR)
    (settings.vector_dir / "faiss_ids.json").write_text("[]")  # simulate inconsistency
    calls = []
    original = embedder.embed
    embedder.embed = lambda texts: calls.append(texts) or original(texts)
    restarted = build_container(settings, embedder, llm)
    assert calls == []
    assert restarted.retriever.store.faiss.ids == restarted.retriever.store.numpy.ids
    assert len(restarted.retriever.retrieve("solar", backend="faiss")) >= 1


def test_history_is_session_scoped(container, llm):
    container.documents.ingest("solar.pdf", SOLAR)
    container.chat.ask("solar panels", "one")
    container.chat.ask("batteries", "two")
    assert len(llm.calls) == 2  # no history for session two, so no query rewrite
    assert "solar panels" not in str(llm.calls[1][1:-1])


def test_no_context_skips_llm(container, llm):
    result = container.chat.ask("anything", "s")
    assert result.answer == NOT_FOUND and not result.answered and llm.calls == []


def test_citations_are_validated():
    text, cited = process_citations("A [S1, S9]. B 【S2】 ![x](http://evil)", 2)
    assert cited == [1, 2] and "S9" not in text and "evil" not in text


def test_metrics():
    retrieved, relevant = [("a", 2), ("a", 1)], {("a", 1), ("b", 1)}
    assert metrics.recall_at_k(retrieved, relevant, 2) == 0.5
    assert metrics.precision_at_k(retrieved, relevant, 2) == 0.5
    assert metrics.reciprocal_rank(retrieved, relevant) == 0.5


def test_experiment_runner(settings, embedder, tmp_path):
    assert len(DATASET) >= 30
    rows = run_experiments(settings, embedder, write_corpus(tmp_path / "c"), DATASET)
    assert {r["experiment"] for r in rows} >= {"chunk_size", "chunk_overlap", "top_k", "backend"}
    assert rows[-1]["ranking_agreement"] >= 0.9
