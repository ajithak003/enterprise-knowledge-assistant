from knowledge_assistant.reranking.cross_encoder_reranker import (
    CrossEncoderReranker,
)
from knowledge_assistant.retrieval.retriever import RetrievedChunk


class FakeCrossEncoder:
    def __init__(self, model_name):
        self.model_name = model_name

    def predict(self, pairs, batch_size, show_progress_bar):
        # Deliberately score the second candidate highest.
        return [0.2, 0.9, 0.5]


def make_chunk(chunk_id: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        title="Python documentation",
        source_url="https://docs.python.org/3/tutorial/",
        score=0.01,
        document_id="document-1",
        chunk_index=0,
    )


def test_reranker_orders_chunks_by_cross_encoder_score(monkeypatch):
    monkeypatch.setattr(
        "knowledge_assistant.reranking.cross_encoder_reranker.CrossEncoder",
        FakeCrossEncoder,
    )

    reranker = CrossEncoderReranker()
    candidates = [
        make_chunk("a", "First chunk"),
        make_chunk("b", "Second chunk"),
        make_chunk("c", "Third chunk"),
    ]

    results = reranker.rerank("Python question", candidates, top_k=2)

    assert [chunk.chunk_id for chunk in results] == ["b", "c"]
    assert [chunk.score for chunk in results] == [0.9, 0.5]
    assert results[0].source_url == candidates[1].source_url


def test_reranker_returns_empty_for_no_candidates(monkeypatch):
    monkeypatch.setattr(
        "knowledge_assistant.reranking.cross_encoder_reranker.CrossEncoder",
        FakeCrossEncoder,
    )

    reranker = CrossEncoderReranker()

    assert reranker.rerank("Python question", [], top_k=5) == []
