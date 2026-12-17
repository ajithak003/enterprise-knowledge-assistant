
from types import SimpleNamespace

import pytest

from knowledge_assistant.retrieval.retriever import SemanticRetriever


class FakeEncoder:
    def __init__(self):
        self.queries = []

    def embed_query(self, query):
        self.queries.append(query)
        return [1.0] * 384


class FakeQdrant:
    def __init__(self):
        self.calls = []

    def query_points(self, **kwargs):
        self.calls.append(kwargs)

        point = SimpleNamespace(
            id="chunk-1",
            score=0.91,
            payload={
                "chunk_id": "chunk-1",
                "text": "Python exceptions are handled with try and except.",
                "title": "Errors and Exceptions",
                "source_url": "https://docs.python.org/3/tutorial/errors.html",
                "document_id": "document-1",
                "chunk_index": 0,
            },
        )

        return SimpleNamespace(points=[point])


def test_retrieve_returns_chunk_and_metadata():
    encoder = FakeEncoder()
    client = FakeQdrant()

    retriever = SemanticRetriever(
        encoder=encoder,
        qdrant_client=client,
        collection_name="test_collection",
        top_k=3,
    )

    results = retriever.retrieve("How do I handle Python errors?")

    assert len(results) == 1
    assert results[0].title == "Errors and Exceptions"
    assert results[0].score == pytest.approx(0.91)
    assert results[0].source_url.startswith("https://docs.python.org/")
    assert encoder.queries == ["How do I handle Python errors?"]
    assert client.calls[0]["limit"] == 3
    assert client.calls[0]["with_payload"] is True
    assert client.calls[0]["with_vectors"] is False


def test_retrieve_rejects_empty_query():
    retriever = SemanticRetriever(
        encoder=FakeEncoder(),
        qdrant_client=FakeQdrant(),
    )

    with pytest.raises(ValueError, match="must not be empty"):
        retriever.retrieve("   ")


def test_retrieve_rejects_wrong_embedding_dimension():
    class WrongDimensionEncoder:
        def embed_query(self, query):
            return [0.1, 0.2, 0.3]

    retriever = SemanticRetriever(
        encoder=WrongDimensionEncoder(),
        qdrant_client=FakeQdrant(),
    )

    with pytest.raises(ValueError, match="dimension mismatch"):
        retriever.retrieve("Python errors")
