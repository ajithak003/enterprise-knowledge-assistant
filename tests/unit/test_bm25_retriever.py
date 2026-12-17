
import pytest

from knowledge_assistant.retrieval.bm25_retriever import (
    BM25Document,
    BM25Retriever,
    tokenize,
)


@pytest.fixture
def documents():
    return [
        BM25Document(
            chunk_id="c1",
            text="Python exceptions are handled using try and except blocks.",
            title="Exception handling",
            source_url="https://example.com/exceptions",
            document_id="doc1",
            chunk_index=0,
        ),
        BM25Document(
            chunk_id="c2",
            text="Python lists support append, extend, insert, and pop methods.",
            title="List methods",
            source_url="https://example.com/lists",
            document_id="doc2",
            chunk_index=0,
        ),
        BM25Document(
            chunk_id="c3",
            text="A function is defined using the def keyword in Python.",
            title="Function definitions",
            source_url="https://example.com/functions",
            document_id="doc3",
            chunk_index=0,
        ),
    ]


def test_tokenize_lowercases_and_splits_words():
    assert tokenize("Try/Except Python 3") == ["tri", "except", "python", "3"]


def test_bm25_ranks_matching_exception_document_first(documents):
    retriever = BM25Retriever(documents)

    results = retriever.retrieve("Python exceptions try except", top_k=3)

    assert results[0].chunk_id == "c1"


def test_bm25_respects_top_k(documents):
    retriever = BM25Retriever(documents)

    results = retriever.retrieve("Python", top_k=2)

    assert len(results) == 2


def test_bm25_rejects_empty_query(documents):
    retriever = BM25Retriever(documents)

    with pytest.raises(ValueError):
        retriever.retrieve("   ")


def test_bm25_rejects_invalid_top_k(documents):
    retriever = BM25Retriever(documents)

    with pytest.raises(ValueError):
        retriever.retrieve("Python", top_k=0)


def test_bm25_rejects_empty_corpus():
    with pytest.raises(ValueError):
        BM25Retriever([])
