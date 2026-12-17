from knowledge_assistant.retrieval.bm25_retriever import BM25Document
from knowledge_assistant.retrieval.hybrid_retriever import HybridRetriever
from knowledge_assistant.retrieval.retriever import RetrievedChunk


class FakeSemanticRetriever:
    def __init__(self, related_id: str, supporting_id: str):
        self.related_id = related_id
        self.supporting_id = supporting_id

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        chunk_id = self.supporting_id if "literal" in query or "at most" in query else self.related_id
        return [
            RetrievedChunk(
                chunk_id=chunk_id,
                text="supporting evidence",
                title="Python docs",
                source_url="https://docs.python.org/3/",
                score=1.0,
                document_id="doc",
                chunk_index=0,
            )
        ]


class FakeBM25Retriever:
    def __init__(self, related_id: str, supporting_id: str):
        self.related_id = related_id
        self.supporting_id = supporting_id

    def retrieve(self, query: str, top_k: int) -> list[BM25Document]:
        chunk_id = self.supporting_id if "literal" in query or "at most" in query else self.related_id
        return [
            BM25Document(
                chunk_id=chunk_id,
                text="supporting evidence",
                title="Python docs",
                source_url="https://docs.python.org/3/",
                document_id="doc",
                chunk_index=0,
            )
        ]


def make_hybrid(related_id: str, supporting_id: str) -> HybridRetriever:
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.candidate_k = 20
    retriever.rrf_k0 = 60
    retriever.semantic = FakeSemanticRetriever(related_id, supporting_id)
    retriever.bm25 = FakeBM25Retriever(related_id, supporting_id)
    retriever.documents_by_id = {
        chunk_id: BM25Document(
            chunk_id=chunk_id,
            text="supporting evidence",
            title="Python docs",
            source_url="https://docs.python.org/3/",
            document_id="doc",
            chunk_index=0,
        )
        for chunk_id in (related_id, supporting_id)
    }
    return retriever


def test_list_definition_recovery_includes_supporting_chunk():
    retriever = make_hybrid("related-list", "list-definition")

    candidates = retriever.retrieve_candidates("How do I define a list in Python?")

    assert "list-definition" in [chunk.chunk_id for chunk in candidates]


def test_multiple_except_recovery_includes_supporting_chunk():
    retriever = make_hybrid("related-except", "multiple-except")

    candidates = retriever.retrieve_candidates(
        "How do multiple except clauses work in Python?"
    )

    assert "multiple-except" in [chunk.chunk_id for chunk in candidates]
