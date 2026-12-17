from knowledge_assistant.generation.evaluator import AnswerQualityEvaluation
from knowledge_assistant.generation.generator import AnswerGenerator
from knowledge_assistant.generation.llm_response import LLMAnswerDraft
from knowledge_assistant.retrieval.bm25_retriever import BM25Document
from knowledge_assistant.retrieval.hybrid_retriever import HybridRetriever
from knowledge_assistant.retrieval.retriever import RetrievedChunk


class FakeSemanticRetriever:
    def retrieve(self, query: str) -> list[RetrievedChunk]:
        chunk_id = "list-definition" if "literal" in query else "related"
        return [
            RetrievedChunk(
                chunk_id=chunk_id,
                text=(
                    "A list comprehension consists of brackets containing an "
                    "expression followed by a for clause. "
                    "squares = [x ** 2 for x in range(10)]."
                ),
                title="Data Structures",
                source_url="https://docs.python.org/3/tutorial/datastructures.html",
                score=1.0,
                document_id="doc",
                chunk_index=0,
            )
        ]


class FakeBM25Retriever:
    def retrieve(self, query: str, top_k: int) -> list[BM25Document]:
        chunk_id = "list-definition" if "literal" in query else "related"
        return [
            BM25Document(
                chunk_id=chunk_id,
                text="list evidence",
                title="Data Structures",
                source_url="https://docs.python.org/3/tutorial/datastructures.html",
                document_id="doc",
                chunk_index=0,
            )
        ]


class FakeLLM:
    def generate_structured(self, *, prompt, system, response_model):
        if response_model is AnswerQualityEvaluation:
            return AnswerQualityEvaluation(
                evidence_sufficient=False,
                citations_supported=True,
                code_examples_valid=True,
                reason="The evidence does not directly explain list definition.",
            )
        return LLMAnswerDraft(
            answer="The evidence only discusses list comprehensions.",
            citation_ids=["S1"],
            abstained=False,
        )


def test_recovery_and_generation_answer_supported_list_example():
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.candidate_k = 20
    retriever.rrf_k0 = 60
    retriever.semantic = FakeSemanticRetriever()
    retriever.bm25 = FakeBM25Retriever()
    retriever.documents_by_id = {
        chunk_id: BM25Document(
            chunk_id=chunk_id,
            text=(
                "A list comprehension consists of brackets containing an "
                "expression followed by a for clause. "
                "squares = [x ** 2 for x in range(10)]."
                if chunk_id == "list-definition"
                else "related list evidence"
            ),
            title="Data Structures",
            source_url="https://docs.python.org/3/tutorial/datastructures.html",
            document_id="doc",
            chunk_index=0,
        )
        for chunk_id in ("related", "list-definition")
    }

    candidates = retriever.retrieve_candidates(
        "How do I define a list in Python?"
    )
    supporting = next(
        chunk for chunk in candidates if chunk.chunk_id == "list-definition"
    )
    result = AnswerGenerator(FakeLLM()).generate(
        "How do I define a list in Python?",
        [supporting],
    )

    assert result.abstained is False
    assert "squares = [x ** 2 for x in range(10)]" in result.answer
    assert "do not establish every alternative" in result.answer
