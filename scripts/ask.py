import sys
from pathlib import Path
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from qdrant_client import QdrantClient

from knowledge_assistant.config import settings
from knowledge_assistant.embeddings.encoder import EmbeddingEncoder
from knowledge_assistant.generation.generator import AnswerGenerator
from knowledge_assistant.generation.llm_client import OllamaLLMClient
from knowledge_assistant.reranking.cross_encoder_reranker import CrossEncoderReranker
from knowledge_assistant.retrieval.hybrid_retriever import HybridRetriever


def main() -> None:
    question = "How do multiple except clauses work in Python?"

    client = QdrantClient(url=settings.qdrant_url)
    encoder = None
    retriever = None

    try:
        start = perf_counter()

        encoder = EmbeddingEncoder(
            model_name=settings.embedding_model,
            expected_dimension=settings.embedding_dimension,
        )

        retriever = HybridRetriever(
            encoder=encoder,
            client=client,
            collection_name=settings.qdrant_collection,
            top_k=5,
            candidate_k=20,
            rrf_k0=60,
        )

        candidates = retriever.retrieve_candidates(question)
        print(f"Hybrid candidates: {len(candidates)}")

        if candidates:
            reranker = CrossEncoderReranker()
            selected_chunks = reranker.rerank(
                query=question,
                candidates=candidates,
                top_k=5,
            )
        else:
            selected_chunks = []

        print("\nReranked chunks:")
        for rank, chunk in enumerate(selected_chunks, start=1):
            print(
                f"Rank: {rank} | "
                f"Score: {chunk.score:.4f} | "
                f"Title: {chunk.title} | "
                f"URL: {chunk.source_url}"
            )

        llm = OllamaLLMClient(
            model_name="qwen2.5:3b",
            timeout_seconds=90.0,
        )
        generator = AnswerGenerator(llm)

        result = generator.generate(question, selected_chunks)

        print("\nQuestion:", question)
        print("\nAnswer:\n", result.answer)
        print("\nAbstained:", result.abstained)
        print("\nAbstention reason:", result.abstention_reason)
        if result.abstained and selected_chunks:
            print("\nRetrieved evidence excerpts:")
            for index, chunk in enumerate(selected_chunks, start=1):
                excerpt = " ".join(chunk.text.split())
                if len(excerpt) > 400:
                    excerpt = f"{excerpt[:397]}..."
                print(f"\n[S{index}] {chunk.title} ({chunk.source_url})")
                print(excerpt)

        print("\nCitations:")

        for url in result.citations:
            print(f"- {url}")

        if result.invalid_citations:
            print("\nInvalid citation labels:", result.invalid_citations)

        print(f"\nTotal elapsed: {perf_counter() - start:.2f}s")

    finally:
        if retriever is not None:
            retriever.close()
        else:
            client.close()


if __name__ == "__main__":
    main()
