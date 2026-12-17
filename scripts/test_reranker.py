import sys
from pathlib import Path
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from qdrant_client import QdrantClient

from knowledge_assistant.config import settings
from knowledge_assistant.embeddings.encoder import EmbeddingEncoder
from knowledge_assistant.retrieval.hybrid_retriever import HybridRetriever
from knowledge_assistant.reranking.cross_encoder_reranker import (
    CrossEncoderReranker,
)


def main():
    query = "How do I define and call a function in Python?"

    client = QdrantClient(url=settings.qdrant_url)
    encoder = EmbeddingEncoder(
        model_name=settings.embedding_model,
        expected_dimension=settings.embedding_dimension,
    )

    hybrid = HybridRetriever(
        encoder=encoder,
        client=client,
        top_k=5,
        candidate_k=20,
    )

    reranker = CrossEncoderReranker()

    try:
        start = perf_counter()
        candidates = hybrid.retrieve_candidates(query)
        retrieval_ms = (perf_counter() - start) * 1000

        print(f"Candidates retrieved: {len(candidates)}")
        for i, chunk in enumerate(candidates, start=1):
            print(f"{i}. {chunk.chunk_id} | RRF={chunk.score:.6f}")

        start = perf_counter()
        results = reranker.rerank(query, candidates, top_k=5)
        rerank_ms = (perf_counter() - start) * 1000

        print("\nRERANKED TOP 5")
        for i, chunk in enumerate(results, start=1):
            print(f"{i}. {chunk.chunk_id} | score={chunk.score:.6f}")

        print(f"\nRetrieval latency: {retrieval_ms:.2f} ms")
        print(f"Reranking latency: {rerank_ms:.2f} ms")
    finally:
        hybrid.close()
        client.close()


if __name__ == "__main__":
    main()
