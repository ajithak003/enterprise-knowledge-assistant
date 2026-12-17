"""Compare hybrid retrieval with and without cross-encoder reranking."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from qdrant_client import QdrantClient

from knowledge_assistant.config import settings
from knowledge_assistant.embeddings.encoder import EmbeddingEncoder
from knowledge_assistant.evaluation.metrics import (
    mean_reciprocal_rank,
    precision_at_k,
    reciprocal_rank,
)
from knowledge_assistant.reranking.cross_encoder_reranker import CrossEncoderReranker
from knowledge_assistant.retrieval.hybrid_retriever import HybridRetriever
from knowledge_assistant.retrieval.retriever import RetrievedChunk
from knowledge_assistant.retrieval.rrf import weighted_reciprocal_rank_fusion

GOLDEN_PATH = PROJECT_ROOT / "evals" / "golden" / "retrieval_v1.json"
REPORT_DIR = PROJECT_ROOT / "evals" / "reports"

K = 5
CANDIDATE_K = 20
WEIGHTS = (2.0, 1.0)
RRF_K0 = 60


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of known relevant chunk IDs found in the first k results."""
    if not relevant_ids:
        return 0.0
    return len(set(retrieved_ids[:k]) & relevant_ids) / len(relevant_ids)


def evaluate_ranked_list(
    retrieved: list[RetrievedChunk],
    relevant_ids: set[str],
) -> dict:
    retrieved_ids = [chunk.chunk_id for chunk in retrieved]
    return {
        "retrieved_count": len(retrieved_ids),
        "relevant_retrieved_at_5": len(set(retrieved_ids[:K]) & relevant_ids),
        "precision_at_5": precision_at_k(retrieved_ids, relevant_ids, K),
        "recall_at_5": recall_at_k(retrieved_ids, relevant_ids, K),
        "reciprocal_rank": reciprocal_rank(retrieved_ids, relevant_ids),
        "retrieved_chunk_ids": retrieved_ids,
        "retrieved_chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "title": chunk.title,
                "source_url": chunk.source_url,
                "chunk_index": chunk.chunk_index,
                "score": chunk.score,
            }
            for chunk in retrieved
        ],
    }


def main() -> None:
    with GOLDEN_PATH.open(encoding="utf-8") as file:
        golden = json.load(file)

    encoder = EmbeddingEncoder(
        model_name=settings.embedding_model,
        expected_dimension=settings.embedding_dimension,
    )
    client = QdrantClient(url=settings.qdrant_url)

    retriever = HybridRetriever(
        encoder=encoder,
        client=client,
        collection_name=settings.qdrant_collection,
        top_k=K,
        candidate_k=CANDIDATE_K,
        rrf_k0=RRF_K0,
    )
    # Load the pretrained cross-encoder once, not once per query.
    reranker = CrossEncoderReranker()

    per_query_results = []
    baseline_rankings = []
    reranked_rankings = []
    relevant_sets = []

    try:
        for item in golden["queries"]:
            query = item["query"]
            relevant_ids = set(item["relevant_chunk_ids"])

            dense_results = retriever.semantic.retrieve(query)
            bm25_results = retriever.bm25.retrieve(query, top_k=CANDIDATE_K)

            print(f"\n--- {item['query_id']}: {query} ---")
            print("\nRELEVANT CHUNK DIAGNOSTICS")

            dense_ranks = {
                chunk.chunk_id: rank
                for rank, chunk in enumerate(dense_results, start=1)
            }
            bm25_ranks = {
                doc.chunk_id: rank
                for rank, doc in enumerate(bm25_results, start=1)
            }

            for chunk_id in item["relevant_chunk_ids"]:
                dense_rank = dense_ranks.get(chunk_id)
                bm25_rank = bm25_ranks.get(chunk_id)
                dense_score = (
                    WEIGHTS[0] / (RRF_K0 + dense_rank)
                    if dense_rank is not None
                    else 0.0
                )
                bm25_score = (
                    WEIGHTS[1] / (RRF_K0 + bm25_rank)
                    if bm25_rank is not None
                    else 0.0
                )
                print(
                    f"ID={chunk_id} | dense_rank={dense_rank} | "
                    f"bm25_rank={bm25_rank} | "
                    f"combined_rrf_contribution={dense_score + bm25_score:.6f}"
                )

            fused = weighted_reciprocal_rank_fusion(
                [
                    [chunk.chunk_id for chunk in dense_results],
                    [doc.chunk_id for doc in bm25_results],
                ],
                weights=WEIGHTS,
                k0=RRF_K0,
                top_k=CANDIDATE_K,
            )

            candidates = []
            for result in fused:
                document = retriever.documents_by_id.get(result.chunk_id)
                if document is None:
                    continue
                candidates.append(
                    RetrievedChunk(
                        chunk_id=document.chunk_id,
                        text=document.text,
                        title=document.title,
                        source_url=document.source_url,
                        score=result.score,
                        document_id=document.document_id,
                        chunk_index=document.chunk_index,
                    )
                )

            # Baseline: top K from the fused list, before reranking.
            baseline = candidates[:K]

            # Reranker scores all candidates and returns its final top K.
            reranked = reranker.rerank(query, candidates, top_k=K)

            print(f"\nFUSED CANDIDATES: {len(candidates)}")
            for rank, chunk in enumerate(candidates, start=1):
                print(
                    f"{rank}. ID={chunk.chunk_id} index={chunk.chunk_index} "
                    f"RRF={chunk.score:.6f}"
                )

            print("\nBASELINE HYBRID TOP 5")
            for rank, chunk in enumerate(baseline, start=1):
                print(
                    f"{rank}. ID={chunk.chunk_id} index={chunk.chunk_index} "
                    f"RRF={chunk.score:.6f}"
                )

            print("\nRERANKED TOP 5")
            for rank, chunk in enumerate(reranked, start=1):
                print(
                    f"{rank}. ID={chunk.chunk_id} index={chunk.chunk_index} "
                    f"cross_encoder_score={chunk.score:.6f}"
                )

            baseline_metrics = evaluate_ranked_list(baseline, relevant_ids)
            reranked_metrics = evaluate_ranked_list(reranked, relevant_ids)

            baseline_rankings.append(baseline_metrics["retrieved_chunk_ids"])
            reranked_rankings.append(reranked_metrics["retrieved_chunk_ids"])
            relevant_sets.append(relevant_ids)

            per_query_results.append(
                {
                    "query_id": item["query_id"],
                    "query": query,
                    "relevant_chunk_ids": sorted(relevant_ids),
                    "candidate_count": len(candidates),
                    "baseline_hybrid": baseline_metrics,
                    "hybrid_reranked": reranked_metrics,
                }
            )

            print("\nMETRIC COMPARISON")
            print(
                f"Precision@5: baseline={baseline_metrics['precision_at_5']:.3f}, "
                f"reranked={reranked_metrics['precision_at_5']:.3f}"
            )
            print(
                f"Recall@5:    baseline={baseline_metrics['recall_at_5']:.3f}, "
                f"reranked={reranked_metrics['recall_at_5']:.3f}"
            )
            print(
                f"RR:          baseline={baseline_metrics['reciprocal_rank']:.3f}, "
                f"reranked={reranked_metrics['reciprocal_rank']:.3f}"
            )

    finally:
        retriever.close()
        client.close()

    query_count = len(per_query_results)

    def mean_metric(pipeline: str, metric: str) -> float:
        if not query_count:
            return 0.0
        return sum(item[pipeline][metric] for item in per_query_results) / query_count

    report = {
        "dataset_version": golden["version"],
        "collection": settings.qdrant_collection,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "query_count": query_count,
        "k": K,
        "candidate_k": CANDIDATE_K,
        "rrf_k0": RRF_K0,
        "weights": list(WEIGHTS),
        "baseline": {
            "name": "hybrid_dense_bm25_weighted_rrf",
            "mean_precision_at_5": mean_metric("baseline_hybrid", "precision_at_5"),
            "mean_recall_at_5": mean_metric("baseline_hybrid", "recall_at_5"),
            "mean_reciprocal_rank": mean_reciprocal_rank(
                baseline_rankings, relevant_sets
            ),
        },
        "reranked": {
            "name": "hybrid_dense_bm25_weighted_rrf_cross_encoder",
            "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "mean_precision_at_5": mean_metric("hybrid_reranked", "precision_at_5"),
            "mean_recall_at_5": mean_metric("hybrid_reranked", "recall_at_5"),
            "mean_reciprocal_rank": mean_reciprocal_rank(
                reranked_rankings, relevant_sets
            ),
        },
        "results": per_query_results,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "hybrid_vs_reranked.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== OVERALL COMPARISON ===")
    print(json.dumps({key: report[key] for key in ("baseline", "reranked")}, indent=2))
    print(f"\nFull report saved to: {report_path}")


if __name__ == "__main__":
    main()
