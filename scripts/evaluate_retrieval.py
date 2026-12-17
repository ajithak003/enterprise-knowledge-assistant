
"""Evaluate semantic retrieval against the golden dataset."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# The project uses a src/ layout; expose it when this script is run directly.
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
from knowledge_assistant.retrieval.retriever import SemanticRetriever

GOLDEN_PATH = PROJECT_ROOT / "evals" / "golden" / "retrieval_v1.json"
REPORT_DIR = PROJECT_ROOT / "evals" / "reports"
K = 5


def main() -> None:
    with GOLDEN_PATH.open(encoding="utf-8") as file:
        golden = json.load(file)

    encoder = EmbeddingEncoder(
        model_name=settings.embedding_model,
        expected_dimension=settings.embedding_dimension,
    )
    client = QdrantClient(url=settings.qdrant_url)

    retriever = SemanticRetriever(
        encoder=encoder,
        qdrant_client=client,
        collection_name=settings.qdrant_collection,
        top_k=K,
    )

    results = []
    ranked_results = []
    relevant_sets = []

    try:
        for item in golden["queries"]:
            retrieved = retriever.retrieve(item["query"])
            retrieved_ids = [chunk.chunk_id for chunk in retrieved]
            relevant_ids = set(item["relevant_chunk_ids"])

            precision = precision_at_k(retrieved_ids, relevant_ids, K)
            rr = reciprocal_rank(retrieved_ids, relevant_ids)

            ranked_results.append(retrieved_ids)
            relevant_sets.append(relevant_ids)

            results.append(
                {
                    "query_id": item["query_id"],
                    "query": item["query"],
                    "retrieved_count": len(retrieved_ids),
                    "relevant_retrieved_at_k": sum(
                        chunk_id in relevant_ids
                        for chunk_id in retrieved_ids[:K]
                    ),
                    "precision_at_5": precision,
                    "reciprocal_rank": rr,
                    "retrieved_chunk_ids": retrieved_ids,
                }
            )
    finally:
        retriever.close()
        client.close()

    report = {
        "dataset_version": golden["version"],
        "retriever": "semantic",
        "collection": settings.qdrant_collection,
        "k": K,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "query_count": len(results),
        "mean_precision_at_5": (
            sum(item["precision_at_5"] for item in results) / len(results)
            if results
            else 0.0
        ),
        "mean_reciprocal_rank": mean_reciprocal_rank(
            ranked_results, relevant_sets
        ),
        "results": results,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "semantic_baseline.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
