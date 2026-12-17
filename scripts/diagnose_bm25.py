import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from qdrant_client import QdrantClient

from knowledge_assistant.config import settings
from knowledge_assistant.retrieval.bm25_retriever import (
    BM25Retriever,
    tokenize,
)
from knowledge_assistant.retrieval.corpus_loader import load_corpus

QUERIES = {
    "Q1": {
        "query": "How do I define and call a function in Python?",
        "relevant_ids": ["548930b6-424f-5c01-8113-8601f692f496"],
    },
    "Q2": {
        "query": "How do I handle exceptions in Python?",
        "relevant_ids": [
            "22d02ce2-e121-5837-b699-5cfe4f1239d6",
            "79dfebd6-e5d8-54e0-95fb-003a85357840",
            "51df144f-db85-54df-819b-20925c54cab4",
        ],
    },
    "Q3": {
        "query": "How do I work with lists in Python?",
        "relevant_ids": [
            "62c27ebd-d99b-5a21-84bb-a22c8d9d76a7",
            "7b85e523-917e-5f11-91ff-9c0d10b21f94",
            "43556171-98b1-5076-983c-6fed828210f7",
            "cae34c9a-0b4d-59aa-95cc-aab7583f487b",
        ],
    },
}


def main():
    client = QdrantClient(url=settings.qdrant_url)

    try:
        documents = load_corpus(
            client,
            settings.qdrant_collection,
        )
        retriever = BM25Retriever(documents)

        index_by_id = {document.chunk_id: index for index, document in enumerate(documents)}

        for label, item in QUERIES.items():
            query = item["query"]
            query_tokens = tokenize(query)

            # Inspect every raw BM25 score, without the > 0 filter.
            scores = retriever.bm25.get_scores(query_tokens)
            ranking = sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True,
            )
            rank_by_id = {
                documents[index].chunk_id: rank for rank, index in enumerate(ranking, start=1)
            }

            print(f"\n{'=' * 70}")
            print(f"{label}: {query}")
            print("Query tokens:", query_tokens)

            print("\nTop 10 raw BM25 results:")
            for index in ranking[:10]:
                document = documents[index]
                overlap = sorted(set(query_tokens) & set(tokenize(document.text)))
                print(
                    f"rank={rank_by_id[document.chunk_id]:3} "
                    f"score={scores[index]:9.4f} "
                    f"overlap={overlap} "
                    f"id={document.chunk_id}"
                )

            print("\nLabelled relevant chunks:")
            for chunk_id in item["relevant_ids"]:
                index = index_by_id.get(chunk_id)

                if index is None:
                    print(f"NOT FOUND: {chunk_id}")
                    continue

                document = documents[index]
                overlap = sorted(set(query_tokens) & set(tokenize(document.text)))
                print(
                    f"rank={rank_by_id[chunk_id]:3} "
                    f"score={scores[index]:9.4f} "
                    f"overlap={overlap} "
                    f"id={chunk_id}"
                )

    finally:
        client.close()


if __name__ == "__main__":
    main()
