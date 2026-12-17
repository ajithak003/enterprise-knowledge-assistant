import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import json

from qdrant_client import QdrantClient

from knowledge_assistant.config import settings
from knowledge_assistant.retrieval.corpus_loader import load_corpus


def main():
    golden_path = PROJECT_ROOT / "evals" / "golden" / "retrieval_v1.json"

    with golden_path.open(encoding="utf-8") as file:
        golden = json.load(file)

    client = QdrantClient(url=settings.qdrant_url)

    try:
        corpus = load_corpus(
            client,
            settings.qdrant_collection,
        )

        documents = {document.chunk_id: document for document in corpus}

        for query in golden["queries"]:
            print(f"\n{'=' * 70}")
            print(f"{query['query_id']}: {query['query']}")

            for chunk_id in query["relevant_chunk_ids"]:
                document = documents.get(chunk_id)

                print(f"\nRelevant chunk ID: {chunk_id}")

                if document is None:
                    print("ERROR: Chunk not found in the indexed corpus.")
                    continue

                print(f"Title: {document.title}")
                print(f"Chunk index: {document.chunk_index}")
                print(f"Source: {document.source_url}")
                print("Text:")
                print(document.text)

    finally:
        client.close()


if __name__ == "__main__":
    main()
