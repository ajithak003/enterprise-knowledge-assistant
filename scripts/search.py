
"""Search the indexed documentation using semantic similarity."""

import sys
from pathlib import Path

# Support running this file directly from a source checkout, where the package
# has not been installed into the active Python environment yet.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from knowledge_assistant.retrieval.retriever import SemanticRetriever


def main() -> None:
    retriever = SemanticRetriever(top_k=5)

    try:
        query = input("Ask a question about Python: ").strip()
        results = retriever.retrieve(query)

        if not results:
            print("\nNo usable results found.")
            return

        for rank, result in enumerate(results, start=1):
            print(f"\n{'=' * 70}")
            print(f"Rank: {rank} | Similarity: {result.score:.4f}")
            print(f"Title: {result.title}")
            print(f"Source: {result.source_url}")
            print(f"Chunk index: {result.chunk_index}")
            print(f"Chunk ID: {result.chunk_id}")
            print(f"\n{result.text[:1000]}")

    finally:
        retriever.close()


if __name__ == "__main__":
    main()
