
"""Load all indexed chunks from Qdrant for lexical retrieval."""

from qdrant_client import QdrantClient

from knowledge_assistant.retrieval.bm25_retriever import BM25Document


def load_corpus(
    client: QdrantClient,
    collection_name: str,
    page_size: int = 100,
) -> list[BM25Document]:
    """Scroll through the complete collection and load valid chunks."""
    if page_size <= 0:
        raise ValueError("page_size must be greater than zero")

    documents: list[BM25Document] = []
    offset = None
    seen_ids: set[str] = set()

    while True:
        points, next_offset = client.scroll(
            collection_name=collection_name,
            limit=page_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            payload = point.payload or {}
            required = (
                "chunk_id",
                "text",
                "title",
                "source_url",
                "document_id",
                "chunk_index",
            )

            if any(payload.get(field) is None for field in required):
                continue

            chunk_id = str(payload["chunk_id"])
            if chunk_id in seen_ids:
                continue

            seen_ids.add(chunk_id)
            documents.append(
                BM25Document(
                    chunk_id=chunk_id,
                    text=str(payload["text"]),
                    title=str(payload["title"]),
                    source_url=str(payload["source_url"]),
                    document_id=str(payload["document_id"]),
                    chunk_index=int(payload["chunk_index"]),
                )
            )

        if next_offset is None:
            break

        offset = next_offset

    if not documents:
        raise ValueError(
            f"No valid chunks found in Qdrant collection {collection_name!r}"
        )

    return documents
