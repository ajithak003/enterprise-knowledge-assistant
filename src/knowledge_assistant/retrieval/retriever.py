
"""Retrieve semantically relevant chunks from Qdrant."""

from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient

from knowledge_assistant.config import settings
from knowledge_assistant.embeddings.encoder import EmbeddingEncoder


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk retrieved from the vector index."""

    chunk_id: str
    text: str
    title: str
    source_url: str
    score: float
    document_id: str
    chunk_index: int


class SemanticRetriever:
    """Embed user queries and retrieve their nearest document chunks."""

    def __init__(
        self,
        encoder: Any | None = None,
        qdrant_client: QdrantClient | None = None,
        collection_name: str | None = None,
        top_k: int = 5,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        self.encoder = encoder or EmbeddingEncoder(
            model_name=settings.embedding_model,
            expected_dimension=settings.embedding_dimension,
        )
        self.client = qdrant_client or QdrantClient(
            url=settings.qdrant_url,
        )
        self.collection_name = collection_name or settings.qdrant_collection
        self.top_k = top_k
        self._owns_client = qdrant_client is None

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        """Return the most similar chunks for a non-empty query."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")

        query_vector = self.encoder.embed_query(query.strip())

        if len(query_vector) != settings.embedding_dimension:
            raise ValueError(
                "Query embedding dimension mismatch: "
                f"expected {settings.embedding_dimension}, "
                f"received {len(query_vector)}."
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=self.top_k,
            with_payload=True,
            with_vectors=False,
        )

        results: list[RetrievedChunk] = []

        for point in response.points:
            payload = point.payload or {}

            # Ignore malformed points instead of returning fabricated evidence.
            required = (
                "text",
                "title",
                "source_url",
                "document_id",
                "chunk_index",
            )
            if any(key not in payload for key in required):
                continue

            results.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", point.id)),
                    text=str(payload["text"]),
                    title=str(payload["title"]),
                    source_url=str(payload["source_url"]),
                    score=float(point.score),
                    document_id=str(payload["document_id"]),
                    chunk_index=int(payload["chunk_index"]),
                )
            )

        return results

    def close(self) -> None:
        """Close the Qdrant client only when this class created it."""
        if self._owns_client:
            self.client.close()
