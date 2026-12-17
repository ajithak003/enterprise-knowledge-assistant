from dataclasses import replace
from typing import Sequence

from sentence_transformers import CrossEncoder

from knowledge_assistant.retrieval.retriever import RetrievedChunk


class CrossEncoderReranker:
    """Rerank retrieved chunks using query–document relevance scores."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 16,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        self.model = CrossEncoder(model_name)
        self.batch_size = batch_size

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Return the highest-scoring candidates for the query."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        if not candidates:
            return []

        pairs = [(query.strip(), f"{chunk.title}\n\n{chunk.text}") for chunk in candidates]

        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        scored_chunks = [
            replace(chunk, score=float(score))
            for chunk, score in zip(candidates, scores, strict=True)
        ]

        # Sort by relevance score, highest first.
        ranked = sorted(
            scored_chunks,
            key=lambda chunk: chunk.score,
            reverse=True,
        )

        return ranked[:top_k]
