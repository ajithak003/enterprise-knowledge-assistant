
"""Metrics for evaluating information retrieval quality."""

from collections.abc import Sequence


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Fraction of the top-k retrieved chunks that are relevant."""
    if k <= 0:
        raise ValueError("k must be greater than zero")

    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0

    return sum(chunk_id in relevant_ids for chunk_id in top_k) / k


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
) -> float:
    """Return the reciprocal rank of the first relevant result."""
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(
    ranked_results: Sequence[Sequence[str]],
    relevant_sets: Sequence[set[str]],
) -> float:
    """Calculate MRR across multiple queries."""
    if len(ranked_results) != len(relevant_sets):
        raise ValueError(
            "ranked_results and relevant_sets must have the same length"
        )

    if not ranked_results:
        return 0.0

    scores = [
        reciprocal_rank(retrieved, relevant)
        for retrieved, relevant in zip(
            ranked_results, relevant_sets, strict=True
        )
    ]

    return sum(scores) / len(scores)
