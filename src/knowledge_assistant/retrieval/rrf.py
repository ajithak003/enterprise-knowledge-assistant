
"""Reciprocal Rank Fusion for combining retrieval rankings."""

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class FusedResult:
    chunk_id: str
    score: float


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k0: int = 60,
    top_k: int = 5,
) -> list[FusedResult]:
    """Fuse ranked chunk IDs using Reciprocal Rank Fusion."""
    return weighted_reciprocal_rank_fusion(
        rankings,
        weights=(1.0,) * len(rankings),
        k0=k0,
        top_k=top_k,
    )


def weighted_reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    weights: Sequence[float] = (2.0, 1.0),
    k0: int = 60,
    top_k: int = 5,
) -> list[FusedResult]:
    """Fuse ranked chunk IDs using weighted Reciprocal Rank Fusion."""
    if not rankings:
        return []
    if k0 <= 0:
        raise ValueError("k0 must be greater than zero")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if len(rankings) != len(weights):
        raise ValueError("Each ranking must have a corresponding weight")
    if any(
        not isinstance(weight, (int, float))
        or not math.isfinite(weight)
        or weight < 0
        for weight in weights
    ):
        raise ValueError("Weights must be non-negative numbers")

    scores: dict[str, float] = {}

    for ranking, weight in zip(rankings, weights):
        seen_in_ranking: set[str] = set()

        for rank, chunk_id in enumerate(ranking, start=1):
            if chunk_id in seen_in_ranking:
                continue

            seen_in_ranking.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (
                k0 + rank
            )

    ranked = sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0]),
    )

    return [
        FusedResult(chunk_id=chunk_id, score=score)
        for chunk_id, score in ranked[:top_k]
    ]
