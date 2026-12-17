import pytest

from knowledge_assistant.retrieval.rrf import weighted_reciprocal_rank_fusion


@pytest.mark.parametrize(
    "weights",
    [
        (-1.0, 1.0),
        (float("nan"), 1.0),
        (float("inf"), 1.0),
    ],
)
def test_weighted_rrf_rejects_invalid_weights(weights):
    with pytest.raises(ValueError, match="Weights must be non-negative"):
        weighted_reciprocal_rank_fusion([["a"], ["b"]], weights=weights)


def test_weighted_rrf_rejects_mismatched_ranking_and_weight_counts():
    with pytest.raises(ValueError, match="Each ranking must have a corresponding weight"):
        weighted_reciprocal_rank_fusion([["a"]], weights=(2.0, 1.0))


def test_weighted_rrf_counts_duplicate_ids_once_per_ranking():
    results = weighted_reciprocal_rank_fusion(
        [["a", "a", "b"], ["b", "a"]],
        weights=(2.0, 1.0),
    )

    scores = {result.chunk_id: result.score for result in results}

    assert set(scores) == {"a", "b"}
    assert scores["a"] == pytest.approx(2.0 / 61 + 1.0 / 62)
    assert scores["b"] == pytest.approx(2.0 / 63 + 1.0 / 61)


def test_weighted_rrf_handles_empty_rankings():
    assert weighted_reciprocal_rank_fusion([]) == []
    assert weighted_reciprocal_rank_fusion(
        [[], []], weights=(2.0, 1.0)
    ) == []


def test_weighted_rrf_uses_weights_in_expected_scores():
    results = weighted_reciprocal_rank_fusion(
        [["a", "b"], ["b", "a"]],
        weights=(2.0, 1.0),
        k0=60,
        top_k=2,
    )

    scores = {result.chunk_id: result.score for result in results}

    assert scores["a"] == pytest.approx(2.0 / 61 + 1.0 / 62)
    assert scores["b"] == pytest.approx(2.0 / 62 + 1.0 / 61)
    assert results[0].chunk_id == "a"
