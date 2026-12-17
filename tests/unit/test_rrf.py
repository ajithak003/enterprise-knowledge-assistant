
import pytest

from knowledge_assistant.retrieval.rrf import reciprocal_rank_fusion


def test_rrf_rewards_chunks_appearing_in_both_rankings():
    results = reciprocal_rank_fusion(
        [
            ["a", "b", "c"],
            ["b", "d", "a"],
        ],
        k0=60,
        top_k=4,
    )

    assert results[0].chunk_id == "a" or results[0].chunk_id == "b"
    assert {result.chunk_id for result in results} == {"a", "b", "c", "d"}


def test_rrf_scores_a_shared_chunk_from_both_rankings():
    results = reciprocal_rank_fusion(
        [["a", "b"], ["b", "a"]],
        k0=60,
        top_k=2,
    )

    scores = {result.chunk_id: result.score for result in results}

    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k0=0)

    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], top_k=0)


def test_rrf_handles_empty_rankings():
    assert reciprocal_rank_fusion([[], []]) == []
