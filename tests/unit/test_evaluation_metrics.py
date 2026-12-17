
import pytest

from knowledge_assistant.evaluation.metrics import (
    mean_reciprocal_rank,
    precision_at_k,
    reciprocal_rank,
)


def test_precision_at_k():
    retrieved = ["a", "b", "c", "d", "e"]
    relevant = {"b", "d"}

    assert precision_at_k(retrieved, relevant, 5) == pytest.approx(0.4)


def test_precision_at_k_uses_only_top_k():
    retrieved = ["a", "b", "c"]
    relevant = {"c"}

    assert precision_at_k(retrieved, relevant, 2) == 0.0


def test_precision_at_k_rejects_invalid_k():
    with pytest.raises(ValueError):
        precision_at_k(["a"], {"a"}, 0)


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], {"b"}) == pytest.approx(0.5)


def test_reciprocal_rank_when_nothing_is_relevant():
    assert reciprocal_rank(["a", "b"], {"c"}) == 0.0


def test_mean_reciprocal_rank():
    results = [
        ["a", "b", "c"],
        ["x", "y", "z"],
        ["p", "q", "r"],
    ]
    relevant_sets = [
        {"b"},
        {"x"},
        {"missing"},
    ]

    # (1/2 + 1/1 + 0) / 3 = 0.5
    assert mean_reciprocal_rank(results, relevant_sets) == pytest.approx(0.5)


def test_mrr_rejects_mismatched_input_lengths():
    with pytest.raises(ValueError):
        mean_reciprocal_rank([["a"]], [])
