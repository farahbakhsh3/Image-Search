import numpy as np
import pytest

from retrieval import (
    average_precision_at_k,
    cosine_top_k,
    evaluate_retrieval,
    l2_normalize,
    precision_at_k,
)


@pytest.mark.parametrize(
    ("relevance", "k", "expected"),
    [
        ([True, False, True, False], 4, 0.5),
        ([True, False, True, False], 3, 2 / 3),
        ([False, False, False], 3, 0.0),
        ([True, True, True], 3, 1.0),
        ([True, False], 5, 0.2),
    ],
)
def test_precision_at_k(relevance, k, expected):
    assert precision_at_k(relevance, k) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("relevance", "k", "expected"),
    [
        ([True, False, True, False], 4, 5 / 6),
        ([True, False, True, False], 2, 1.0),
        ([False, False, False], 3, 0.0),
        ([True, True, True], 3, 1.0),
        ([False, True, True], 3, 7 / 12),
    ],
)
def test_average_precision_at_k(relevance, k, expected):
    assert average_precision_at_k(relevance, k) == pytest.approx(expected)


@pytest.mark.parametrize("k", [0, -1])
def test_metrics_reject_non_positive_k(k):
    with pytest.raises(ValueError):
        precision_at_k([True], k)
    with pytest.raises(ValueError):
        average_precision_at_k([True], k)


def test_l2_normalize_returns_unit_rows_and_preserves_zero_rows():
    result = l2_normalize(np.array([[3, 4], [0, 0]], dtype=np.float32))
    np.testing.assert_allclose(result[0], [0.6, 0.8])
    np.testing.assert_array_equal(result[1], [0, 0])


def test_l2_normalize_rejects_invalid_input():
    with pytest.raises(ValueError):
        l2_normalize(np.array([1, 2]))
    with pytest.raises(ValueError):
        l2_normalize(np.array([[1, np.nan]]))


@pytest.mark.parametrize("eps", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_l2_normalize_rejects_non_finite_or_non_positive_epsilon(eps):
    with pytest.raises(ValueError, match="finite positive"):
        l2_normalize(np.array([[1.0, 2.0]]), eps=eps)


def test_cosine_top_k_returns_descending_scores_and_indices():
    gallery = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    indices, scores = cosine_top_k(np.array([[1, 0]]), gallery, k=2)
    np.testing.assert_array_equal(indices, [0, 1])
    np.testing.assert_allclose(scores, [1.0, 0.0])


@pytest.mark.parametrize(
    ("query", "gallery", "k"),
    [
        (np.ones((2, 2)), np.ones((3, 2)), 1),
        (np.ones((1, 3)), np.ones((3, 2)), 1),
        (np.ones((1, 2)), np.ones((3, 2)), 4),
    ],
)
def test_cosine_top_k_rejects_invalid_shapes_and_k(query, gallery, k):
    with pytest.raises(ValueError):
        cosine_top_k(query, gallery, k)


def test_evaluate_retrieval_matches_hand_calculated_metrics():
    # Both queries retrieve one relevant and one non-relevant image in their top-2.
    queries = np.array([[1, 0], [0, 1]], dtype=np.float32)
    gallery = np.array([[1, 0], [0.8, 0.2], [0.7, 0.3], [0, 1]], dtype=np.float32)
    query_labels = np.array([0, 1])
    gallery_labels = np.array([0, 1, 0, 1])
    p_at_k, map_at_k = evaluate_retrieval(
        queries, gallery, query_labels, gallery_labels, k=2, chunk_size=1
    )
    assert p_at_k == pytest.approx(0.5)
    assert map_at_k == pytest.approx(1.0)


def test_evaluation_is_invariant_to_chunk_size():
    rng = np.random.default_rng(7)
    queries = rng.normal(size=(7, 4)).astype(np.float32)
    gallery = rng.normal(size=(13, 4)).astype(np.float32)
    q_labels = np.arange(7) % 3
    g_labels = np.arange(13) % 3
    small = evaluate_retrieval(queries, gallery, q_labels, g_labels, k=4, chunk_size=1)
    large = evaluate_retrieval(queries, gallery, q_labels, g_labels, k=4, chunk_size=20)
    assert small == pytest.approx(large)


def test_evaluation_rejects_mismatched_label_lengths():
    with pytest.raises(ValueError):
        evaluate_retrieval(np.ones((2, 3)), np.ones((4, 3)), [0], [0, 1, 0, 1])
