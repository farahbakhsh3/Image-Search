import numpy as np
import pytest

from retrieval import cosine_top_k


def test_cosine_search_finds_exact_match_first():
    gallery = np.array([[0, 1], [1, 0], [-1, 0]], dtype=np.float32)
    indices, scores = cosine_top_k(np.array([[1, 0]], dtype=np.float32), gallery, 1)
    assert indices.tolist() == [1]
    assert scores.tolist() == pytest.approx([1.0])


def test_cosine_search_is_scale_invariant():
    gallery = np.array([[10, 0], [0, 5], [-2, 0]], dtype=np.float32)
    indices, _ = cosine_top_k(np.array([[100, 0]], dtype=np.float32), gallery, 2)
    assert indices.tolist() == [0, 1]
