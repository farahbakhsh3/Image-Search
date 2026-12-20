import numpy as np

from eval import average_precision_at_k


def test_average_precision_at_k_uses_relevant_ranks():
    assert average_precision_at_k(np.array([True, False, True, False])) == 0.8333333333333333


def test_average_precision_at_k_returns_zero_without_hits():
    assert average_precision_at_k(np.array([False, False, False])) == 0.0


def test_average_precision_respects_k():
    assert average_precision_at_k(np.array([True, False, True]), k=2) == 1.0
