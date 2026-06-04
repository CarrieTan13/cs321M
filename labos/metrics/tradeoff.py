"""Trade-off detection rate for the multidim BT-IRT analysis (H5).

A trade-off pair is two models where one is strong on category c and weak on
c', and the other is the reverse. Scalar BT sees them as roughly equal;
multidim BT-IRT should recover both category-specific orderings.

The trade-off detection rate is the fraction of such pairs in which the
estimator orders both categories correctly.
"""

from __future__ import annotations

import numpy as np


def correctly_orders_categories(
    truth_matrix: np.ndarray,
    estimate_matrix: np.ndarray,
    categories: tuple[int, int],
) -> bool:
    """True iff the estimator's per-category ranking matches truth for both cats.

    Args:
        truth_matrix: (K=2, C) ground-truth ability matrix.
        estimate_matrix: (K=2, C) estimated ability matrix.
        categories: pair (c0, c1) of category indices to check.
    """
    if truth_matrix.shape[0] != 2 or estimate_matrix.shape[0] != 2:
        raise ValueError("expected K=2 trade-off pair")
    c0, c1 = categories
    truth_order_c0 = truth_matrix[0, c0] > truth_matrix[1, c0]
    truth_order_c1 = truth_matrix[0, c1] > truth_matrix[1, c1]
    est_order_c0 = estimate_matrix[0, c0] > estimate_matrix[1, c0]
    est_order_c1 = estimate_matrix[0, c1] > estimate_matrix[1, c1]
    return (truth_order_c0 == est_order_c0) and (truth_order_c1 == est_order_c1)


def tradeoff_detection_rate(
    truth_matrices: list[np.ndarray],
    estimate_matrices: list[np.ndarray],
    category_pairs: list[tuple[int, int]],
) -> float:
    """Fraction of trade-off pairs in which the estimator orders both cats correctly."""
    if not (len(truth_matrices) == len(estimate_matrices) == len(category_pairs)):
        raise ValueError("list lengths must match")
    if len(truth_matrices) == 0:
        return float("nan")
    hits = 0
    for t, e, cats in zip(truth_matrices, estimate_matrices, category_pairs):
        if correctly_orders_categories(t, e, cats):
            hits += 1
    return hits / len(truth_matrices)
