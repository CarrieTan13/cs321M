"""Split-half stability: fit estimator on two halves, compare rankings.

A common reliability check: if the estimator's ranking is stable under
random subsetting of the comparison data, we trust it more.
"""

from __future__ import annotations

from typing import Callable
import numpy as np

from labos.metrics.rank import kendall_tau


def split_half_stability(
    fit_fn: Callable[[np.ndarray, np.random.Generator], np.ndarray],
    comparisons: np.ndarray,
    rng: np.random.Generator,
    n_splits: int = 20,
) -> float:
    """Mean Kendall's tau between rankings fit on two random halves.

    Args:
        fit_fn: callable taking (comparisons, rng) -> ability vector of
            shape (K,). Allowed to be stochastic (rng is passed through).
        comparisons: array of comparisons consumable by fit_fn.
        rng: numpy random generator (used for splitting AND passed to fit_fn).
        n_splits: number of random half-splits to average over.

    Returns:
        Mean per-split Kendall's tau, in [-1, 1].
    """
    N = len(comparisons)
    taus = np.zeros(n_splits, dtype=float)
    for s in range(n_splits):
        perm = rng.permutation(N)
        half = N // 2
        a_idx = perm[:half]
        b_idx = perm[half : 2 * half]
        theta_a = fit_fn(comparisons[a_idx], rng)
        theta_b = fit_fn(comparisons[b_idx], rng)
        taus[s] = kendall_tau(theta_a, theta_b)
    return float(taus.mean())
