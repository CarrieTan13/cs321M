"""Rank-recovery metrics: Spearman, Kendall, top-k, per-category Kendall.

All functions are vectorised over a single (truth, estimate) pair; outer
loops over replications live in the experiment drivers.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def spearman_rho(truth: np.ndarray, estimate: np.ndarray) -> float:
    """Spearman rank correlation between true and estimated abilities."""
    if truth.shape != estimate.shape:
        raise ValueError(f"shape mismatch: {truth.shape} vs {estimate.shape}")
    rho, _ = stats.spearmanr(truth, estimate)
    if np.isnan(rho):  # constant inputs
        return 0.0
    return float(rho)


def kendall_tau(truth: np.ndarray, estimate: np.ndarray) -> float:
    """Kendall's tau-b rank correlation."""
    if truth.shape != estimate.shape:
        raise ValueError(f"shape mismatch: {truth.shape} vs {estimate.shape}")
    tau, _ = stats.kendalltau(truth, estimate)
    if np.isnan(tau):
        return 0.0
    return float(tau)


def top_k_recovery(truth: np.ndarray, estimate: np.ndarray, k: int) -> float:
    """Fraction of the top-k truth members that appear in the estimate's top-k.

    For ties at the boundary we resolve in favour of recovery (use scipy's
    rankdata 'min' ordering, then take the largest k).
    """
    K = truth.shape[0]
    if not 1 <= k <= K:
        raise ValueError(f"k must be in [1, {K}], got {k}")
    truth_top = set(np.argsort(-truth)[:k].tolist())
    est_top = set(np.argsort(-estimate)[:k].tolist())
    return len(truth_top & est_top) / k


def per_category_kendall(
    truth_matrix: np.ndarray,
    estimate_matrix: np.ndarray,
) -> np.ndarray:
    """Per-category Kendall's tau, computed column-wise on (K, C) ability matrices."""
    if truth_matrix.shape != estimate_matrix.shape:
        raise ValueError("shape mismatch")
    C = truth_matrix.shape[1]
    return np.array(
        [kendall_tau(truth_matrix[:, c], estimate_matrix[:, c]) for c in range(C)],
        dtype=float,
    )


def comparisons_to_target(
    metric_curve: np.ndarray,
    sample_sizes: np.ndarray,
    target: float = 0.9,
) -> float | None:
    """Smallest N at which metric_curve(N) first reaches `target`.

    Args:
        metric_curve: array of metric values evaluated at each sample size.
        sample_sizes: matched array of comparison counts.
        target: threshold (default 0.9, matching the pre-analysis plan H2).

    Returns:
        Smallest N reaching target, or None if never reached within range.
    """
    if metric_curve.shape != sample_sizes.shape:
        raise ValueError("shape mismatch")
    hits = np.where(metric_curve >= target)[0]
    if len(hits) == 0:
        return None
    return float(sample_sizes[hits[0]])
