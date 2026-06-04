"""Calibration metrics for Bayesian estimators.

Empirical 95% credible-interval coverage: fraction of ground-truth
parameters that fall inside the estimator's 95% CI. A well-calibrated
estimator hits ~0.95.
"""

from __future__ import annotations

import numpy as np


def ci_coverage(
    truth: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Fraction of truth values inside [lower, upper], averaged over entries."""
    if truth.shape != lower.shape or truth.shape != upper.shape:
        raise ValueError("shape mismatch")
    if np.any(upper < lower):
        raise ValueError("upper < lower in at least one entry")
    inside = (truth >= lower) & (truth <= upper)
    return float(inside.mean())


def ci_width(lower: np.ndarray, upper: np.ndarray) -> float:
    """Mean credible-interval width."""
    if lower.shape != upper.shape:
        raise ValueError("shape mismatch")
    return float((upper - lower).mean())


def expected_calibration_error(
    truth: np.ndarray,
    posterior_means: np.ndarray,
    posterior_sds: np.ndarray,
    levels: np.ndarray | None = None,
) -> float:
    """Expected calibration error across nominal CI levels.

    For each level p in `levels` we compute the empirical coverage of the
    central p% credible interval (assuming Gaussian posteriors) and average
    |empirical - p|.
    """
    if levels is None:
        levels = np.linspace(0.1, 0.9, 9)
    from scipy.stats import norm

    diffs = []
    for p in levels:
        z = float(norm.ppf(0.5 + p / 2))
        lo = posterior_means - z * posterior_sds
        hi = posterior_means + z * posterior_sds
        diffs.append(abs(ci_coverage(truth, lo, hi) - float(p)))
    return float(np.mean(diffs))
