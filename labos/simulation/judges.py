"""Logistic-temperature judge model used throughout the simulations.

Pre-analysis plan (Appendix B):
    y | i, j ~ Bernoulli(sigma((theta_i - theta_j) / (1 + epsilon)))

where epsilon >= 0 is the judge noise. epsilon = 0 recovers the noiseless
logistic-BT judge; larger epsilon flattens the curve and makes judges less
discriminating.
"""

from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable logistic sigmoid."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    neg = ~pos
    ex = np.exp(x[neg])
    out[neg] = ex / (1.0 + ex)
    return out


def logistic_judge_prob(
    theta_i: np.ndarray | float,
    theta_j: np.ndarray | float,
    epsilon: float = 0.0,
    discrimination: float = 1.0,
) -> np.ndarray | float:
    """P(i preferred to j) under the logistic-temperature judge.

    Args:
        theta_i, theta_j: latent abilities (scalars or broadcastable arrays).
        epsilon: judge-noise temperature parameter, >= 0.
        discrimination: IRT-style item discrimination 'a'. Multiplies the
            logit before the temperature scaling, equivalent to using an
            effective temperature (1 + epsilon) / a.

    Returns:
        Probability or array of probabilities of i >- j.
    """
    if epsilon < 0:
        raise ValueError(f"epsilon must be >= 0, got {epsilon}")
    if discrimination <= 0:
        raise ValueError(f"discrimination must be > 0, got {discrimination}")
    diff = np.asarray(theta_i) - np.asarray(theta_j)
    return _sigmoid(discrimination * diff / (1.0 + epsilon))


def judge_pairwise(
    theta_i: np.ndarray | float,
    theta_j: np.ndarray | float,
    rng: np.random.Generator,
    epsilon: float = 0.0,
    discrimination: float = 1.0,
) -> np.ndarray | int:
    """Sample 0/1 preferences from the logistic-temperature judge.

    Returns 1 if i is preferred to j, 0 otherwise.
    """
    p = logistic_judge_prob(theta_i, theta_j, epsilon=epsilon, discrimination=discrimination)
    if np.isscalar(p):
        return int(rng.random() < float(p))
    return (rng.random(size=p.shape) < p).astype(np.int8)
