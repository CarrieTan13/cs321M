"""Sample latent ability vectors for simulated planner / VLM models.

Two ability schemes are supported:

  * scalar  -- theta[k] ~ N(0, sigma_theta**2). Used by the whole-protocol
               Arena (Section 3.2 of the pre-analysis plan) and by all
               scalar BT estimators.

  * multidim -- theta[k, c] = alpha[k] + delta[k, c] with
               alpha[k] ~ N(0, sigma_alpha**2),
               delta[k, c] ~ N(0, sigma_delta_c**2).
               Used by the step-wise Arena and by the benchmark IRT model.

Sum-to-zero constraints are applied after sampling so the ground-truth
parameters live in the same identified space the estimators target.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from labos import NUM_CATEGORIES


@dataclass(frozen=True)
class ScalarAbilities:
    """Ground-truth scalar abilities for K models."""

    theta: np.ndarray  # shape (K,)

    @property
    def K(self) -> int:
        return int(self.theta.shape[0])

    def true_ranking(self) -> np.ndarray:
        """Return indices sorted from strongest to weakest model."""
        return np.argsort(-self.theta)


@dataclass(frozen=True)
class MultidimAbilities:
    """Ground-truth ability vectors for K models across C categories.

    theta[k, c] = alpha[k] + delta[k, c]
    """

    alpha: np.ndarray  # shape (K,)
    delta: np.ndarray  # shape (K, C)
    sigma_delta: np.ndarray  # shape (C,) -- per-category SD used at sampling

    @property
    def K(self) -> int:
        return int(self.alpha.shape[0])

    @property
    def C(self) -> int:
        return int(self.delta.shape[1])

    @property
    def theta(self) -> np.ndarray:
        """Per-category ability matrix, shape (K, C)."""
        return self.alpha[:, None] + self.delta

    def global_ranking(self) -> np.ndarray:
        """Indices sorted by headline ability alpha, strongest first."""
        return np.argsort(-self.alpha)

    def category_ranking(self, c: int) -> np.ndarray:
        """Indices sorted by per-category ability theta[:, c]."""
        return np.argsort(-self.theta[:, c])


def sample_abilities(
    K: int,
    sigma_theta: float,
    rng: np.random.Generator,
) -> ScalarAbilities:
    """Sample scalar abilities theta_k ~ N(0, sigma_theta**2), then center.

    Centering enforces sum_k theta_k = 0, matching the sum-to-zero
    identifiability constraint used by every BT-family estimator.
    """
    if K < 2:
        raise ValueError(f"K must be >= 2, got {K}")
    if sigma_theta <= 0:
        raise ValueError(f"sigma_theta must be > 0, got {sigma_theta}")
    theta = rng.normal(0.0, sigma_theta, size=K)
    theta = theta - theta.mean()
    return ScalarAbilities(theta=theta)


def sample_multidim_abilities(
    K: int,
    sigma_alpha: float,
    sigma_delta: float | np.ndarray,
    rng: np.random.Generator,
    C: int = NUM_CATEGORIES,
) -> MultidimAbilities:
    """Sample hierarchical multidim abilities theta[k, c] = alpha[k] + delta[k, c].

    Args:
        K: number of models.
        sigma_alpha: SD of the headline ability alpha across models.
        sigma_delta: SD of the per-category deviation delta. Either a scalar
            (same SD across categories) or an array of shape (C,).
        rng: numpy random generator.
        C: number of categories (default = NUM_CATEGORIES = 6 AutoBio
            primitives).

    Identifiability: sum_k alpha_k = 0 and sum_k delta[k, c] = 0 for each c.
    """
    if K < 2:
        raise ValueError(f"K must be >= 2, got {K}")
    if sigma_alpha <= 0:
        raise ValueError(f"sigma_alpha must be > 0, got {sigma_alpha}")
    sd = np.broadcast_to(np.asarray(sigma_delta, dtype=float), (C,)).copy()
    if np.any(sd <= 0):
        raise ValueError("sigma_delta entries must be > 0")

    alpha = rng.normal(0.0, sigma_alpha, size=K)
    alpha = alpha - alpha.mean()

    delta = rng.normal(0.0, sd[None, :], size=(K, C))
    delta = delta - delta.mean(axis=0, keepdims=True)

    return MultidimAbilities(alpha=alpha, delta=delta, sigma_delta=sd)


def sample_tradeoff_pair(
    sigma_alpha: float,
    sigma_delta: float,
    rng: np.random.Generator,
    C: int = NUM_CATEGORIES,
    swap_categories: tuple[int, int] | None = None,
) -> MultidimAbilities:
    """Sample two models that are *category-incomparable*.

    The pair has near-identical headline alpha but opposite-signed deviations
    on two designated categories: model 0 is strong on category c0 and weak
    on c1; model 1 is the reverse. Scalar BT cannot disentangle these models.

    Args:
        sigma_alpha: SD used to sample tiny alpha jitter (kept small).
        sigma_delta: magnitude of the trade-off deviations.
        rng: numpy random generator.
        C: number of categories.
        swap_categories: pair (c0, c1) of categories to flip. If None, pick
            two distinct categories uniformly at random.

    Returns MultidimAbilities for K=2.
    """
    if swap_categories is None:
        c0, c1 = rng.choice(C, size=2, replace=False)
    else:
        c0, c1 = swap_categories
        if c0 == c1 or not (0 <= c0 < C) or not (0 <= c1 < C):
            raise ValueError(f"swap_categories must be a pair of distinct ids in [0,{C})")

    alpha = rng.normal(0.0, sigma_alpha, size=2)
    alpha = alpha - alpha.mean()

    delta = rng.normal(0.0, sigma_delta * 0.1, size=(2, C))  # small noise
    delta[0, c0] += sigma_delta
    delta[0, c1] -= sigma_delta
    delta[1, c0] -= sigma_delta
    delta[1, c1] += sigma_delta
    delta = delta - delta.mean(axis=0, keepdims=True)

    sd = np.full(C, sigma_delta, dtype=float)
    return MultidimAbilities(alpha=alpha, delta=delta, sigma_delta=sd)
