"""Multidimensional 2PL IRT for the static benchmark.

This is the benchmark-side instantiation of the same hierarchical
decomposition used by the BT-IRT model:

    alpha_m        ~ N(0, tau_alpha^2)
    sigma_c        ~ HalfNormal
    delta_{m,c}    ~ N(0, sigma_c^2)
    theta_{m,c}    =  alpha_m + delta_{m,c}
    log a_i        ~ N(0, sigma_a^2)
    b_i            ~ N(0, sigma_b^2)
    y_{m,i}        ~ Bernoulli(sigma(a_i * (theta_{m, c(i)} - b_i)))

where c(i) is the error-subtype tag of item i. Comparing this estimator's
per-subtype ranking against a naive aggregate-correct-rate baseline is the
§5.5 coda result of the paper.

The aggregate-correct baseline is provided as a static class method for
convenience.
"""

from __future__ import annotations

import numpy as np

from labos import NUM_CATEGORIES


class MultidimIRT2PL:
    """Multidimensional 2PL IRT for item-wise benchmark responses."""

    name = "MultidimIRT2PL"

    def __init__(
        self,
        C: int = NUM_CATEGORIES,
        tau_alpha: float = 1.0,
        prior_sigma_delta: float = 0.5,
        sigma_a_log: float = 0.5,
        sigma_b: float = 1.0,
        draws: int = 500,
        tune: int = 500,
        chains: int = 2,
        target_accept: float = 0.9,
        progressbar: bool = False,
    ) -> None:
        self.C = int(C)
        self.tau_alpha = float(tau_alpha)
        self.prior_sigma_delta = float(prior_sigma_delta)
        self.sigma_a_log = float(sigma_a_log)
        self.sigma_b = float(sigma_b)
        self.draws = int(draws)
        self.tune = int(tune)
        self.chains = int(chains)
        self.target_accept = float(target_accept)
        self.progressbar = bool(progressbar)
        # Outputs
        self.M_: int | None = None
        self.alpha_: np.ndarray | None = None
        self.delta_: np.ndarray | None = None
        self.theta_matrix_: np.ndarray | None = None
        self.theta_: np.ndarray | None = None  # alias for alpha
        self.b_: np.ndarray | None = None
        self.a_: np.ndarray | None = None
        self.posterior_alpha_: np.ndarray | None = None
        self.posterior_delta_: np.ndarray | None = None

    def fit(
        self,
        responses: np.ndarray,
        subtype: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> "MultidimIRT2PL":
        """Fit on an M x I correctness matrix with per-item subtype labels.

        Args:
            responses: shape (M, I), int8 in {0, 1}.
            subtype: shape (I,), int in [0, C).
            rng: numpy random generator.
        """
        import pymc as pm

        responses = np.asarray(responses, dtype=np.int32)
        subtype = np.asarray(subtype, dtype=np.int32)
        M, I = responses.shape
        self.M_ = M
        if subtype.shape[0] != I:
            raise ValueError("subtype length must equal I")
        seed = int(rng.integers(0, 2**31 - 1)) if rng is not None else 0

        with pm.Model() as model:
            alpha = pm.ZeroSumNormal("alpha", sigma=self.tau_alpha, shape=M)
            sigma_c = pm.HalfNormal("sigma_c", sigma=self.prior_sigma_delta, shape=self.C)
            delta_t = pm.ZeroSumNormal(
                "delta_cm",
                sigma=sigma_c[:, None],
                shape=(self.C, M),
                n_zerosum_axes=1,
            )
            delta = pm.Deterministic("delta", delta_t.T)  # (M, C)
            theta_mat = pm.Deterministic("theta", alpha[:, None] + delta)

            log_a = pm.Normal("log_a", mu=0, sigma=self.sigma_a_log, shape=I)
            a = pm.Deterministic("a", pm.math.exp(log_a))
            b = pm.Normal("b", mu=0, sigma=self.sigma_b, shape=I)

            theta_at_item = theta_mat[:, subtype]  # (M, I)
            logits = a[None, :] * (theta_at_item - b[None, :])
            pm.Bernoulli("y", logit_p=logits, observed=responses)

            idata = pm.sample(
                draws=self.draws,
                tune=self.tune,
                chains=self.chains,
                target_accept=self.target_accept,
                random_seed=seed,
                progressbar=self.progressbar,
                compute_convergence_checks=False,
            )

        alpha_s = idata.posterior["alpha"].values.reshape(-1, M)
        delta_s = idata.posterior["delta"].values.reshape(-1, M, self.C)
        self.posterior_alpha_ = alpha_s
        self.posterior_delta_ = delta_s
        self.alpha_ = alpha_s.mean(axis=0)
        self.delta_ = delta_s.mean(axis=0)
        self.theta_matrix_ = self.alpha_[:, None] + self.delta_
        self.theta_ = self.alpha_.copy()
        self.b_ = idata.posterior["b"].values.reshape(-1, I).mean(axis=0)
        self.a_ = idata.posterior["a"].values.reshape(-1, I).mean(axis=0)
        return self


def aggregate_correct_baseline(
    responses: np.ndarray,
    subtype: np.ndarray,
    C: int = NUM_CATEGORIES,
) -> tuple[np.ndarray, np.ndarray]:
    """Naive baseline: overall accuracy and per-subtype accuracy.

    Returns:
        overall: shape (M,) -- mean correctness per model
        per_subtype: shape (M, C) -- mean correctness per (model, subtype)
    """
    responses = np.asarray(responses)
    subtype = np.asarray(subtype)
    M, I = responses.shape
    overall = responses.mean(axis=1)
    per_subtype = np.zeros((M, C), dtype=float)
    for c in range(C):
        mask = subtype == c
        if mask.any():
            per_subtype[:, c] = responses[:, mask].mean(axis=1)
        else:
            per_subtype[:, c] = np.nan
    return overall, per_subtype
