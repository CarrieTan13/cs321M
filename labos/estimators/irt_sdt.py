"""Signal-Detection-Theory IRT for error-detection benchmarks (v2).

Likelihood:

    P(flag c | c in Y)
        = sigma( a_c (theta_det[m, c] - b_c) - theta_crit[m] )
    P(flag c | c not in Y, Y = empty)
        = sigma( - theta_crit[m] - b_neg[c] )
    P(flag c | c not in Y, Y != empty)
        = sigma( - theta_crit[m] - b_neg[c] + Delta[m] )

with conditional independence across subtypes given the latent parameters.

Hierarchical structure on detection ability (same alpha + delta as before):

    alpha[m]            ~ N(0, tau_alpha**2)         sum-to-zero
    sigma_c[c]          ~ Half-Normal
    delta[m, c]         ~ N(0, sigma_c[c]**2)        sum-to-zero per c
    theta_det[m, c]     = alpha[m] + delta[m, c]

Per-VLM scalar criterion + cascade shift:

    theta_crit[m]       ~ N(0, tau_crit**2)          sum-to-zero
    Delta[m]            ~ N(0, tau_delta**2)         sum-to-zero

Per-subtype item parameters (positives and negatives, both subtype-tied):

    log a_c[c]          ~ N(0, sigma_a_log**2)
    b_c[c]              ~ N(0, sigma_b_c**2)         positive intercept
    b_neg[c]            ~ N(0, sigma_b_neg**2)       negative intercept

Identifiability: sum-to-zero on alpha, delta-per-c, theta_crit, Delta
(jointly with the item parameters absorbing the global level).

Fit input is a flag tensor of shape (M, I, C) and a SDTItemBank with
error_set of shape (I, C). Multi-error items contribute multiple per-subtype
observations under the conditional-independence assumption.
"""

from __future__ import annotations

import numpy as np

from labos import NUM_CATEGORIES
from labos.simulation.benchmark import SDTItemBank


class SDTIRT:
    """v2 SDT-IRT estimator with per-subtype b_neg and per-VLM cascade Delta."""

    name = "SDT-IRT"

    def __init__(
        self,
        C: int = NUM_CATEGORIES,
        tau_alpha: float = 1.0,
        prior_sigma_delta: float = 0.5,
        tau_crit: float = 1.0,
        tau_delta_cascade: float = 1.0,
        sigma_b_c: float = 1.0,
        sigma_b_neg: float = 1.0,
        sigma_a_log: float = 0.5,
        draws: int = 500,
        tune: int = 500,
        chains: int = 2,
        target_accept: float = 0.9,
        progressbar: bool = False,
    ) -> None:
        self.C = int(C)
        self.tau_alpha = float(tau_alpha)
        self.prior_sigma_delta = float(prior_sigma_delta)
        self.tau_crit = float(tau_crit)
        self.tau_delta_cascade = float(tau_delta_cascade)
        self.sigma_b_c = float(sigma_b_c)
        self.sigma_b_neg = float(sigma_b_neg)
        self.sigma_a_log = float(sigma_a_log)
        self.draws = int(draws)
        self.tune = int(tune)
        self.chains = int(chains)
        self.target_accept = float(target_accept)
        self.progressbar = bool(progressbar)
        # Fit outputs (posterior means)
        self.M_: int | None = None
        self.alpha_: np.ndarray | None = None       # (M,)
        self.delta_: np.ndarray | None = None       # (M, C)
        self.theta_det_: np.ndarray | None = None   # (M, C)
        self.theta_crit_: np.ndarray | None = None  # (M,)
        self.cascade_: np.ndarray | None = None     # (M,)
        self.a_c_: np.ndarray | None = None
        self.b_c_: np.ndarray | None = None
        self.b_neg_: np.ndarray | None = None
        # Posterior samples
        self.posterior_: dict[str, np.ndarray] | None = None

    def fit(
        self,
        flags: np.ndarray,
        item_bank: SDTItemBank,
        rng: np.random.Generator | None = None,
        fit_mode: str = "M3",
        compute_log_likelihood: bool = False,
    ) -> "SDTIRT":
        """Fit the SDT-IRT on a flag tensor.

        Args:
            flags: shape (M, I, C), binary VLM flag decisions.
            item_bank: SDTItemBank with `error_set` of shape (I, C).
            fit_mode: which model variant to fit.
                'M1' -- accuracy-based 2PL IRT (no criterion, no cascade).
                       Outcome is "is the flag correct?" (matches ground truth).
                'M2' -- SDT-IRT with criterion but no cascade (cascade fixed at 0).
                'M3' -- full SDT-IRT (default; both criterion and cascade free).
            compute_log_likelihood: if True, store per-observation log-likelihood
                in the posterior trace so that arviz.waic() can be called.
        """
        import pymc as pm

        if fit_mode not in ("M1", "M2", "M3"):
            raise ValueError(f"unknown fit_mode {fit_mode!r}; expected M1/M2/M3")
        self.fit_mode = fit_mode

        flags = np.asarray(flags, dtype=np.int32)
        M, I, C = flags.shape
        self.M_ = M
        if item_bank.C != C:
            raise ValueError("item_bank.C must match flags.shape[2]")
        if item_bank.I != I:
            raise ValueError("item_bank.I must match flags.shape[1]")
        eset = item_bank.error_set.astype(np.int8)
        has_any = (eset.sum(axis=1) > 0).astype(np.int8)
        other_neg = ((1 - eset) * has_any[:, None]).astype(np.int8)  # (I, C)
        seed = int(rng.integers(0, 2**31 - 1)) if rng is not None else 0

        # For M1, the outcome is "did the model get this cell right?"
        # I.e., flag == eset entry. This collapses the four-cell structure
        # into a single accuracy outcome per (model, item, subtype) cell.
        if fit_mode == "M1":
            correct = (flags == eset[None, :, :]).astype(np.int32)

        with pm.Model() as model:
            # --- shared structure (all three variants use the same detection
            # ability decomposition; differences are in the likelihood) ---
            alpha = pm.ZeroSumNormal("alpha", sigma=self.tau_alpha, shape=M)
            sigma_c = pm.HalfNormal("sigma_c", sigma=self.prior_sigma_delta, shape=C)
            delta_cm = pm.ZeroSumNormal(
                "delta_cm",
                sigma=sigma_c[:, None],
                shape=(C, M),
                n_zerosum_axes=1,
            )
            delta = pm.Deterministic("delta", delta_cm.T)
            theta_det = pm.Deterministic("theta_det", alpha[:, None] + delta)

            log_a_c = pm.Normal("log_a_c", mu=0.0, sigma=self.sigma_a_log, shape=C)
            a_c = pm.Deterministic("a_c", pm.math.exp(log_a_c))
            b_c = pm.Normal("b_c", mu=0.0, sigma=self.sigma_b_c, shape=C)

            if fit_mode == "M1":
                # Accuracy-based 2PL: P(correct) = sigma(a_c (theta_det - b_c))
                # Same for positive and negative cells -- no criterion concept.
                # We still need 'theta_crit' and 'cascade' as fixed-at-zero
                # Deterministics so the posterior dict downstream is consistent.
                theta_crit = pm.Deterministic("theta_crit", pm.math.zeros(M))
                cascade = pm.Deterministic("cascade", pm.math.zeros(M))
                b_neg = pm.Deterministic("b_neg", pm.math.zeros(C))
                logits = (
                    a_c[None, None, :]
                    * (theta_det[:, None, :] - b_c[None, None, :])
                )
                # broadcast logits to (M, I, C)
                logits = logits + 0 * eset[None, :, :]
                pm.Bernoulli("y", logit_p=logits, observed=correct)

            else:
                # M2 and M3 both use the SDT four-cell structure on the FLAG
                # outcome. The only difference is whether cascade is free.
                theta_crit = pm.ZeroSumNormal("theta_crit", sigma=self.tau_crit, shape=M)
                if fit_mode == "M3":
                    cascade = pm.ZeroSumNormal(
                        "cascade", sigma=self.tau_delta_cascade, shape=M,
                    )
                else:  # M2: fix cascade at zero
                    cascade = pm.Deterministic("cascade", pm.math.zeros(M))
                b_neg = pm.Normal("b_neg", mu=0.0, sigma=self.sigma_b_neg, shape=C)

                pos = (
                    a_c[None, None, :]
                    * (theta_det[:, None, :] - b_c[None, None, :])
                    - theta_crit[:, None, None]
                )
                neg_clean = -theta_crit[:, None, None] - b_neg[None, None, :]
                neg_other = neg_clean + cascade[:, None, None]

                eset_t = eset[None, :, :]
                other_neg_t = other_neg[None, :, :]
                logits = (
                    eset_t * pos
                    + (1 - eset_t) * (other_neg_t * neg_other + (1 - other_neg_t) * neg_clean)
                )
                pm.Bernoulli("y", logit_p=logits, observed=flags)

            idata = pm.sample(
                draws=self.draws,
                tune=self.tune,
                chains=self.chains,
                target_accept=self.target_accept,
                random_seed=seed,
                progressbar=self.progressbar,
                compute_convergence_checks=False,
                idata_kwargs={"log_likelihood": compute_log_likelihood},
            )

        post = idata.posterior
        self.posterior_ = {
            "alpha": post["alpha"].values.reshape(-1, M),
            "delta": post["delta"].values.reshape(-1, M, C),
            "theta_crit": post["theta_crit"].values.reshape(-1, M),
            "cascade": post["cascade"].values.reshape(-1, M),
            "a_c": post["a_c"].values.reshape(-1, C),
            "b_c": post["b_c"].values.reshape(-1, C),
            "b_neg": post["b_neg"].values.reshape(-1, C),
        }
        self.alpha_ = self.posterior_["alpha"].mean(axis=0)
        self.delta_ = self.posterior_["delta"].mean(axis=0)
        self.theta_det_ = self.alpha_[:, None] + self.delta_
        self.theta_crit_ = self.posterior_["theta_crit"].mean(axis=0)
        self.cascade_ = self.posterior_["cascade"].mean(axis=0)
        self.a_c_ = self.posterior_["a_c"].mean(axis=0)
        self.b_c_ = self.posterior_["b_c"].mean(axis=0)
        self.b_neg_ = self.posterior_["b_neg"].mean(axis=0)
        return self

    # ---------- derived posterior quantities ----------

    def per_subtype_recall(self) -> np.ndarray:
        """E[ recall_{m,c} ] under the fitted posterior (shape M x C)."""
        if self.posterior_ is None:
            raise RuntimeError("not fit yet")
        # Compute pointwise from posterior samples for proper variance.
        a = self.posterior_["a_c"][:, None, :]                                  # (S, 1, C)
        b = self.posterior_["b_c"][:, None, :]                                  # (S, 1, C)
        td = (self.posterior_["alpha"][:, :, None]
              + self.posterior_["delta"])                                       # (S, M, C)
        crit = self.posterior_["theta_crit"][:, :, None]                        # (S, M, 1)
        logits = a * (td - b) - crit
        p = 1.0 / (1.0 + np.exp(-logits))                                       # (S, M, C)
        return p.mean(axis=0)

    def per_subtype_fpr(self, kind: str = "clean") -> np.ndarray:
        """E[ FPR_{m,c} ] under the fitted posterior.

        kind = 'clean' uses cell 3 (no other errors present).
        kind = 'other' uses cell 4 (other errors present, cascade applies).
        """
        if self.posterior_ is None:
            raise RuntimeError("not fit yet")
        crit = self.posterior_["theta_crit"][:, :, None]              # (S, M, 1)
        b_neg = self.posterior_["b_neg"][:, None, :]                  # (S, 1, C)
        if kind == "clean":
            logits = -crit - b_neg
        elif kind == "other":
            cascade = self.posterior_["cascade"][:, :, None]
            logits = -crit - b_neg + cascade
        else:
            raise ValueError(f"unknown kind {kind!r}")
        p = 1.0 / (1.0 + np.exp(-logits))
        return p.mean(axis=0)

    def f1_per_subtype(
        self,
        prevalence_c: np.ndarray | None = None,
        kind: str = "clean",
    ) -> np.ndarray:
        """Posterior-mean F1 per (VLM, subtype) at chosen prevalence.

        prevalence_c defaults to uniform 1/C. `kind` selects which FPR to use
        ('clean' = deployment-grade FPR; 'other' = cascade-affected).
        """
        if prevalence_c is None:
            prevalence_c = np.full(self.C, 1.0 / self.C)
        R = self.per_subtype_recall()                                # (M, C)
        F = self.per_subtype_fpr(kind=kind)                          # (M, C)
        pi = prevalence_c[None, :]
        num = 2.0 * pi * R
        den = pi * (R + 1.0) + (1.0 - pi) * F
        return num / np.maximum(den, 1e-12)

    def counterfactual_recall_at_fpr(
        self,
        target_fpr: float,
        which_b_neg: str = "mean",
    ) -> np.ndarray:
        """What would the per-(VLM, subtype) recall be at a fixed clean FPR target?

        For each VLM, find the criterion shift `theta_crit*` that would make
        the *clean* per-subtype FPR equal to `target_fpr` averaged across
        subtypes. Then apply that criterion to the recall function.

        which_b_neg = 'mean' uses the mean per-subtype b_neg as the reference;
        'per_subtype' inverts subtype-by-subtype.
        """
        if not 0.0 < target_fpr < 1.0:
            raise ValueError(f"target_fpr must be in (0, 1)")
        if self.posterior_ is None:
            raise RuntimeError("not fit yet")
        # Solve sigma(-crit* - b_neg) = target_fpr
        target_logit = np.log(target_fpr / (1.0 - target_fpr))
        if which_b_neg == "mean":
            b_ref = self.b_neg_.mean()
            crit_star = -target_logit - b_ref            # scalar
            crit_star = np.full(self.M_, crit_star)
        elif which_b_neg == "per_subtype":
            # one criterion per VLM but evaluated separately per subtype
            crit_star = -target_logit - self.b_neg_
            crit_star = np.broadcast_to(crit_star, (self.M_, self.C))
        else:
            raise ValueError(which_b_neg)
        # recall at theta_crit = crit_star
        if which_b_neg == "mean":
            logits = (
                self.a_c_[None, :] * (self.theta_det_ - self.b_c_[None, :])
                - crit_star[:, None]
            )
        else:
            logits = (
                self.a_c_[None, :] * (self.theta_det_ - self.b_c_[None, :])
                - crit_star
            )
        return 1.0 / (1.0 + np.exp(-logits))

    def pointwise_log_likelihood(self, flags: np.ndarray, item_bank) -> np.ndarray:
        """Compute log p(y_{m,i,c} | posterior draw) at each posterior sample.

        Returns array of shape (S, M*I*C) where S is the number of posterior
        samples. Used downstream for WAIC computation: log_pred_density and
        effective parameters both fall out of the per-observation log-lik.

        The reconstructed likelihood matches the fit_mode used during fit().
        """
        if self.posterior_ is None:
            raise RuntimeError("not fit yet")
        eset = np.asarray(item_bank.error_set).astype(bool)
        has_any = eset.any(axis=1)
        other_neg = (~eset) & has_any[:, None]
        M, I, C = flags.shape

        a_c = self.posterior_["a_c"]                                  # (S, C)
        b_c = self.posterior_["b_c"]                                  # (S, C)
        td = (self.posterior_["alpha"][:, :, None]
              + self.posterior_["delta"])                             # (S, M, C)
        S = td.shape[0]
        b_neg = self.posterior_.get("b_neg")
        if b_neg is None:
            b_neg = np.zeros((S, C))
        crit = self.posterior_["theta_crit"]                          # (S, M)
        casc = self.posterior_["cascade"]                             # (S, M)

        # Build per-cell logit tensor of shape (S, M, I, C).
        # Memory: S=400, M=8, I=700, C=14 -> ~31M floats -> ~250MB. Acceptable.
        flags_f = flags.astype(np.float32)[None, :, :, :]   # (1, M, I, C)
        eset_f = eset[None, None, :, :].astype(np.float32)  # (1, 1, I, C)
        other_neg_f = other_neg[None, None, :, :].astype(np.float32)

        # Positive cell logit:  a_c (theta - b_c) - theta_crit
        pos_logit = (
            a_c[:, None, None, :] * (td[:, :, None, :] - b_c[:, None, None, :])
            - crit[:, :, None, None]
        )
        # Negative-clean cell logit:  -theta_crit - b_neg
        neg_clean_logit = -crit[:, :, None, None] - b_neg[:, None, None, :]
        # Negative-other cell logit:  + cascade
        neg_other_logit = neg_clean_logit + casc[:, :, None, None]

        # Mix according to cell type
        logit_neg = (
            other_neg_f * neg_other_logit
            + (1 - other_neg_f) * neg_clean_logit
        )
        logit = eset_f * pos_logit + (1 - eset_f) * logit_neg

        # log p(y) = y * log_sigmoid(logit) + (1 - y) * log_sigmoid(-logit)
        # Numerically stable via logaddexp
        log_p_one = -np.logaddexp(0.0, -logit)
        log_p_zero = -np.logaddexp(0.0, logit)
        ll = flags_f * log_p_one + (1 - flags_f) * log_p_zero  # (S, M, I, C)
        return ll.reshape(S, M * I * C)

    def credible_interval(self, name: str, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
        """Return central credible interval for a named posterior quantity.

        Supported names: alpha, delta, theta_crit, cascade, a_c, b_c, b_neg.
        """
        if self.posterior_ is None:
            raise RuntimeError("not fit yet")
        if name not in self.posterior_:
            raise ValueError(f"unknown posterior name {name!r}")
        samples = self.posterior_[name]
        lo = (1 - level) / 2 * 100
        hi = (1 + level) / 2 * 100
        return (
            np.percentile(samples, lo, axis=0),
            np.percentile(samples, hi, axis=0),
        )
