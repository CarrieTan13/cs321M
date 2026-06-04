"""Experiment 5 (Section 5.5 of the report): the benchmark coda.

What we show
============

The error-detection benchmark naturally has TWO latent dimensions per VLM:
detection ability theta^det (per error subtype) and decision criterion
theta^crit (scalar per VLM, controls overall propensity to flag). The
scalar F1 score collapses these onto one axis and confounds them: two VLMs
with very different operational profiles can have identical F1. The SDT-IRT
recovers the two axes from binary flag data alone, exposes F1 as a
prevalence-dependent derived quantity, and supports a clean counterfactual
headline of "recall at a fixed FPR".

We demonstrate this with three deliberately-constructed VLM archetypes that
share the same macro-F1 at 50/50 prevalence but sit at very different
(detection, criterion) points:

    eagle-trigger : high detection, low criterion  -> high recall AND high FPR
    eyeshut-cool  : low detection, high criterion  -> low recall AND low FPR
    balanced      : moderate detection, moderate criterion -> moderate both

For each archetype we fit the SDT-IRT to simulated VLM responses on a
balanced benchmark and report (recall_c, FPR, recall@5% FPR, posterior F1)
together with credible intervals. The key qualitative finding: macro-F1
ranks the three archetypes almost identically, while recall@5% FPR ranks
them by their true detection ability.

Design implication: budget for a benchmark with both positives (~30-50 per
subtype) and negatives (~100), report per-subtype recall and FPR as a
two-axis Pareto, report counterfactual recall@5% FPR as the headline, and
report F1 only as a secondary aggregate clearly tied to a stated prevalence.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labos import MASTER_SEED, NUM_CATEGORIES
from labos.simulation import (
    sample_sdt_item_bank, sample_sdt_benchmark_responses,
    confusion_counts, f1_per_subtype, macro_f1,
)
from labos.simulation.skills import MultidimAbilities
from labos.estimators.irt_sdt import SDTIRT
from experiments.common import quiet, save_results, derive_seed


# Four archetypes spanning the (detection ability x criterion) plane.
# Within each detection-ability level we pair a CAUTIOUS variant (high
# criterion -> low FPR, low recall) with an AGGRESSIVE variant (low
# criterion -> high FPR, high recall). F1 spreads the four apart based on
# the *criterion* choice, even though the within-pair members share the
# same underlying detection ability. recall@5% FPR (counterfactual) is the
# quantity that correctly equates the within-pair members.
ARCHETYPES = [
    dict(name="eagle-cautious",  alpha_det=+1.0, crit=+1.0),
    dict(name="eagle-aggressive", alpha_det=+1.0, crit=-1.0),
    dict(name="weak-cautious",   alpha_det=-1.0, crit=+1.0),
    dict(name="weak-aggressive", alpha_det=-1.0, crit=-1.0),
]


def _build_archetype_abilities(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return (theta_det matrix shape (M, C), theta_crit vector shape (M,))."""
    M = len(ARCHETYPES)
    C = NUM_CATEGORIES
    alpha = np.array([a["alpha_det"] for a in ARCHETYPES])
    alpha = alpha - alpha.mean()  # sum-to-zero for identifiability
    # Per-subtype deviations are small and shared across archetypes so the
    # category profile is roughly equal -- the story is criterion, not
    # category-trade-off.
    delta = rng.normal(0.0, 0.1, size=(M, C))
    delta = delta - delta.mean(axis=0, keepdims=True)
    theta_det = alpha[:, None] + delta
    theta_crit = np.array([a["crit"] for a in ARCHETYPES])
    theta_crit = theta_crit - theta_crit.mean()
    return theta_det, theta_crit


def run_experiment(
    n_per_subtype: int = 40,
    n_negative: int = 120,
    R: int = 6,
    draws: int = 300,
    tune: int = 300,
    chains: int = 2,
    master_seed: int = MASTER_SEED,
) -> pd.DataFrame:
    """Run R replications of the three-archetype demonstration.

    Returns a long-format dataframe with one row per (replication, VLM).
    """
    rows = []
    for r in range(R):
        seed = derive_seed(master_seed, r)
        rng = np.random.default_rng(seed)

        theta_det, theta_crit = _build_archetype_abilities(rng)
        bank = sample_sdt_item_bank(
            n_per_subtype=n_per_subtype, n_negative=n_negative, rng=rng,
        )
        resp = sample_sdt_benchmark_responses(theta_det, theta_crit, bank, rng=rng)

        # Empirical metrics
        cc = confusion_counts(resp, bank)
        emp_macro_f1 = macro_f1(resp, bank)
        emp_macro_recall = cc["macro_recall"]
        emp_fpr = cc["fpr"]

        # SDT-IRT fit
        with quiet():
            est = SDTIRT(draws=draws, tune=tune, chains=chains, progressbar=False)
            est.fit(resp, bank, rng=rng)
        recall_at_5 = est.counterfactual_recall_at_fpr(0.05).mean(axis=1)
        recall_at_native = est.per_subtype_recall().mean(axis=1)

        for m, arch in enumerate(ARCHETYPES):
            rows.append(dict(
                rep=r, vlm=arch["name"],
                true_alpha_det=theta_det[m].mean(),
                true_crit=float(theta_crit[m]),
                est_alpha=float(est.alpha_[m]),
                est_crit=float(est.theta_crit_[m]),
                emp_macro_recall=float(emp_macro_recall[m]),
                emp_fpr=float(emp_fpr[m]),
                emp_macro_f1=float(emp_macro_f1[m]),
                model_recall_native=float(recall_at_native[m]),
                model_recall_at_5fpr=float(recall_at_5[m]),
            ))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--quickstart", action="store_true")
    p.add_argument("--R", type=int, default=6)
    args = p.parse_args()
    t0 = time.time()
    if args.quickstart:
        df = run_experiment(n_per_subtype=25, n_negative=80, R=3,
                            draws=200, tune=200, chains=2)
        save_results(df, "e5_benchmark_irt_quickstart")
    else:
        df = run_experiment(R=args.R)
        save_results(df, "e5_benchmark_irt")
    print(f"elapsed {time.time()-t0:.1f}s")
    summary = df.groupby("vlm").agg(
        macro_f1=("emp_macro_f1", "mean"),
        macro_recall=("emp_macro_recall", "mean"),
        fpr=("emp_fpr", "mean"),
        recall_at_5fpr=("model_recall_at_5fpr", "mean"),
    ).round(3)
    print(summary)
