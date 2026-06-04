"""E2: F1 confounds detection ability with criterion; SDT-IRT separates them.

Four VLM archetypes at the corners of (detection x criterion):
    eagle-cautious, eagle-aggressive, weak-cautious, weak-aggressive.

We simulate benchmark responses under the v2 SDT-IRT DGP with multi-error
items, fit the SDT-IRT estimator, and compare:
  * macro-F1 (empirical, at benchmark prevalence)
  * macro-F1 (IRT-derived, at deployment prevalence 0.05)
  * counterfactual recall@5% FPR (SDT-IRT)

The F1 ranking spreads VLMs apart by criterion; recall@5% FPR equates
same-detection VLMs and ranks across detection.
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
from labos.estimators.irt_sdt import SDTIRT
from experiments.common import quiet, save_results, derive_seed

ARCHETYPES = [
    dict(name="eagle-cautious",  alpha_det=+1.0, crit=+1.0),
    dict(name="eagle-aggressive", alpha_det=+1.0, crit=-1.0),
    dict(name="weak-cautious",   alpha_det=-1.0, crit=+1.0),
    dict(name="weak-aggressive", alpha_det=-1.0, crit=-1.0),
]


def _build_abilities(rng):
    M = len(ARCHETYPES)
    C = NUM_CATEGORIES
    alpha = np.array([a["alpha_det"] for a in ARCHETYPES])
    alpha = alpha - alpha.mean()
    delta = rng.normal(0.0, 0.1, size=(M, C))
    delta = delta - delta.mean(axis=0, keepdims=True)
    theta_det = alpha[:, None] + delta
    theta_crit = np.array([a["crit"] for a in ARCHETYPES])
    theta_crit = theta_crit - theta_crit.mean()
    cascade = np.zeros(M)  # archetypes don't cascade
    return theta_det, theta_crit, cascade


def run_experiment(
    n_clean: int = 100,
    n_single_per_subtype: int = 30,
    n_multi: int = 40,
    R: int = 4,
    draws: int = 250,
    tune: int = 250,
    deployment_prevalence: float = 0.05,
    master_seed: int = MASTER_SEED,
) -> pd.DataFrame:
    rows = []
    for r in range(R):
        seed = derive_seed(master_seed, r)
        rng = np.random.default_rng(seed)
        theta_det, theta_crit, cascade = _build_abilities(rng)
        bank = sample_sdt_item_bank(
            n_clean=n_clean, n_single_per_subtype=n_single_per_subtype,
            n_multi=n_multi, rng=rng,
        )
        flags = sample_sdt_benchmark_responses(
            theta_det, theta_crit, cascade, bank, rng=rng,
        )
        emp_macro_f1 = macro_f1(flags, bank)
        cc = confusion_counts(flags, bank)
        emp_recall_c = np.nanmean(cc["recall_c"], axis=1)
        emp_fpr_c = np.nanmean(cc["fpr_c"], axis=1)

        with quiet():
            est = SDTIRT(draws=draws, tune=tune, chains=2, progressbar=False)
            est.fit(flags, bank, rng=rng)
        # IRT-derived F1 at deployment prevalence (uniform per-subtype)
        prev = np.full(NUM_CATEGORIES, deployment_prevalence / NUM_CATEGORIES)
        irt_f1 = est.f1_per_subtype(prevalence_c=prev, kind="clean").mean(axis=1)
        irt_recall_cf = est.counterfactual_recall_at_fpr(0.05).mean(axis=1)

        for m, arch in enumerate(ARCHETYPES):
            rows.append(dict(
                rep=r, vlm=arch["name"],
                true_alpha=float(theta_det[m].mean()),
                true_crit=float(theta_crit[m]),
                est_alpha=float(est.alpha_[m]),
                est_crit=float(est.theta_crit_[m]),
                emp_recall=float(emp_recall_c[m]),
                emp_fpr=float(emp_fpr_c[m]),
                emp_macro_f1=float(emp_macro_f1[m]),
                irt_f1_at_deployment=float(irt_f1[m]),
                irt_recall_at_5fpr=float(irt_recall_cf[m]),
            ))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--quickstart", action="store_true")
    args = p.parse_args()
    t0 = time.time()
    if args.quickstart:
        df = run_experiment(n_clean=60, n_single_per_subtype=20, n_multi=25, R=2, draws=200, tune=200)
        save_results(df, "e2_f1_confound_quickstart")
    else:
        df = run_experiment()
        save_results(df, "e2_f1_confound")
    summary = df.groupby("vlm").agg(
        emp_macro_f1=("emp_macro_f1", "mean"),
        irt_f1_deployment=("irt_f1_at_deployment", "mean"),
        recall_at_5fpr=("irt_recall_at_5fpr", "mean"),
        emp_recall=("emp_recall", "mean"),
        emp_fpr=("emp_fpr", "mean"),
    ).round(3)
    print(f"elapsed {time.time()-t0:.1f}s")
    print(summary)
