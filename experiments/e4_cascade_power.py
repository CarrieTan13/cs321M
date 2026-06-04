"""E4: Power to detect cascade hallucination.

We simulate VLMs with a known cascade shift Delta and ask: at what n_multi
(C-stratum size) can the SDT-IRT reliably distinguish cascade VLMs from
non-cascade VLMs? Operationalised as Kendall's tau between the true cascade
ranking and the IRT-estimated cascade ranking, plus the average posterior
SD of Delta.

Design implication: tells us the minimum C-stratum size for the planned
benchmark to support a cascade-detection diagnostic.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from labos import MASTER_SEED
from labos.simulation import (
    sample_multidim_abilities, sample_sdt_item_bank,
    sample_sdt_benchmark_responses,
)
from labos.estimators.irt_sdt import SDTIRT
from labos.metrics import kendall_tau
from experiments.common import quiet, save_results, derive_seed


def run_one(n_multi: int, M: int, rep: int, draws: int, tune: int, master_seed: int):
    seed = derive_seed(master_seed, n_multi, rep)
    rng = np.random.default_rng(seed)
    truth = sample_multidim_abilities(K=M, sigma_alpha=1.0, sigma_delta=0.4, rng=rng)
    theta_crit = rng.normal(0.0, 0.5, size=M); theta_crit -= theta_crit.mean()
    cascade_true = rng.normal(0.0, 0.8, size=M); cascade_true -= cascade_true.mean()
    bank = sample_sdt_item_bank(
        n_clean=80, n_single_per_subtype=30, n_multi=n_multi, rng=rng,
    )
    flags = sample_sdt_benchmark_responses(truth.theta, theta_crit, cascade_true, bank, rng=rng)
    with quiet():
        est = SDTIRT(draws=draws, tune=tune, chains=2, progressbar=False)
        est.fit(flags, bank, rng=rng)
    cascade_post_sd = est.posterior_["cascade"].std(axis=0).mean()
    return dict(
        n_multi=n_multi, rep=rep,
        cascade_tau=kendall_tau(cascade_true, est.cascade_),
        cascade_post_sd=float(cascade_post_sd),
        cascade_l1_err=float(np.abs(cascade_true - est.cascade_).mean()),
    )


def run_experiment(
    n_multi_grid: tuple[int, ...] = (10, 20, 40, 80),
    M: int = 6,
    R: int = 4,
    draws: int = 250,
    tune: int = 250,
    master_seed: int = MASTER_SEED,
) -> pd.DataFrame:
    rows = []
    for nm in n_multi_grid:
        for r in range(R):
            rows.append(run_one(nm, M, r, draws, tune, master_seed))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--quickstart", action="store_true")
    args = p.parse_args()
    t0 = time.time()
    if args.quickstart:
        df = run_experiment(n_multi_grid=(15, 45), M=4, R=1, draws=120, tune=120)
        save_results(df, "e4_cascade_power_quickstart")
    else:
        df = run_experiment()
        save_results(df, "e4_cascade_power")
    summary = df.groupby("n_multi").agg(
        tau=("cascade_tau", "mean"),
        post_sd=("cascade_post_sd", "mean"),
        l1=("cascade_l1_err", "mean"),
    ).round(3)
    print(f"elapsed {time.time()-t0:.1f}s")
    print(summary)
