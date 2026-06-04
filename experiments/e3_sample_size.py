"""E3: Sample-size planning -- empirical SE of recall and FPR vs N.

For each cell of (n_single_per_subtype, n_clean) we (a) fix the ground-truth
ability roster and the item-parameter bank once, (b) draw R independent
response realisations from the SDT-IRT generative process, and (c) report
the standard deviation across responses of per-subtype recall and clean FPR.

Holding bank fixed isolates response noise from item-sample noise, which is
the right experiment for "how big should we make N to get a target SE on
recall_c?". Practitioners care about the combined SE in deployment but the
N-scaling story is cleanest in the response-only regime.

Output: results/e3_sample_size.csv with columns
    n_clean, n_single_per_subtype, recall_se, fpr_se, replications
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
    sample_multidim_abilities, sample_sdt_item_bank,
    sample_sdt_benchmark_responses, confusion_counts,
)
from labos.simulation.benchmark import SDTItemBank
from experiments.common import save_results, derive_seed


def _build_truth(M: int, master_seed: int):
    rng = np.random.default_rng(derive_seed(master_seed, 1))
    truth = sample_multidim_abilities(K=M, sigma_alpha=1.0, sigma_delta=0.4, rng=rng)
    theta_crit = rng.normal(0.0, 0.6, size=M); theta_crit -= theta_crit.mean()
    cascade = np.zeros(M)
    return truth.theta, theta_crit, cascade


def _build_full_bank(n_clean_max: int, n_single_max: int, n_multi: int,
                      master_seed: int) -> SDTItemBank:
    rng = np.random.default_rng(derive_seed(master_seed, 2))
    return sample_sdt_item_bank(
        n_clean=n_clean_max, n_single_per_subtype=n_single_max,
        n_multi=n_multi, rng=rng,
    )


def _subset_bank(bank: SDTItemBank, n_clean: int, n_single_per_subtype: int,
                 n_multi_keep: int) -> SDTItemBank:
    """Return a sub-bank with `n_clean` clean items, `n_single_per_subtype`
    items per subtype in B, and `n_multi_keep` multi-error items."""
    C = bank.C
    # Determine masks by ordered position: A, B (grouped by subtype), C.
    A_end = bank.n_clean
    B_per_subtype_max = bank.n_single // C
    C_start = A_end + bank.n_single
    keep = []
    keep.extend(range(n_clean))                                  # A
    for c in range(C):
        start = A_end + c * B_per_subtype_max
        keep.extend(range(start, start + n_single_per_subtype))  # B
    keep.extend(range(C_start, C_start + n_multi_keep))          # C
    keep = np.array(keep, dtype=int)
    return SDTItemBank(
        error_set=bank.error_set[keep],
        b_c=bank.b_c, a_c=bank.a_c, b_neg=bank.b_neg,
    )


def run_experiment(
    n_clean_grid: tuple[int, ...] = (40, 80, 160, 320),
    n_single_grid: tuple[int, ...] = (10, 20, 40, 80),
    n_multi: int = 30,
    M: int = 6,
    R: int = 30,
    master_seed: int = MASTER_SEED,
) -> pd.DataFrame:
    truth_theta, theta_crit, cascade = _build_truth(M, master_seed)
    n_clean_max = max(n_clean_grid)
    n_single_max = max(n_single_grid)
    full_bank = _build_full_bank(n_clean_max, n_single_max, n_multi, master_seed)

    rows = []
    for nc in n_clean_grid:
        for ns in n_single_grid:
            bank = _subset_bank(full_bank, nc, ns, n_multi)
            recalls = []
            fprs = []
            for r in range(R):
                rng_r = np.random.default_rng(derive_seed(master_seed, nc, ns, r))
                flags = sample_sdt_benchmark_responses(
                    truth_theta, theta_crit, cascade, bank, rng=rng_r,
                )
                cc = confusion_counts(flags, bank)
                recalls.append(np.nanmean(cc["recall_c"], axis=1))
                fprs.append(np.nanmean(cc["fpr_c_clean"], axis=1))
            recalls = np.stack(recalls)
            fprs = np.stack(fprs)
            rows.append(dict(
                n_clean=nc, n_single_per_subtype=ns, n_multi=n_multi,
                replications=R,
                recall_se=float(recalls.std(axis=0).mean()),
                fpr_se=float(fprs.std(axis=0).mean()),
            ))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--quickstart", action="store_true")
    args = p.parse_args()
    t0 = time.time()
    if args.quickstart:
        df = run_experiment(R=20)
        save_results(df, "e3_sample_size_quickstart")
    else:
        df = run_experiment(R=80)
        save_results(df, "e3_sample_size")
    pivot_r = df.pivot(index="n_single_per_subtype", columns="n_clean", values="recall_se").round(3)
    pivot_f = df.pivot(index="n_single_per_subtype", columns="n_clean", values="fpr_se").round(3)
    print(f"elapsed {time.time()-t0:.1f}s")
    print("recall SE (per-VLM mean, response-noise only):")
    print(pivot_r)
    print("\nFPR SE (clean items only):")
    print(pivot_f)
