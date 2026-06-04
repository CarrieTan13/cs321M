"""E1: F1 prevalence sensitivity.

Shows that F1 = 2*pi*R / (pi*(R+1) + (1-pi)*F) varies dramatically with the
positive prevalence pi at fixed (recall R, FPR F). Three VLMs with different
(R, F) profiles are evaluated across pi in [0.01, 0.99]; F1 is computed in
closed form.

Design implication: the F1 number you report depends on the benchmark's
prevalence, not just the model. Always report F1 anchored to the deployment
prevalence -- the SDT-IRT lets you re-evaluate F1 at any pi without
recollecting data.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.common import save_results

VLM_PROFILES = {
    "high-recall-loose":  dict(recall=0.90, fpr=0.30),
    "balanced":           dict(recall=0.75, fpr=0.10),
    "high-precision-tight": dict(recall=0.50, fpr=0.02),
}


def f1_at_prevalence(recall: float, fpr: float, pi: float) -> float:
    num = 2 * pi * recall
    den = pi * (recall + 1) + (1 - pi) * fpr
    return num / max(den, 1e-12)


def run_experiment(pi_grid: np.ndarray | None = None) -> pd.DataFrame:
    if pi_grid is None:
        pi_grid = np.concatenate([
            np.array([0.01, 0.02, 0.05]),
            np.linspace(0.10, 0.90, 17),
            np.array([0.95, 0.98, 0.99]),
        ])
    rows = []
    for name, prof in VLM_PROFILES.items():
        for pi in pi_grid:
            rows.append(dict(
                vlm=name,
                recall=prof["recall"],
                fpr=prof["fpr"],
                prevalence=float(pi),
                f1=f1_at_prevalence(prof["recall"], prof["fpr"], float(pi)),
            ))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--quickstart", action="store_true")
    args = p.parse_args()
    t0 = time.time()
    df = run_experiment()
    name = "e1_f1_prevalence_quickstart" if args.quickstart else "e1_f1_prevalence"
    save_results(df, name)
    print(f"elapsed {time.time()-t0:.1f}s")
    pivot = df.pivot(index="prevalence", columns="vlm", values="f1").round(3)
    print(pivot.iloc[::3])
