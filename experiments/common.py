"""Shared utilities for experiment drivers.

A single experiment "cell" is a particular combination of (K, sigma_theta,
epsilon, N, estimator, policy, seed); each cell produces one row of metrics.
The helpers here standardise how cells are run and how outputs are saved.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterable
import warnings
import sys
import os
import logging
import time

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


@contextmanager
def quiet():
    """Silence PyMC / numpy / Python warnings inside a `with quiet():` block."""
    warnings.filterwarnings("ignore")
    logging.getLogger("pymc").setLevel(logging.ERROR)
    logging.getLogger("pytensor").setLevel(logging.ERROR)
    old_stderr = sys.stderr
    sys.stderr = open(os.devnull, "w")
    try:
        yield
    finally:
        sys.stderr.close()
        sys.stderr = old_stderr


def save_results(df: pd.DataFrame, name: str) -> Path:
    """Write a results DataFrame to results/<name>.csv and return the path."""
    out = RESULTS_DIR / f"{name}.csv"
    df.to_csv(out, index=False)
    return out


def timestamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def derive_seed(master_seed: int, *parts: int) -> int:
    """Derive a deterministic child seed from `master_seed` and integer parts."""
    h = master_seed & 0xFFFFFFFF
    for p in parts:
        h = (h * 1_000_003 + int(p)) & 0xFFFFFFFF
    return int(h)
