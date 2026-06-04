"""Parameter-recovery metrics: ability-profile L1 error and L2 error."""

from __future__ import annotations

import numpy as np


def ability_profile_error(
    truth_matrix: np.ndarray,
    estimate_matrix: np.ndarray,
    ord: str = "l1",
) -> float:
    """Mean absolute deviation between true and estimated ability matrices.

    For BT-IRT we compare (K, C) matrices; for scalar BT we can pass (K,)
    vectors. Sum-to-zero recentering is applied first so estimators differing
    only in their gauge constant are not penalised.
    """
    if truth_matrix.shape != estimate_matrix.shape:
        raise ValueError("shape mismatch")
    truth = truth_matrix - truth_matrix.mean()
    est = estimate_matrix - estimate_matrix.mean()
    diff = truth - est
    if ord == "l1":
        return float(np.abs(diff).mean())
    elif ord == "l2":
        return float(np.sqrt((diff ** 2).mean()))
    else:
        raise ValueError(f"unknown ord {ord!r}; expected 'l1' or 'l2'")
