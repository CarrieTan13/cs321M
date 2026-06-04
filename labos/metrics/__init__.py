"""Evaluation metrics.

Sub-modules:
    rank         -- Spearman, Kendall, top-k, per-category Kendall, comparisons-to-target
    calibration  -- 95% CI coverage and expected calibration error
    stability    -- split-half stability
    recovery     -- ability-profile L1/L2 error
    tradeoff     -- trade-off detection rate
"""

from labos.metrics.rank import (
    comparisons_to_target,
    kendall_tau,
    per_category_kendall,
    spearman_rho,
    top_k_recovery,
)
from labos.metrics.calibration import (
    ci_coverage,
    ci_width,
    expected_calibration_error,
)
from labos.metrics.stability import split_half_stability
from labos.metrics.recovery import ability_profile_error
from labos.metrics.tradeoff import (
    correctly_orders_categories,
    tradeoff_detection_rate,
)

__all__ = [
    "comparisons_to_target",
    "kendall_tau",
    "per_category_kendall",
    "spearman_rho",
    "top_k_recovery",
    "ci_coverage",
    "ci_width",
    "expected_calibration_error",
    "split_half_stability",
    "ability_profile_error",
    "correctly_orders_categories",
    "tradeoff_detection_rate",
]
