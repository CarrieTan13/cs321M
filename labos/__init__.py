"""LabOS — aggregation in AI lab automation evaluation.

Simulation-based pre-deployment study of hierarchical multidimensional
measurement for biomedical lab automation models. See README for an overview.

All randomness in experiments is derived from MASTER_SEED, so a fresh checkout
should reproduce every figure and table in the manuscript.
"""

MASTER_SEED: int = 20260523

# AutoBio biological-primitive categories (Lan et al. 2025) used as the
# C = 6 step-category dimensions throughout the Arena experiments.
CATEGORIES: tuple[str, ...] = (
    "transfer",
    "combination",
    "measurement",
    "conditioning",
    "preservation",
    "separation",
)
NUM_CATEGORIES: int = len(CATEGORIES)

# Tier names, ordered easy -> hard. Discriminations are tied within tier in the
# BT-IRT model: a_easy < a_medium < a_hard expected after fit.
TIERS: tuple[str, ...] = ("easy", "medium", "hard")
NUM_TIERS: int = len(TIERS)

__all__ = ["MASTER_SEED", "CATEGORIES", "NUM_CATEGORIES", "TIERS", "NUM_TIERS"]
