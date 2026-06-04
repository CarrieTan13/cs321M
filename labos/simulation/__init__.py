"""Synthetic data generators for the LabOS benchmark-only pre-deployment study.

Active sub-modules:
    skills        -- sample latent ability vectors (hierarchical alpha + delta)
    judges        -- logistic-temperature noise utilities
    benchmark     -- error-detection benchmark generators (SDT-IRT DGP and 2PL DGP)

Archived (v1, arena): whole_protocol, stepwise. See the file headers in those
modules for the full v1 source pointer.
"""

from labos.simulation.skills import (
    MultidimAbilities,
    ScalarAbilities,
    sample_abilities,
    sample_multidim_abilities,
    sample_tradeoff_pair,
)
from labos.simulation.judges import logistic_judge_prob, judge_pairwise
from labos.simulation.benchmark import (
    BenchmarkItemBank,
    SDTItemBank,
    sample_benchmark_responses,
    sample_item_bank,
    sample_sdt_item_bank,
    sample_sdt_benchmark_responses,
    confusion_counts,
    f1_per_subtype,
    macro_f1,
    total_error_metrics,
    type_identification_table,
)

__all__ = [
    "MultidimAbilities",
    "ScalarAbilities",
    "sample_abilities",
    "sample_multidim_abilities",
    "sample_tradeoff_pair",
    "logistic_judge_prob",
    "judge_pairwise",
    "BenchmarkItemBank",
    "SDTItemBank",
    "sample_benchmark_responses",
    "sample_item_bank",
    "sample_sdt_item_bank",
    "sample_sdt_benchmark_responses",
    "confusion_counts",
    "f1_per_subtype",
    "macro_f1",
    "total_error_metrics",
    "type_identification_table",
]
