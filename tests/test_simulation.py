"""Smoke tests for the simulation layer (benchmark-only v2)."""

from __future__ import annotations

import numpy as np

from labos import MASTER_SEED, NUM_CATEGORIES
from labos.simulation import (
    sample_abilities,
    sample_multidim_abilities,
    sample_tradeoff_pair,
    sample_item_bank,
    sample_benchmark_responses,
    sample_sdt_item_bank,
    sample_sdt_benchmark_responses,
    confusion_counts,
    total_error_metrics,
    type_identification_table,
    logistic_judge_prob,
)


def test_scalar_abilities_are_centered():
    rng = np.random.default_rng(MASTER_SEED)
    sk = sample_abilities(K=12, sigma_theta=1.0, rng=rng)
    assert sk.K == 12
    assert abs(sk.theta.mean()) < 1e-12


def test_multidim_abilities_are_doubly_centered():
    rng = np.random.default_rng(MASTER_SEED)
    mk = sample_multidim_abilities(K=8, sigma_alpha=1.0, sigma_delta=0.5, rng=rng)
    assert mk.K == 8
    assert mk.C == NUM_CATEGORIES
    assert abs(mk.alpha.mean()) < 1e-12
    assert np.allclose(mk.delta.mean(axis=0), 0, atol=1e-12)


def test_tradeoff_pair_is_anti_symmetric():
    rng = np.random.default_rng(MASTER_SEED)
    to = sample_tradeoff_pair(sigma_alpha=0.01, sigma_delta=1.0, rng=rng,
                              swap_categories=(0, 1))
    assert to.K == 2
    assert to.theta[0, 0] > to.theta[1, 0]
    assert to.theta[0, 1] < to.theta[1, 1]


def test_logistic_judge_prob_bounds():
    assert 0.0 < logistic_judge_prob(0.0, 0.0) < 1.0
    assert logistic_judge_prob(10.0, -10.0) > 0.99
    assert logistic_judge_prob(-10.0, 10.0) < 0.01


def test_legacy_2pl_responses_correct_shape():
    rng = np.random.default_rng(MASTER_SEED)
    mk = sample_multidim_abilities(K=5, sigma_alpha=1.0, sigma_delta=0.5, rng=rng)
    bank = sample_item_bank(I=50, rng=rng)
    resp = sample_benchmark_responses(mk.theta, bank, rng=rng)
    assert resp.shape == (5, 50)
    assert set(np.unique(resp).tolist()).issubset({0, 1})


def test_sdt_bank_strata_counts():
    rng = np.random.default_rng(MASTER_SEED)
    bank = sample_sdt_item_bank(
        n_clean=20, n_single_per_subtype=10, n_multi=15, rng=rng,
    )
    C = NUM_CATEGORIES
    assert bank.I == 20 + 10 * C + 15
    assert bank.n_clean == 20
    assert bank.n_single == 10 * C
    assert bank.n_multi == 15
    assert bank.error_set.shape == (bank.I, C)


def test_sdt_response_shape_and_cascade_visible():
    rng = np.random.default_rng(MASTER_SEED)
    M = 4
    truth = sample_multidim_abilities(K=M, sigma_alpha=1.0, sigma_delta=0.5, rng=rng)
    theta_crit = np.zeros(M)
    # Two VLMs with strong cascade, two with none.
    cascade = np.array([+1.5, +1.5, 0.0, 0.0])
    cascade -= cascade.mean()
    bank = sample_sdt_item_bank(n_clean=60, n_single_per_subtype=20, n_multi=30, rng=rng)
    flags = sample_sdt_benchmark_responses(truth.theta, theta_crit, cascade, bank, rng=rng)
    assert flags.shape == (M, bank.I, bank.C)
    cc = confusion_counts(flags, bank)
    # Cascade VLMs (positive cascade after centring) should show a larger
    # gap between other-pos FPR and clean FPR than no-cascade VLMs.
    cascade_idx = np.where(cascade > 0)[0]
    no_cascade_idx = np.where(cascade < 0)[0]
    cascade_gaps = [
        np.nanmean(cc["fpr_c_other"][i]) - np.nanmean(cc["fpr_c_clean"][i])
        for i in cascade_idx
    ]
    no_cascade_gaps = [
        np.nanmean(cc["fpr_c_other"][i]) - np.nanmean(cc["fpr_c_clean"][i])
        for i in no_cascade_idx
    ]
    assert min(cascade_gaps) > max(no_cascade_gaps), (
        f"cascade gaps {cascade_gaps} vs no-cascade gaps {no_cascade_gaps}"
    )


def test_total_error_and_type_identification():
    rng = np.random.default_rng(MASTER_SEED)
    M = 3
    truth = sample_multidim_abilities(K=M, sigma_alpha=1.0, sigma_delta=0.5, rng=rng)
    bank = sample_sdt_item_bank(n_clean=40, n_single_per_subtype=15, n_multi=20, rng=rng)
    flags = sample_sdt_benchmark_responses(
        truth.theta, np.zeros(M), np.zeros(M), bank, rng=rng,
    )
    tot = total_error_metrics(flags, bank)
    for k in ("recall_any", "fpr_any", "f1_any"):
        assert tot[k].shape == (M,)
        assert np.all((tot[k] >= 0) & (tot[k] <= 1))
    tit = type_identification_table(flags, bank)
    assert tit.shape == (M, bank.C, bank.C)
    # Diagonal entries should sum to <= total
    for m in range(M):
        assert np.trace(tit[m]) <= tit[m].sum()
