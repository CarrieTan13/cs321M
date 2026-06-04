"""Smoke tests for the metrics module."""

from __future__ import annotations

import numpy as np

from labos.metrics import (
    spearman_rho, kendall_tau, top_k_recovery, ci_coverage,
    per_category_kendall, ability_profile_error,
    correctly_orders_categories,
)


def test_perfect_correlations():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert spearman_rho(x, x) == 1.0
    assert kendall_tau(x, x) == 1.0
    assert spearman_rho(x, -x) == -1.0
    assert kendall_tau(x, -x) == -1.0


def test_top_k_recovery():
    truth = np.array([3.0, 2.0, 1.0, 0.0])
    est = np.array([3.0, 2.0, 0.0, 1.0])
    assert top_k_recovery(truth, est, k=2) == 1.0
    assert top_k_recovery(truth, est, k=3) == 2 / 3


def test_ci_coverage():
    truth = np.array([0.0, 1.0, 2.0])
    lo = np.array([-1.0, 0.0, 5.0])
    hi = np.array([1.0, 2.0, 6.0])
    assert ci_coverage(truth, lo, hi) == 2 / 3


def test_correctly_orders_categories():
    truth = np.array([[1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]])
    est = np.array([[1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]])  # matches
    assert correctly_orders_categories(truth, est, (0, 1))
    est_wrong = np.array([[-1.0, 1.0, 0.0], [1.0, -1.0, 0.0]])  # swapped
    assert not correctly_orders_categories(truth, est_wrong, (0, 1))


def test_ability_profile_error_gauge_invariance():
    truth = np.array([1.0, -1.0, 0.0])
    est_shifted = truth + 5.0   # same up to global shift
    err = ability_profile_error(truth, est_shifted, ord="l1")
    assert err < 1e-12
