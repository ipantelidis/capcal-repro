"""Paired tests behind the CapCal vs baseline comparison."""

import numpy as np
import pytest
from scipy import stats

from reproduction.evaluation.significance import bootstrap_ci, holm, paired_test


def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_holm_is_capped_at_one():
    assert holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])


def test_paired_test_matches_scipy_and_counts_wins():
    base = np.array([0.1, 0.5, 0.3, 0.7, 0.2])
    capcal = np.array([0.2, 0.6, 0.2, 0.9, 0.2])
    result = paired_test(base, capcal)
    assert result["p"] == pytest.approx(stats.ttest_rel(capcal, base).pvalue)
    assert result["delta"] == pytest.approx(0.06)
    assert (result["wins"], result["losses"]) == (3, 1)


def test_identical_systems_give_p_one():
    scores = np.array([0.1, 0.4, 0.8])
    result = paired_test(scores, scores.copy())
    assert result["p"] == 1.0
    assert result["delta"] == 0.0


def test_bootstrap_is_seeded_and_brackets_the_mean():
    diffs = np.random.default_rng(0).normal(0.05, 0.1, size=200)
    low, high = bootstrap_ci(diffs)
    assert low < diffs.mean() < high
    assert (low, high) == bootstrap_ci(diffs)
