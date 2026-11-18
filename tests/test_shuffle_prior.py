"""Shuffle prior: shuffles, estimators, leave-one-dataset-out, corrections, the reader."""

import math

import pytest

from reproduction.analysis.shuffle_prior import (
    estimate_prior,
    leave_one_out,
    rank_divide,
    rank_with,
    shuffles,
    total_variation,
)
from reproduction.data.schema import Candidate, RankingInstance
from reproduction.experiments.run_shuffle_prior import read_shuffles
from reproduction.reranking.single_step import SingleStepRanker, rank_identifiers
from tests.test_single_step import _Model, _Tokenizer


def test_shuffles_are_deterministic_permutations():
    a = shuffles(20, 10, "42:dl19:q1")
    assert a == shuffles(20, 10, "42:dl19:q1")
    assert a != shuffles(20, 10, "42:dl19:q2")
    assert all(sorted(s) == list(range(20)) for s in a)
    assert len({tuple(s) for s in a}) == 10


def test_arithmetic_prior_is_the_renormalised_mean():
    samples = [{1: 0.6, 2: 0.2, 3: 0.1}, {1: 0.2, 2: 0.4, 3: 0.3}]  # mass 0.9 each
    prior = estimate_prior(samples, 3, "arithmetic")
    assert prior[1] == pytest.approx(0.4 / 0.9) and sum(prior.values()) == pytest.approx(1)


def test_geometric_prior_is_softmax_of_mean_log():
    samples = [{1: 0.5, 2: 0.25}, {1: 0.125, 2: 0.25}]
    prior = estimate_prior(samples, 2, "geometric")
    g1, g2 = math.sqrt(0.5 * 0.125), 0.25  # both 0.25: geometric means are equal
    assert prior[1] == pytest.approx(g1 / (g1 + g2)) == pytest.approx(0.5)
    # Zero probabilities are floored, not -inf.
    assert estimate_prior([{1: 1.0, 2: 0.0}], 2, "geometric")[2] > 0


def test_estimator_errors():
    with pytest.raises(ValueError):
        estimate_prior([], 3)
    with pytest.raises(ValueError):
        estimate_prior([{1: 1.0}], 3, "median")
    with pytest.raises(ValueError):
        leave_one_out({"a": [{1: 1.0}]}, 1, "arithmetic")


def test_leave_one_out_never_uses_the_held_out_dataset():
    by = {"a": [{1: 1.0, 2: 0.0}], "b": [{1: 0.0, 2: 1.0}], "c": [{1: 0.0, 2: 1.0}]}
    priors = leave_one_out(by, 2, "arithmetic")
    assert priors["a"] == {1: 0.0, 2: 1.0}  # only b and c
    assert priors["b"] == {1: 0.5, 2: 0.5}  # a and c


def test_total_variation():
    assert total_variation({1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25}, 4) == 0
    assert total_variation({1: 1.0}, 4) == pytest.approx(0.75)


def test_divide_corrects_a_letter_preference():
    # Model prefers A only because of the prior: dividing makes B win.
    real = {1: 0.5, 2: 0.3, 3: 0.2}
    prior = {1: 0.6, 2: 0.2, 3: 0.2}
    assert rank_divide(real, 4, prior).order == [2, 3, 1, 4]  # unscored 4 appended
    assert rank_identifiers(real, 4).order == [1, 2, 3, 4]


def test_rank_with_dispatches_to_the_right_prior():
    real = {1: 0.5, 2: 0.3, 3: 0.2}
    flat = {1: 1 / 3, 2: 1 / 3, 3: 1 / 3}
    peaked = {1: 0.9, 2: 0.05, 3: 0.05}
    sp = {"arithmetic": peaked, "geometric": peaked}
    kw = {"placeholder_prior": flat, "shuffle_priors": sp, "alpha": 1.0}
    assert rank_with("base", real, 3, **kw).order == [1, 2, 3]
    assert rank_with("placeholder", real, 3, **kw).order == [1, 2, 3]  # flat prior: no change
    assert rank_with("shuffle-subtract", real, 3, **kw).order[0] == 2  # A pushed down
    assert rank_with("shuffle-divide", real, 3, **kw).order[0] == 2
    assert rank_with("placeholder-divide", real, 3, **kw).order == [1, 2, 3]  # flat prior
    kw["placeholder_prior"] = peaked
    assert rank_with("placeholder-divide", real, 3, **kw).order[0] == 2
    with pytest.raises(ValueError):
        rank_with("other", real, 3, **kw)


def test_read_shuffles_shows_each_order_and_stores_every_letter():
    model = _Model({"A": 3.0, "B": 2.0, "C": 1.0, "D": 0.0})
    ranker = SingleStepRanker(model, _Tokenizer(), "cpu", keep_top=2)
    inst = RankingInstance("dl19", "q1", "query?", [Candidate(f"d{i}", f"t{i}") for i in range(4)])
    rows = read_shuffles(ranker, inst, k=3, seed=42, template="first", prompt_format="",
                         max_length=64, keep_top=2)  # fmt: skip
    expected = shuffles(4, 3, "42:dl19:q1")
    assert [r["doc_ids"] for r in rows] == [[f"d{j}" for j in o] for o in expected]
    assert len(model.calls) == 2 * 3
    for r in rows:
        assert set(r["real"]) == {"1", "2", "3", "4"} and r["kept"] == [1, 2]
