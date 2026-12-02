"""PSC: shuffles, the mapping back to original positions, and rank aggregation."""

from itertools import permutations

import numpy as np
import pytest

from reproduction.experiments.eval_psc import aggregate_rows
from reproduction.experiments.psc import (
    borda,
    kemeny,
    ranks_from_preferences,
    rrf,
    shuffled_positions,
    to_original,
)
from reproduction.experiments.run_psc import completed_queries, decode_shuffles


def _total_distance(order, preferences):
    ranks = ranks_from_preferences(preferences)
    position = {c: p for p, c in enumerate(order)}
    total = 0
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            first = i if position[i] < position[j] else j
            second = j if first == i else i
            total += int(np.sum(ranks[:, second] < ranks[:, first]))
    return total


def test_shuffle_is_a_reproducible_permutation():
    order = shuffled_positions(42, "q1", 3, 20)
    assert sorted(order) == list(range(20))
    assert order == shuffled_positions(42, "q1", 3, 20)


def test_shuffle_differs_across_shuffles_and_queries():
    base = shuffled_positions(42, "q1", 0, 20)
    assert base != shuffled_positions(42, "q1", 1, 20)
    assert base != shuffled_positions(42, "q2", 0, 20)


def test_to_original_undoes_the_shuffle():
    assert to_original([0, 1, 2], [2, 0, 1]) == [2, 0, 1]
    assert to_original([1, 2, 0], [2, 0, 1]) == [0, 1, 2]


def test_ranks_from_preferences():
    assert ranks_from_preferences([[2, 0, 1]]).tolist() == [[1, 2, 0]]


def test_borda_orders_by_mean_rank():
    assert borda([[0, 1, 2], [1, 0, 2], [1, 2, 0]]) == [1, 0, 2]


def test_rrf_prefers_candidates_ranked_high():
    assert rrf([[0, 1, 2], [0, 2, 1]]) == [0, 1, 2]


def test_ties_keep_first_stage_order():
    tied = [[0, 1], [1, 0]]
    assert borda(tied) == [0, 1]
    assert rrf(tied) == [0, 1]
    assert kemeny(tied) == [0, 1]


def test_kemeny_matches_the_example_in_the_perm_sc_readme():
    assert kemeny([[1, 2, 0, 3], [1, 2, 3, 0], [1, 2, 0, 3]]) == [1, 2, 0, 3]


@pytest.mark.parametrize("seed", range(10))
def test_kemeny_is_optimal_against_brute_force(seed):
    rng = np.random.default_rng(seed)
    preferences = [rng.permutation(5).tolist() for _ in range(7)]
    best = min(_total_distance(p, preferences) for p in permutations(range(5)))
    assert _total_distance(kemeny(preferences), preferences) == best


def test_kemeny_single_candidate():
    assert kemeny([[0], [0]]) == [0]


class _FakeExperiment:
    """A model that ranks purely by the number in each passage, largest first."""

    def get_passage_generation(self, query, passages):
        order = sorted(range(len(passages)), key=lambda i: -int(passages[i]))
        return [i + 1 for i in order]


def test_decode_recovers_the_true_order_under_every_shuffle():
    decoded = decode_shuffles(_FakeExperiment(), "q", "text", ["5", "9", "1", "7"], k=4, seed=1)
    assert decoded["preferences"] == [[1, 3, 0, 2]] * 4
    assert len({tuple(p) for p in decoded["permutations"]}) > 1


def test_decode_rejects_an_incomplete_ranking():
    class Broken:
        def get_passage_generation(self, query, passages):
            return [1]

    with pytest.raises(ValueError, match="permutation"):
        decode_shuffles(Broken(), "q", "text", ["a", "b"], k=1, seed=1)


def test_aggregate_rows_uses_only_the_first_k_shuffles():
    rows = [{"query_id": "q", "preferences": [[0, 1], [1, 0], [1, 0]]}]
    assert aggregate_rows(rows, "borda", 1) == {"q": [0, 1]}
    assert aggregate_rows(rows, "borda", 3) == {"q": [1, 0]}


def test_completed_queries_drops_a_torn_last_line(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text('{"query_id": "a"}\n{"query_id": "b"}\n{"query_id": "c')
    assert completed_queries(path) == {"a", "b"}
    assert path.read_text() == '{"query_id": "a"}\n{"query_id": "b"}\n'


def test_completed_queries_on_a_missing_file(tmp_path):
    assert completed_queries(tmp_path / "none.jsonl") == set()


def test_aligned_pairs_queries_and_refuses_mismatches():
    from reproduction.experiments.table5_report import aligned

    a, b = aligned({"q2": 0.2, "q1": 0.1}, {"q1": 0.5, "q2": 0.6}, "x")
    assert a.tolist() == [0.1, 0.2] and b.tolist() == [0.5, 0.6]
    with pytest.raises(ValueError, match="query sets differ"):
        aligned({"q1": 0.1}, {"q1": 0.5, "q3": 0.2}, "x")


def test_compare_tests_the_second_against_the_first():
    from reproduction.evaluation.significance import paired_test
    from reproduction.experiments.table5_report import compare

    rows = [
        {"dataset": d, **paired_test(np.array([0.1, 0.2, 0.3]), np.array([0.2, 0.3, 0.5]) + s)}
        for d, s in (("a", 0.0), ("b", 0.01), ("c", 0.02))
    ]
    table, across = compare(rows)
    assert list(table["p_holm"] >= table["p"]) == [True, True, True]
    assert across["delta"] > 0 and across["wins"] == 3


class _Decoders:
    def get_passage_generation(self, query, passages):
        return ["base", query, len(passages)]

    def get_passage_logits_apply_bias_correction(self, query, passages, bias_rate):
        return ["capcal", query, len(passages), bias_rate]


def test_make_decoder_picks_the_pass_named_by_the_variant():
    from reproduction.experiments.run_psc import make_decoder

    experiment = _Decoders()
    assert make_decoder(experiment, {"decoding": "base"})("q", ["a"]) == ["base", "q", 1]
    assert make_decoder(experiment, {})("q", ["a"]) == ["base", "q", 1]
    capcal = make_decoder(experiment, {"decoding": "capcal", "bias_rate": 1.5})
    assert capcal("q", ["a", "b"]) == ["capcal", "q", 2, 1.5]
    with pytest.raises(ValueError, match="unknown decoding"):
        make_decoder(experiment, {"decoding": "other"})


def test_decode_shuffles_uses_the_given_decoder():
    def reversed_order(query, passages):
        return list(range(len(passages), 0, -1))

    decoded = decode_shuffles(
        _FakeExperiment(), "q", "t", ["5", "9", "1", "7"], k=3, seed=1, decoder=reversed_order
    )
    for permutation, preference in zip(
        decoded["permutations"], decoded["preferences"], strict=True
    ):
        assert preference == permutation[::-1]


def test_run_folders_are_named_after_the_variant():
    from reproduction.experiments.run_psc import run_dir_for

    assert run_dir_for("t", "m", "d", 10, 42).parent.name == "psc-k10"
    assert run_dir_for("t", "m", "d", 10, 42, "base").parent.name == "psc-k10"
    assert run_dir_for("t", "m", "d", 10, 42, "capcal").parent.name == "psc-k10-capcal"
    assert run_dir_for("t", "m", "d", 10, 42, "sequence-ids").parent.name == "psc-k10-sequence-ids"


def test_table5_variants_are_valid_extended_specs():
    from reproduction.config import load_experiment
    from reproduction.reranking.extended import ExtendedSpec

    variants = load_experiment("table5")["psc"]["variants"]
    assert set(variants) >= {"base", "capcal", "sequence-ids"}
    for variant in variants.values():
        spec = {k: v for k, v in variant.items() if k != "decoding"}
        if spec["experiment_type"] == "extended":
            ExtendedSpec.from_variant(spec)  # raises on unknown keys
