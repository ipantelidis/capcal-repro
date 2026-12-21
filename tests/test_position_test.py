"""Controlled position test: list construction, metrics, model reading and offline ranking."""

import math

import pytest

from reproduction.analysis.position_test import (
    build_case,
    build_cases,
    ndcg10_single,
    per_position,
    position_summary,
    rank_of,
)
from reproduction.data.schema import Candidate, RankingInstance
from reproduction.experiments.eval_position_test import query_means, ranks_by_method
from reproduction.experiments.run_position_test import read_case
from reproduction.reranking.single_step import SingleStepRanker
from tests.test_single_step import _Model, _Tokenizer


def _inst(grades, qid="q1"):
    """BM25 list d0, d1, ... with the given qrels grades (None = unjudged)."""
    cands = [Candidate(f"d{i}", f"text {i}") for i in range(len(grades))]
    qrels = {f"d{i}": g for i, g in enumerate(grades) if g is not None}
    return RankingInstance("dl19", qid, "query?", cands, qrels)


def test_case_takes_best_relevant_and_first_judged_negatives_in_bm25_order():
    #        d0    d1 d2 d3 d4 d5 d6 d7
    grades = [None, 0, 2, 1, 3, 0, 3, 0]
    case = build_case(_inst(grades), n=4, min_grade=2)
    assert case.relevant.doc_id == "d4" and case.grade == 3  # highest grade, higher BM25 rank
    assert [c.doc_id for c in case.negatives] == ["d1", "d5", "d7"]  # judged 0 only, in order
    assert case.n == 4


def test_case_skips_queries_without_relevant_or_enough_judged_negatives():
    assert build_case(_inst([0, 0, 0, 1, 1]), n=4, min_grade=2) is None  # grade 1 is too low
    assert build_case(_inst([2, 0, None, 0, None]), n=4, min_grade=2) is None  # 2 negatives
    assert build_case(_inst([2, 0, None, 0, 0]), n=4, min_grade=2) is not None
    assert len(build_cases([_inst([2, 0, 0, 0]), _inst([0, 0, 0, 0], "q2")], n=4)) == 1


def test_passages_put_the_relevant_one_at_each_position_and_keep_negatives_fixed():
    case = build_case(_inst([0, 2, 0, 0]), n=4)
    for p in range(1, 5):
        ids = [c.doc_id for c in case.passages(p)]
        assert ids[p - 1] == "d1"
        assert [d for d in ids if d != "d1"] == ["d0", "d2", "d3"]
    with pytest.raises(ValueError):
        case.passages(0)
    with pytest.raises(ValueError):
        case.passages(5)


def test_single_relevant_ndcg_and_rank():
    assert ndcg10_single(1) == 1.0
    assert ndcg10_single(3) == pytest.approx(0.5)
    assert ndcg10_single(10) == pytest.approx(1 / math.log2(11))
    assert ndcg10_single(11) == 0.0
    assert rank_of([3, 1, 2], 1) == 2


def test_summary_is_flat_without_position_effect_and_finds_the_worst_position():
    n = 4
    flat = {f"q{i}": {p: 2 for p in range(1, n + 1)} for i in range(6)}
    s = position_summary(per_position(flat, n), flat, n)
    assert s["spread"] == 0.0 and s["friedman_p"] == 1.0
    # Relevant passage found first only when placed first: strong primacy.
    primacy = {f"q{i}": {1: 1, 2: 3, 3: 3, 4: 4} for i in range(6)}
    rows = per_position(primacy, n)
    assert rows[0]["top1"] == 1.0 and rows[3]["mean_rank"] == 4.0
    s = position_summary(rows, primacy, n)
    assert s["best_position"] == 1 and s["worst_position"] == 4
    assert s["spread"] == pytest.approx(1 - 1 / math.log2(5))
    assert s["friedman_p"] < 0.01


def test_read_case_reads_the_prior_once_and_every_position():
    model = _Model({"A": 3.0, "B": 2.0, "C": 1.0, "D": 0.0})
    ranker = SingleStepRanker(model, _Tokenizer(), "cpu", keep_top=2)
    case = build_case(_inst([0, 2, 0, 0]), n=4)
    case_row, rows = read_case(
        ranker, case, template="first", prompt_format="", placeholder="PH", max_length=64,
        keep_top=2,
    )  # fmt: skip
    assert len(model.calls) == 2 * (1 + 4)  # two forward calls per prompt: prior + 4 positions
    assert [r["position"] for r in rows] == [1, 2, 3, 4]
    assert set(case_row["prior"]) == {"1", "2", "3", "4"}  # prior keeps every letter
    assert case_row["relevant_doc_id"] == "d1" and case_row["negative_doc_ids"] == [
        "d0",
        "d2",
        "d3",
    ]
    for r in rows:
        assert set(r["real"]) == {"1", "2", "3", "4"} and r["kept"] == [1, 2]
        assert r["first_token"] == "["


def _row(key, position, real, kept):
    return {"key": key, "position": position, "real": {str(k): v for k, v in real.items()},
            "kept": kept}  # fmt: skip


def test_offline_ranking_base_vs_capcal():
    # n = 3. The model always prefers A (primacy); the prior says A even more strongly.
    n = 3
    cases = {"dl19:q": {"prior": {"1": 0.8, "2": 0.1, "3": 0.1}}}
    rows = [
        _row("dl19:q", 1, {1: 0.6, 2: 0.3, 3: 0.1}, [1, 2, 3]),  # relevant is A
        _row("dl19:q", 2, {1: 0.5, 2: 0.4, 3: 0.1}, [1, 2, 3]),  # relevant is B
        _row("dl19:q", 3, {1: 0.7, 2: 0.3, 3: 0.0}, [1, 2]),  # relevant is C, not kept
    ]
    ranks = ranks_by_method(cases, rows, {"base": None, "capcal": 1.0}, n)
    assert ranks["base"]["dl19:q"] == {1: 1, 2: 2, 3: 3}  # unscored C appended last
    # CapCal, alpha 1, uniform 1/3: A 0.6-0.467=0.133, B 0.3+0.233=0.533, C 0.1+0.233=0.333,
    # so the relevant A drops from first to last.
    assert ranks["capcal"]["dl19:q"][1] == 3
    assert ranks["capcal"]["dl19:q"][2] == 1
    assert ranks["capcal"]["dl19:q"][3] == 3  # unkept letters stay unscored under CapCal too
    assert query_means(ranks["base"])["dl19:q"] == pytest.approx((1 + 1 / math.log2(3) + 0.5) / 3)


def test_offline_ranking_rejects_missing_positions():
    cases = {"dl19:q": {"prior": {"1": 0.5, "2": 0.5}}}
    rows = [_row("dl19:q", 1, {1: 0.6, 2: 0.4}, [1, 2])]
    with pytest.raises(ValueError, match="miss positions"):
        ranks_by_method(cases, rows, {"base": None}, 2)
