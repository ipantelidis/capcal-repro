import pytest

from reproduction.data.loaders import load_instances
from reproduction.data.schema import Candidate, RankingInstance
from reproduction.evaluation.metrics import evaluate_run, per_query_metrics, to_run


def test_full_vs_pool_only_scoring_differ(tiny_dataset):
    insts = load_instances("dl19")
    order_q1 = [3, 0, 1, 2, 4]  # most relevant pool document first for query 1
    orders = [order_q1, None]
    full = per_query_metrics(insts, orders, pool="full")
    pool = per_query_metrics(insts, orders, pool="candidates")
    # a perfect ordering of the pool scores 1.0 only under pool-only scoring
    assert pool["1"]["nDCG@10"] == pytest.approx(1.0)
    assert full["1"]["nDCG@10"] < 1.0
    # query 2 has no relevant document in the pool -> 0 under both conventions
    assert full["2"]["nDCG@10"] == 0.0
    assert pool["2"]["nDCG@10"] == 0.0
    agg = evaluate_run(insts, orders)
    assert agg["nDCG@10"] == pytest.approx((full["1"]["nDCG@10"] + 0.0) / 2)


def test_to_run_scores_are_strictly_decreasing():
    inst = RankingInstance(
        dataset="x",
        query_id="q",
        query_text="t",
        candidates=[Candidate(doc_id=f"d{i}", text="") for i in range(4)],
    )
    run = to_run(inst, [2, 0, 3, 1])
    assert list(run) == ["d2", "d0", "d3", "d1"]
    assert list(run.values()) == sorted(run.values(), reverse=True)
