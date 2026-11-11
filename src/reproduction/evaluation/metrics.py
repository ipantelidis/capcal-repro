"""Standard IR evaluation with ``ir_measures`` against the full qrels.

Two scoring conventions exist for reranking experiments and they give different numbers:

* **standard** (``pool="full"``, the default): the ideal DCG is computed from *all*
  judged relevant documents of the query. Relevant documents that the first stage
  missed lower the achievable score. This is what trec_eval does and what every
  published BM25/RankGPT/RankZephyr number uses.
* **pool-only** (``pool="candidates"``): qrels are restricted to the documents in the
  reranked list, so a perfect reordering of the pool scores 1.0. This is what the
  authors' bundled scorer does (it builds qrels from the 20 candidates' grades). We
  support it only to compare against their reported numbers; it must never be
  presented as nDCG@10 without qualification.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Literal

import ir_measures
from ir_measures import MAP, MRR, R, nDCG

from reproduction.data.schema import RankingInstance

Pool = Literal["full", "candidates"]

# nDCG@{1,5,10} as in the paper, plus a few standard companions for the report.
DEFAULT_MEASURES = [nDCG @ 1, nDCG @ 5, nDCG @ 10, MAP(rel=2), MRR @ 10, R @ 100]

Run = dict[str, dict[str, float]]
Qrels = dict[str, dict[str, int]]


def to_run(instance: RankingInstance, order: Sequence[int] | None = None) -> dict[str, float]:
    """Build a TREC-style run for one query from a candidate order.

    ``order`` lists 0-based candidate positions from best to worst (default: the
    current candidate order). Scores are strictly decreasing so ties never occur.
    """
    positions = list(order) if order is not None else list(range(len(instance.candidates)))
    n = len(positions)
    return {instance.candidates[p].doc_id: float(n - i) for i, p in enumerate(positions)}


def _qrels_for(instance: RankingInstance, pool: Pool) -> dict[str, int]:
    if pool == "full":
        return instance.qrels
    return {c.doc_id: instance.relevance_of(c.doc_id) for c in instance.candidates}


def _build(
    instances: Iterable[RankingInstance],
    orders: Iterable[Sequence[int] | None],
    pool: Pool,
) -> tuple[Qrels, Run]:
    qrels: Qrels = {}
    run: Run = {}
    for inst, order in zip(instances, orders, strict=True):
        qrels[inst.query_id] = _qrels_for(inst, pool)
        run[inst.query_id] = to_run(inst, order)
    return qrels, run


def evaluate_run(
    instances: Sequence[RankingInstance],
    orders: Sequence[Sequence[int] | None],
    *,
    measures=None,
    pool: Pool = "full",
) -> dict[str, float]:
    """Aggregate (mean over queries) metrics for a set of rankings."""
    measures = measures or DEFAULT_MEASURES
    qrels, run = _build(instances, orders, pool)
    agg = ir_measures.calc_aggregate(measures, qrels, run)
    return {str(m): float(v) for m, v in agg.items()}


def per_query_metrics(
    instances: Sequence[RankingInstance],
    orders: Sequence[Sequence[int] | None],
    *,
    measures=None,
    pool: Pool = "full",
) -> dict[str, dict[str, float]]:
    """``{query_id: {measure: value}}``, needed for paired significance tests."""
    measures = measures or DEFAULT_MEASURES
    qrels, run = _build(instances, orders, pool)
    out: dict[str, dict[str, float]] = {qid: {} for qid in run}
    for m in ir_measures.iter_calc(measures, qrels, run):
        out[m.query_id][str(m.measure)] = float(m.value)
    return out


def evaluate_first_stage(instances: Sequence[RankingInstance], **kw) -> dict[str, float]:
    """Metrics of the candidates in their first-stage (BM25) order."""
    return evaluate_run(instances, [None] * len(instances), **kw)
