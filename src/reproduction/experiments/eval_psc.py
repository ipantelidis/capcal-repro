"""Aggregate stored PSC rankings offline and compare them with the paper's Table 5."""

from __future__ import annotations

import argparse
from typing import Any

from reproduction import paths
from reproduction.config import load_experiment
from reproduction.data.loaders import load_instances
from reproduction.data.registry import get_dataset
from reproduction.data.schema import RankingInstance
from reproduction.evaluation.metrics import evaluate_run, per_query_metrics
from reproduction.experiments.psc import AGGREGATORS
from reproduction.experiments.run_psc import run_dir_for
from reproduction.experiments.run_upstream import _measures
from reproduction.utils import get_logger, read_jsonl, write_json, write_jsonl

log = get_logger(__name__)


def aggregate_rows(rows: list[dict[str, Any]], name: str, k: int) -> dict[str, list[int]]:
    """``{query_id: aggregated order}`` using the first ``k`` shuffles of each query."""
    aggregate = AGGREGATORS[name]
    return {r["query_id"]: aggregate(r["preferences"][:k]) for r in rows}


def evaluate_aggregator(
    instances: list[RankingInstance], orders: dict[str, list[int]], measures
) -> tuple[dict, list[dict]]:
    """Aggregate metrics and per-query rows under both scorers."""
    kept = [i for i in instances if i.query_id in orders]
    ordered = [orders[i.query_id] for i in kept]
    metrics, per_query = {}, {i.query_id: {"query_id": i.query_id} for i in kept}
    for scorer, pool in (("standard", "full"), ("pool", "candidates")):
        metrics[scorer] = evaluate_run(kept, ordered, measures=measures, pool=pool)
        for qid, values in per_query_metrics(kept, ordered, measures=measures, pool=pool).items():
            per_query[qid].update({f"{scorer}_{m}": v for m, v in values.items()})
    return metrics, list(per_query.values())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", default="table5")
    parser.add_argument("--model", default="qwen3-0.6b")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--runs", default=None, help="run folder name, e.g. table5-limit5")
    args = parser.parse_args(argv)

    cfg = load_experiment(args.experiment)
    rr, k, seed = cfg["reranking"], int(cfg["psc"]["k"]), int(cfg["reranking"]["seed"])
    measures = _measures(cfg["evaluation"]["measures"])
    paper = cfg["paper"][args.model]["psc"]
    print(
        "dataset                 n   paper  "
        + "  ".join(f"{a:>7s}" for a in cfg["psc"]["aggregators"])
    )
    for dataset in args.datasets or cfg["datasets"]:
        run_dir = run_dir_for(args.runs or cfg["name"], args.model, dataset, k, seed)
        if not (run_dir / "shuffles.jsonl").exists():
            print(f"{dataset:22s} missing")
            continue
        rows = list(read_jsonl(run_dir / "shuffles.jsonl"))
        wanted = {r["query_id"] for r in rows}
        instances = load_instances(
            dataset, depth=int(rr["pool_depth"]), top_k=int(rr["depth"]), query_ids=wanted
        )
        values = []
        for name in cfg["psc"]["aggregators"]:
            orders = aggregate_rows(rows, name, k)
            metrics, per_query = evaluate_aggregator(instances, orders, measures)
            out = run_dir / "aggregated" / name
            out.mkdir(parents=True, exist_ok=True)
            write_json(out / "metrics.json", {"dataset": dataset, "aggregator": name, "k": k,
                                              "n_queries": len(orders), "metrics": metrics})  # fmt: skip
            write_jsonl(out / "per_query.jsonl", per_query)
            values.append(metrics["pool"]["nDCG@10"])
        reference = paper[get_dataset(dataset).judgements_name]
        print(
            f"{dataset:22s} {len(rows):3d}  {reference:.4f}  "
            + "  ".join(f"{v:7.4f}" for v in values)
        )
    log.info("results under %s", paths.results_root() / "runs" / (args.runs or cfg["name"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
