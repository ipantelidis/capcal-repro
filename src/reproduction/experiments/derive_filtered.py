"""Derive runs for datasets that only drop queries, without calling the model again.

``dl22-authors`` and ``dl23-authors`` see the same prompts as ``dl22`` and ``dl23``; only the
query set differs. Their runs are the source runs restricted to the kept queries.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Collection
from pathlib import Path

from reproduction import paths
from reproduction.data.loaders import load_instances
from reproduction.data.registry import get_dataset
from reproduction.utils import get_logger, read_jsonl, write_json, write_jsonl

log = get_logger(__name__)
DERIVED = ["dl22-authors", "dl23-authors"]


def _mean_metrics(rows: list[dict], template: dict) -> dict:
    """Average per-query values into the nested shape of ``metrics.json``."""
    return {
        scorer: {
            system: {
                measure: sum(r[f"{scorer}_{system}_{measure}"] for r in rows) / len(rows)
                for measure in measures
            }
            for system, measures in systems.items()
        }
        for scorer, systems in template.items()
    }


def _assert_consistent(computed: dict, recorded: dict, source: Path) -> None:
    for scorer, systems in recorded.items():
        for system, measures in systems.items():
            for measure, value in measures.items():
                if abs(computed[scorer][system][measure] - value) > 1e-9:
                    raise ValueError(
                        f"{source}: {scorer}/{system}/{measure} disagrees with per_query"
                    )


def derive_run(source: Path, target: Path, dataset: str, keep: Collection[str]) -> dict:
    """Write the restricted run to ``target`` and return its summary."""
    summary = json.loads((source / "metrics.json").read_text())
    per_query = list(read_jsonl(source / "per_query.jsonl"))
    _assert_consistent(_mean_metrics(per_query, summary["metrics"]), summary["metrics"], source)
    kept = [r for r in per_query if r["query_id"] in keep]
    dropped = sorted(r["query_id"] for r in per_query if r["query_id"] not in keep)
    if len(kept) != len(keep):
        raise ValueError(f"{source}: {len(keep)} queries requested, {len(kept)} present")
    derived = {
        **summary,
        "dataset": dataset,
        "n_queries": len(kept),
        "metrics": _mean_metrics(kept, summary["metrics"]),
        "derived_from": summary["dataset"],
        "dropped_query_ids": dropped,
    }
    target.mkdir(parents=True, exist_ok=True)
    write_jsonl(target / "per_query.jsonl", kept)
    write_jsonl(
        target / "rankings.jsonl",
        [r for r in read_jsonl(source / "rankings.jsonl") if r["query_id"] in keep],
    )
    write_json(target / "metrics.json", derived)
    return derived


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default="table1", help="folder under results/runs")
    parser.add_argument("--datasets", nargs="+", default=DERIVED)
    args = parser.parse_args(argv)

    root = paths.results_root() / "runs" / args.runs
    for dataset in args.datasets:
        spec = get_dataset(dataset)
        keep = {i.query_id for i in load_instances(dataset, depth=100, top_k=20)}
        for source in sorted(root.glob(f"*/{spec.candidates_of}/*/seed*")):
            if not (source / "metrics.json").exists():
                continue
            relative = source.relative_to(root).parts
            target = root / relative[0] / dataset / relative[2] / relative[3]
            result = derive_run(source, target, dataset, keep)
            log.info(
                "%s: n=%d, dropped %s", target, result["n_queries"], result["dropped_query_ids"]
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
