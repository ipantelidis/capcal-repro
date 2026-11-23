"""Table 5: PSC next to Base and CapCal on the same queries, with paired significance tests.

PSC comes from the stored shuffles of this branch (``run_psc``); Base and CapCal come from the
per-query files of the Table 1 runs, passed with ``--capcal-runs``. Every comparison is paired on
identical queries, which is checked before any test. Tests are those of Table 1
(:mod:`reproduction.evaluation.significance`): paired t-test and bootstrap per dataset, Holm across
datasets, and a paired t-test over the dataset means.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from reproduction import paths
from reproduction.config import load_experiment
from reproduction.data.loaders import load_instances
from reproduction.data.registry import get_dataset
from reproduction.evaluation.significance import holm, paired_test
from reproduction.experiments.eval_psc import aggregate_rows, evaluate_aggregator
from reproduction.experiments.run_psc import run_dir_for
from reproduction.experiments.run_upstream import _measures
from reproduction.utils import get_logger, read_jsonl

log = get_logger(__name__)


def aligned(a: dict[str, float], b: dict[str, float], what: str) -> tuple[np.ndarray, np.ndarray]:
    """Scores of the same queries in the same order; refuses mismatched query sets."""
    if set(a) != set(b):
        raise ValueError(f"{what}: query sets differ ({len(set(a) ^ set(b))} queries in only one)")
    keys = sorted(a)
    return np.array([a[k] for k in keys]), np.array([b[k] for k in keys])


def compare(rows: list[dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, float] | None]:
    """Holm across datasets and the across-dataset test for one comparison.

    ``rows`` hold ``dataset`` plus the output of ``paired_test(first, second)``.
    """
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p"].tolist())
    across = paired_test(table["base"].to_numpy(), table["capcal"].to_numpy())
    return table, across


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", default="table5")
    parser.add_argument("--model", default="qwen3-0.6b")
    parser.add_argument("--variant", default="adaptive", help="CapCal variant of the Table 1 runs")
    parser.add_argument("--primary", default="borda", help="PSC aggregator used in the tests")
    parser.add_argument("--capcal-runs", type=Path, required=True,
                        help="Table 1 runs folder: <model>/<dataset>/<variant>/seed<seed>/per_query.jsonl")  # fmt: skip
    parser.add_argument("--scorer", choices=["pool", "standard"], default="pool")
    parser.add_argument("--metric", default="nDCG@10")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    cfg = load_experiment(args.experiment)
    rr, k, seed = cfg["reranking"], int(cfg["psc"]["k"]), int(cfg["reranking"]["seed"])
    measures = _measures(cfg["evaluation"]["measures"])
    paper_psc = cfg["paper"][args.model]["psc"]
    paper_t1 = load_experiment("table1")["paper"][args.model]
    aggregators = cfg["psc"]["aggregators"]
    key = f"{args.scorer}_{args.metric}"

    results, vs_capcal, vs_base = [], [], []
    for dataset in cfg["datasets"]:
        rows = list(
            read_jsonl(run_dir_for(cfg["name"], args.model, dataset, k, seed) / "shuffles.jsonl")
        )
        instances = load_instances(dataset, depth=int(rr["pool_depth"]), top_k=int(rr["depth"]),
                                   query_ids={r["query_id"] for r in rows})  # fmt: skip
        psc = {}
        for name in aggregators:
            _, per_query = evaluate_aggregator(instances, aggregate_rows(rows, name, k), measures)
            psc[name] = {r["query_id"]: r[key] for r in per_query}
        table1 = list(
            read_jsonl(
                args.capcal_runs
                / args.model
                / dataset
                / args.variant
                / f"seed{seed}"
                / "per_query.jsonl"
            )
        )
        base = {r["query_id"]: r[f"{args.scorer}_base_{args.metric}"] for r in table1}
        capcal = {r["query_id"]: r[f"{args.scorer}_capcal_{args.metric}"] for r in table1}

        primary = psc[args.primary]
        psc_v, capcal_v = aligned(primary, capcal, f"{dataset}: PSC vs CapCal")
        base_v, psc_v2 = aligned(base, primary, f"{dataset}: Base vs PSC")
        vs_capcal.append({"dataset": dataset, **paired_test(psc_v, capcal_v)})
        vs_base.append({"dataset": dataset, **paired_test(base_v, psc_v2)})

        ref = get_dataset(dataset).judgements_name
        results.append({
            "dataset": dataset,
            "paper base": paper_t1["base"][ref],
            "paper PSC": paper_psc[ref],
            "paper CapCal": paper_t1["capcal"][ref],
            "base": float(np.mean(list(base.values()))),
            **{f"PSC {n}": float(np.mean(list(psc[n].values()))) for n in aggregators},
            "CapCal": float(np.mean(list(capcal.values()))),
        })  # fmt: skip

    out = args.out or paths.results_root() / "tables" / "table5"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model}_{args.scorer}_{args.metric.replace('@', '')}"
    result_table = pd.DataFrame(results).set_index("dataset")
    sections = [f"### Table 5 | {args.model} | {args.scorer} scorer | {args.metric}\n",
                result_table.round(4).to_markdown()]  # fmt: skip
    for title, rows, first, second in (
        (f"CapCal minus PSC ({args.primary})", vs_capcal, "PSC", "CapCal"),
        (f"PSC ({args.primary}) minus Base", vs_base, "Base", "PSC"),
    ):
        table, across = compare(rows)
        table = table.rename(columns={"base": first, "capcal": second})
        sections += [f"\n### {title}\n", table.round(4).to_markdown(index=False),
                     f"\nAcross {across['n']} datasets: delta {across['delta']:+.4f}, 95% CI "
                     f"[{across['ci_low']:+.4f}, {across['ci_high']:+.4f}], p = {across['p']:.4f}, "
                     f"{across['wins']} wins, {across['losses']} losses."]  # fmt: skip
        table.to_csv(
            out / f"{stem}_{'capcal_vs_psc' if second == 'CapCal' else 'psc_vs_base'}.csv",
            index=False,
        )
    result_table.to_csv(out / f"{stem}.csv")
    (out / f"{stem}.tex").write_text(result_table.round(4).to_latex())
    text = "\n".join(sections) + "\n"
    (out / f"{stem}.md").write_text(text)
    print(text)
    log.info("tables written to %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
