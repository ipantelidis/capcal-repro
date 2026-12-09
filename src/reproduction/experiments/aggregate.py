"""Collect run directories into Table-1-shaped tables.

    python -m reproduction.experiments.aggregate --experiment table1
    python -m reproduction.experiments.aggregate --experiment table1 --scorer standard --format latex

Reads every ``results/runs/<experiment>/<model>/<dataset>/<variant>/seed<seed>/metrics.json``,
prints one block per (model, variant) with nDCG@10 for Base and CapCal on every dataset,
the in-domain / out-of-domain averages, the paper's numbers and the difference, and writes
the same tables as CSV / Markdown / LaTeX under ``results/tables/``. Missing cells are
shown as ``-`` so the progress of a running experiment is visible at a glance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from reproduction import paths
from reproduction.config import load_experiment
from reproduction.data.registry import get_dataset, paper_order

METRIC = "nDCG@10"


def collect(experiment: str) -> pd.DataFrame:
    """One row per (model, dataset, variant, seed, scorer, system) with the metric value."""
    rows: list[dict[str, Any]] = []
    root = paths.results_root() / "runs" / experiment
    for metrics_file in sorted(root.glob("*/*/*/seed*/metrics.json")):
        m = json.loads(metrics_file.read_text())
        for scorer in ("standard", "pool"):
            for system in ("base", "capcal"):
                rows.append(
                    {
                        "model": m["model"],
                        "dataset": m["dataset"],
                        "variant": m["variant"],
                        "seed": m["seed"],
                        "scorer": scorer,
                        "system": system,
                        "n_queries": m["n_queries"],
                        "seconds_per_query": m["seconds_per_query"],
                        METRIC: m["metrics"][scorer][system][METRIC],
                    }
                )
    return pd.DataFrame(rows)


def _averages(values: dict[str, float | None]) -> tuple[float | None, float | None]:
    """Mean over the in-domain and the out-of-domain columns; None unless every column has a value."""

    def mean(in_domain: bool) -> float | None:
        group = [v for d, v in values.items() if get_dataset(d).in_domain == in_domain]
        if not group or any(v is None for v in group):
            return None
        return sum(group) / len(group)

    return mean(True), mean(False)


def table_for(
    df: pd.DataFrame,
    exp: dict[str, Any],
    model: str,
    variant: str,
    scorer: str,
    seed: int,
    datasets: list[str] | None = None,
) -> pd.DataFrame:
    """Rows: ours base / paper base / Δ, ours capcal / paper capcal / Δ. Columns: datasets + averages.

    ``datasets`` defaults to the paper's ten; alternative pools such as ``dl19-qrels`` are
    compared with the paper column of the dataset whose judgements they share.
    """
    sub = df[
        (df.model == model) & (df.variant == variant) & (df.scorer == scorer) & (df.seed == seed)
    ]
    datasets = datasets or [d.name for d in paper_order()]
    paper = exp.get("paper", {}).get(model, {})
    paper = paper.get(variant, paper)  # per-variant paper rows (Tables 3, 4), else per model
    out: dict[str, dict[str, float | None]] = {}
    for system in ("base", "capcal"):
        ours = {d: None for d in datasets}
        for _, r in sub[sub.system == system].iterrows():
            if r.dataset in ours:
                ours[r.dataset] = float(r[METRIC])
        ref = {d: paper.get(system, {}).get(get_dataset(d).judgements_name) for d in datasets}
        delta = {
            d: (ours[d] - ref[d]) if ours[d] is not None and ref[d] is not None else None
            for d in datasets
        }
        for label, values in (
            (f"{system} (ours)", ours),
            (f"{system} (paper)", ref),
            (f"{system} (Δ)", delta),
        ):
            ind, ood = _averages(values)
            out[label] = {**values, "avg InD": ind, "avg OOD": ood}
    table = pd.DataFrame(out).T
    table.columns = [_column_name(c) if c in datasets else c for c in table.columns]
    return table


def _column_name(dataset: str) -> str:
    spec = get_dataset(dataset)
    return spec.paper_name if spec.pool == "bm25" else f"{spec.paper_name} ({spec.pool})"


def _fmt(table: pd.DataFrame) -> pd.DataFrame:
    return table.map(lambda v: "-" if v is None or pd.isna(v) else f"{v:.4f}")


def render(table: pd.DataFrame, fmt: str) -> str:
    shown = _fmt(table)
    if fmt == "markdown":
        return shown.to_markdown()
    if fmt == "latex":
        return shown.to_latex(escape=True)
    if fmt == "csv":
        return table.to_csv()
    raise ValueError(fmt)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--experiment", default="table1")
    parser.add_argument("--scorer", choices=["standard", "pool", "both"], default="both")
    parser.add_argument("--format", choices=["markdown", "latex", "csv"], default="markdown")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="columns to show (default: the paper's ten); e.g. dl19-qrels dl20-qrels",
    )
    parser.add_argument(
        "--runs",
        default=None,
        help="run folder name under results/runs (default: the experiment name; e.g. table1-limit5 for smoke runs)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="directory for the table files (default: descriptive experiment directory under results/tables)",
    )
    args = parser.parse_args(argv)

    exp = load_experiment(args.experiment)
    seed = args.seed if args.seed is not None else int(exp["reranking"]["seed"])
    runs_name = args.runs or exp["name"]
    df = collect(runs_name)
    if df.empty:
        print(f"no runs found under {paths.results_root() / 'runs' / runs_name}")
        return 1
    out_dir = args.out or paths.tables_dir(runs_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "all_runs.csv", index=False)

    scorers = ["standard", "pool"] if args.scorer == "both" else [args.scorer]
    for model in exp["models"]:
        for variant in exp["variants"]:
            if df[(df.model == model) & (df.variant == variant)].empty:
                continue
            for scorer in scorers:
                table = table_for(df, exp, model, variant, scorer, seed, args.datasets)
                title = f"{exp['name']} | {model} | {variant} | scorer={scorer} | seed={seed} | {METRIC}"
                print(f"\n### {title}\n")
                print(render(table, args.format))
                stem = f"{model}_{variant}_{scorer}_seed{seed}"
                (out_dir / f"{stem}.csv").write_text(render(table, "csv"))
                (out_dir / f"{stem}.md").write_text(f"### {title}\n\n{render(table, 'markdown')}\n")
                (out_dir / f"{stem}.tex").write_text(render(table, "latex"))
    timing = df.drop_duplicates(["model", "dataset", "variant", "seed"])[
        ["model", "dataset", "variant", "n_queries", "seconds_per_query"]
    ]
    print("\n### timing (seconds per query per variant)\n")
    print(timing.to_markdown(index=False))
    print(f"\ntables written to {out_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
