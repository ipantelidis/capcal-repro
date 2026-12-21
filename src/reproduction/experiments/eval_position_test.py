"""Evaluate the controlled position test offline: tables and the paper figure.

Reads the runs of :mod:`reproduction.experiments.run_position_test`, ranks every list with
each method of the config (``base`` = their single-step reader; ``capcal-*`` = one-step CapCal
with the placeholder prior), and writes:

* ``results/tables/<experiment>/per_position.csv``: model, method, position, nDCG@10 of the
  relevant passage (mean over queries, 95% bootstrap CI), top-1 rate, mean rank;
* ``results/tables/<experiment>/summary.{csv,md}``: per model and method, the mean over
  positions, worst and best position, their spread, a Friedman test for a position effect,
  and a paired t-test of CapCal against base on the per-query mean over positions;
* ``results/figures/<experiment>/position_test.{pdf,png,json}``: one panel per model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from reproduction import paths
from reproduction.analysis.position_test import (
    ndcg10_single,
    per_position,
    position_summary,
    rank_of,
)
from reproduction.config import load_experiment
from reproduction.evaluation.significance import paired_test
from reproduction.reranking.single_step import rank_identifiers
from reproduction.utils import get_logger

log = get_logger(__name__)

LABELS = {
    "first-zephyr-7b": "FIRST",
    "debiasfirst-zephyr-7b": "DebiasFirst",
    "zephyr-7b-beta": "Zephyr (untrained)",
}
COLORS = {"base": "#2a78d6", "capcal-adaptive": "#eb6834"}  # validated pair (dataviz skill)
MARKERS = {"base": "o", "capcal-adaptive": "s"}
METHOD_LABELS = {"base": "Single-step (FIRST reader)", "capcal-adaptive": "+ one-step CapCal"}


def load_runs(run_root: Path, model: str, datasets: list[str], template: str, seed: int):
    """``(cases, rows)`` pooled over datasets; query keys are ``dataset:query_id``."""
    cases, rows = {}, []
    for dataset in datasets:
        run_dir = run_root / model / dataset / template / f"seed{seed}"
        if not (run_dir / "manifest.json").exists():
            raise FileNotFoundError(f"{run_dir} has no finished run")
        for line in (run_dir / "cases.jsonl").read_text().splitlines():
            c = json.loads(line)
            cases[f"{dataset}:{c['query_id']}"] = c
        for line in (run_dir / "positions.jsonl").read_text().splitlines():
            r = json.loads(line)
            rows.append({**r, "key": f"{dataset}:{r['query_id']}", "dataset": dataset})
    return cases, rows


def ranks_by_method(
    cases: dict, rows: list[dict], methods: dict, n: int
) -> dict[str, dict[str, dict[int, int]]]:
    """``ranks[method][query_key][position]``: output rank of the relevant passage."""
    out: dict[str, dict[str, dict[int, int]]] = {m: {} for m in methods}
    for r in rows:
        real = {int(k): v for k, v in r["real"].items()}
        kept = {i: real[i] for i in r["kept"]}  # their reader: only the top-k tokens score
        prior = {int(k): v for k, v in cases[r["key"]]["prior"].items()}
        for method, alpha in methods.items():
            if alpha is None:
                order = rank_identifiers(kept, n).order
            else:
                order = rank_identifiers(kept, n, prior=prior, alpha=alpha).order
            out[method].setdefault(r["key"], {})[r["position"]] = rank_of(order, r["position"])
    for method, ranks in out.items():
        incomplete = [q for q, by_pos in ranks.items() if len(by_pos) != n]
        if incomplete:
            raise ValueError(f"{method}: {len(incomplete)} queries miss positions")
    return out


def query_means(ranks: dict[str, dict[int, int]]) -> dict[str, float]:
    return {q: float(np.mean([ndcg10_single(x) for x in by.values()])) for q, by in ranks.items()}


def paper_style(plt) -> None:
    """Serif, small type, thin axes: sized for a two-column paper."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Linux Libertine O", "Libertinus Serif", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    })  # fmt: skip


def plot(per_pos: pd.DataFrame, models: list[str], methods: list[str], n: int, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paper_style(plt)
    fig, axes = plt.subplots(1, len(models), figsize=(7.0, 2.15), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(1, n + 1)
    for ax, model in zip(axes, models, strict=True):
        for method in methods:
            d = per_pos[(per_pos.model == model) & (per_pos.method == method)].sort_values(
                "position"
            )
            ax.fill_between(x, d["ci_low"], d["ci_high"], color=COLORS[method], alpha=0.15,
                            linewidth=0)  # fmt: skip
            ax.plot(x, d["nDCG@10"], color=COLORS[method], marker=MARKERS[method],
                    markersize=3, linewidth=1.4, label=METHOD_LABELS[method])  # fmt: skip
        ax.set_title(LABELS.get(model, model), pad=4)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlim(0.5, n + 0.5)
        ax.set_xlabel("Input position of the relevant passage")
        ax.grid(axis="y", color="#d9d9d6", linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("nDCG@10")
    axes[0].set_ylim(0, 1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(methods), frameon=False,
               bbox_to_anchor=(0.5, 1.02))  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", default="rq6-position")
    parser.add_argument("--runs", default=None, help="run folder (default: experiment name)")
    args = parser.parse_args(argv)

    cfg = load_experiment(args.experiment)
    rr, n = cfg["reranking"], int(cfg["test"]["n"])
    methods = dict(cfg["methods"])
    run_root = paths.results_root() / "runs" / (args.runs or cfg["name"])
    table_dir = paths.results_root() / "tables" / cfg["name"]
    table_dir.mkdir(parents=True, exist_ok=True)

    per_pos_rows, summary_rows = [], []
    for model in cfg["models"]:
        cases, rows = load_runs(run_root, model, cfg["datasets"], rr["template"], int(rr["seed"]))
        ranks = ranks_by_method(cases, rows, methods, n)
        base_means = query_means(ranks["base"])
        keys = sorted(base_means)
        for method, by_query in ranks.items():
            pp = per_position(by_query, n)
            per_pos_rows += [{"model": model, "method": method, **r} for r in pp]
            row = {"model": model, "method": method, "queries": len(by_query),
                   **position_summary(pp, by_query, n)}  # fmt: skip
            if method != "base":
                means = query_means(by_query)
                test = paired_test(
                    np.array([base_means[k] for k in keys]), np.array([means[k] for k in keys])
                )
                row.update(delta_vs_base=test["delta"], p_vs_base=test["p"])
            summary_rows.append(row)
        log.info("%s: %d queries", model, len(base_means))

    per_pos = pd.DataFrame(per_pos_rows)
    summary = pd.DataFrame(summary_rows)
    per_pos.to_csv(table_dir / "per_position.csv", index=False)
    summary.to_csv(table_dir / "summary.csv", index=False)
    cols = ["model", "method", "queries", "mean", "worst_position", "min", "best_position",
            "max", "spread", "friedman_p", "delta_vs_base", "p_vs_base"]  # fmt: skip
    text = (
        f"### Controlled position test | nDCG@10 of the relevant passage, {n} positions\n\n"
        + summary[cols].round(4).to_markdown(index=False)
        + "\n"
    )
    (table_dir / "summary.md").write_text(text)
    print(text)

    fig_path = paths.results_root() / "figures" / cfg["name"] / "position_test"
    shown = [m for m in COLORS if m in methods]
    plot(per_pos, list(cfg["models"]), shown, n, fig_path)
    fig_path.with_suffix(".json").write_text(
        json.dumps(per_pos[per_pos.method.isin(shown)].to_dict("records"), indent=1)
    )
    print(f"tables in {table_dir}, figure at {fig_path}.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
