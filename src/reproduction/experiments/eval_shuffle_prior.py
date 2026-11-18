"""Evaluate the shuffle prior offline against CapCal's placeholder prior (RQ6 proposal).

Reads the shuffled-list runs of :mod:`reproduction.experiments.run_shuffle_prior`, estimates
the priors leave-one-dataset-out (:mod:`reproduction.analysis.shuffle_prior`), and re-ranks
two existing sets of runs with four methods (``base``, ``placeholder``, ``shuffle-subtract``,
``shuffle-divide``), without the GPU:

* the RQ6 main runs (authors' candidate lists, DL19-DL23): pool nDCG@10 per dataset, paired
  t-tests against base with Holm across datasets, and a paired t-test over dataset means;
* the controlled position test: nDCG@10 per position, spread, Friedman test, paired t-test
  against base on per-query means.

Writes ``results/tables/<experiment>/`` and ``results/figures/<experiment>/`` (priors and
position curves).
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
from reproduction.analysis.shuffle_prior import (
    ABLATION,
    ESTIMATORS,
    METHODS,
    estimate_prior,
    leave_one_out,
    rank_with,
    total_variation,
)
from reproduction.config import load_experiment
from reproduction.data.loaders import load_instances
from reproduction.evaluation.metrics import per_query_metrics
from reproduction.evaluation.significance import holm, paired_test
from reproduction.experiments.eval_position_test import LABELS, load_runs, paper_style
from reproduction.experiments.run_upstream import _measures
from reproduction.experiments.upstream import identifiers_to_positions
from reproduction.utils import get_logger

log = get_logger(__name__)

COLORS = {"base": "#2a78d6", "placeholder": "#eb6834", "shuffle-subtract": "#1baf7a",
          "shuffle-divide": "#eda100"}  # fmt: skip  # validated, fixed order (dataviz skill)
MARKERS = {"base": "o", "placeholder": "s", "shuffle-subtract": "^", "shuffle-divide": "D"}
METHOD_LABELS = {
    "base": "No calibration",
    "placeholder": "Placeholder prior (CapCal)",
    "shuffle-subtract": "Shuffle prior, subtract",
    "shuffle-divide": "Shuffle prior, divide (PriDe)",
}


def _ints(d: dict) -> dict[int, float]:
    return {int(k): float(v) for k, v in d.items()}


def load_shuffle_samples(
    run_root: Path, model: str, datasets: list[str], template: str, seed: int
) -> dict[str, list[dict[int, float]]]:
    """Per dataset, the full letter distribution of every shuffled list."""
    out = {}
    for dataset in datasets:
        run_dir = run_root / model / dataset / template / f"seed{seed}"
        if not (run_dir / "manifest.json").exists():
            raise FileNotFoundError(f"{run_dir} has no finished run")
        out[dataset] = [
            _ints(json.loads(line)["real"])
            for line in (run_dir / "shuffles.jsonl").read_text().splitlines()
        ]
    return out


def priors_for(samples: dict, n: int) -> dict[str, dict[str, dict[int, float]]]:
    """``priors[estimator][held_out]``, plus ``"all"`` (every dataset) for reporting."""
    out = {}
    for est in ESTIMATORS:
        out[est] = leave_one_out(samples, n, est)
        out[est]["all"] = estimate_prior((s for v in samples.values() for s in v), n, est)
    return out


def shuffle_priors(priors: dict, held_out: str) -> dict[str, dict[int, float]]:
    return {est: priors[est][held_out] for est in ESTIMATORS}


# ---------------------------------------------------------------------------- main runs
def main_specs(alpha) -> list[tuple[str, str, object]]:
    """``(name, method, alpha)`` of the compared methods, then the ablation variants."""
    return [(m, m, alpha) for m in METHODS] + list(ABLATION)


def eval_main(cfg: dict, model: str, priors: dict, n: int, alpha) -> tuple[pd.DataFrame, list]:
    """Per-dataset pool nDCG@10 of every method (and ablation variant) on the main runs."""
    ev = cfg["evaluation"]["main"]
    measures = _measures(["nDCG@10"])
    root = paths.results_root() / "runs" / ev["runs"]
    specs = main_specs(alpha)
    rows, mismatches = [], []
    for dataset, held_out in ev["datasets"].items():
        run_dir = root / model / dataset / ev["variant"] / "seed42"
        if not (run_dir / "rankings.jsonl").exists():
            log.warning("%s: no run for %s, skipped", model, dataset)
            continue
        recs = {
            r["query_id"]: r
            for r in map(json.loads, (run_dir / "rankings.jsonl").read_text().splitlines())
        }
        instances = [i for i in load_instances(dataset, depth=100, top_k=n) if i.query_id in recs]
        sp = shuffle_priors(priors, held_out)
        scores = {}
        for name, method, a in specs:
            orders = []
            for inst in instances:
                r = recs[inst.query_id]
                ranking = rank_with(
                    method, _ints(r["real"]), len(inst), placeholder_prior=_ints(r["prior"]),
                    shuffle_priors=sp, alpha=a,
                )  # fmt: skip
                stored = {"base": "base_identifiers", "placeholder": "capcal_identifiers"}
                if name in stored and ranking.order != r[stored[name]]:
                    mismatches.append((model, dataset, name, inst.query_id))
                orders.append(identifiers_to_positions(ranking.order, len(inst)))
            pq = per_query_metrics(instances, orders, measures=measures, pool="candidates")
            scores[name] = np.array([pq[i.query_id]["nDCG@10"] for i in instances])
        for name, _, _ in specs:
            row = {"model": model, "dataset": dataset, "method": name,
                   "queries": len(instances), "nDCG@10": float(scores[name].mean())}  # fmt: skip
            if name != "base":
                t = paired_test(scores["base"], scores[name])
                row.update(delta=t["delta"], p=t["p"])
            rows.append(row)
    table = pd.DataFrame(rows)
    for name, _, _ in specs[1:]:
        mask = (table.model == model) & (table.method == name)
        table.loc[mask, "p_holm"] = holm(table.loc[mask, "p"].tolist())
    return table, mismatches


def main_summary(table: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Per model and method: mean over datasets, paired tests over dataset means."""
    rows = []
    for model in table.model.unique():
        t = table[table.model == model]
        base = t[t.method == "base"].set_index("dataset")["nDCG@10"]
        place = t[t.method == "placeholder"].set_index("dataset")["nDCG@10"].loc[base.index]
        for name in names:
            vals = t[t.method == name].set_index("dataset")["nDCG@10"].loc[base.index]
            row = {"model": model, "method": name, "datasets": len(vals),
                   "mean nDCG@10": float(vals.mean())}  # fmt: skip
            if name != "base":
                tb = paired_test(base.to_numpy(), vals.to_numpy())
                row.update({"vs base": tb["delta"], "p vs base": tb["p"],
                            "datasets sig. (Holm)": int((t[t.method == name].p_holm < 0.05).sum())})  # fmt: skip
            if name not in ("base", "placeholder"):
                tp = paired_test(place.to_numpy(), vals.to_numpy())
                row.update({"vs placeholder": tp["delta"], "p vs placeholder": tp["p"]})
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------ position test
def eval_position(cfg: dict, model: str, priors: dict, n: int, alpha):
    ev = cfg["evaluation"]["position"]
    root = paths.results_root() / "runs" / ev["runs"]
    cases, rows = load_runs(root, model, list(ev["datasets"]), cfg["reranking"]["template"], 42)
    ranks: dict[str, dict[str, dict[int, int]]] = {m: {} for m in METHODS}
    for r in rows:
        real = _ints(r["real"])
        kept = {i: real[i] for i in r["kept"]}
        sp = shuffle_priors(priors, ev["datasets"][r["dataset"]])
        placeholder = _ints(cases[r["key"]]["prior"])
        for method in METHODS:
            order = rank_with(method, kept, n, placeholder_prior=placeholder,
                              shuffle_priors=sp, alpha=alpha).order  # fmt: skip
            ranks[method].setdefault(r["key"], {})[r["position"]] = rank_of(order, r["position"])
    per_pos, summary = [], []
    base_means = {
        q: np.mean([ndcg10_single(x) for x in b.values()]) for q, b in ranks["base"].items()
    }
    keys = sorted(base_means)
    for method, by_query in ranks.items():
        pp = per_position(by_query, n)
        per_pos += [{"model": model, "method": method, **x} for x in pp]
        row = {"model": model, "method": method, "queries": len(by_query),
               **position_summary(pp, by_query, n)}  # fmt: skip
        if method != "base":
            means = {
                q: np.mean([ndcg10_single(x) for x in b.values()]) for q, b in by_query.items()
            }
            t = paired_test(
                np.array([base_means[k] for k in keys]), np.array([means[k] for k in keys])
            )
            row.update(delta_vs_base=t["delta"], p_vs_base=t["p"])
        summary.append(row)
    return per_pos, summary


# ---------------------------------------------------------------------------------- plots
def plot_priors(prior_rows: pd.DataFrame, models: list[str], n: int, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paper_style(plt)
    # Own y-axis per panel: Zephyr's B peak would flatten the other two.
    fig, axes = plt.subplots(1, len(models), figsize=(7.0, 2.0), sharey=False)
    x = np.arange(1, n + 1)
    series = [("placeholder", "Placeholder prompt (CapCal)", COLORS["placeholder"], "s"),
              ("shuffle", "Shuffled real passages", COLORS["shuffle-subtract"], "^")]  # fmt: skip
    for ax, model in zip(np.atleast_1d(axes), models, strict=True):
        d = prior_rows[prior_rows.model == model]
        for kind, label, color, marker in series:
            y = d[d.kind == kind].sort_values("letter")["prob"].to_numpy()
            ax.plot(x, y, color=color, marker=marker, markersize=3, linewidth=1.4, label=label)
        ax.axhline(1 / n, color="#8a8a86", linewidth=0.8, linestyle="--", label="Uniform")
        ax.set_title(LABELS.get(model, model), pad=4)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xticklabels(["A", "E", "J", "O", "T"])
        ax.set_xlim(0.5, n + 0.5)
        ax.set_xlabel("Identifier (input position)")
        ax.grid(axis="y", color="#d9d9d6", linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Prior probability")
    for ax in np.atleast_1d(axes):
        ax.set_ylim(bottom=0)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03)
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.2)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_positions(per_pos: pd.DataFrame, models: list[str], n: int, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paper_style(plt)
    fig, axes = plt.subplots(1, len(models), figsize=(7.0, 2.2), sharey=True)
    x = np.arange(1, n + 1)
    for ax, model in zip(np.atleast_1d(axes), models, strict=True):
        for method in METHODS:
            d = per_pos[(per_pos.model == model) & (per_pos.method == method)].sort_values(
                "position"
            )
            ax.plot(x, d["nDCG@10"], color=COLORS[method], marker=MARKERS[method], markersize=2.6,
                    linewidth=1.2, label=METHOD_LABELS[method])  # fmt: skip
        ax.set_title(LABELS.get(model, model), pad=4)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlim(0.5, n + 0.5)
        ax.set_xlabel("Input position of the relevant passage")
        ax.grid(axis="y", color="#d9d9d6", linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel("nDCG@10")
    first.set_ylim(0, 1)
    handles, labels = first.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03)
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", default="rq6-prior")
    parser.add_argument("--runs", default=None, help="shuffle run folder (default: experiment)")
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args(argv)
    cfg = load_experiment(args.experiment)
    if args.models:
        cfg["models"] = args.models
    rr, sh, ev = cfg["reranking"], cfg["shuffle"], cfg["evaluation"]
    n, alpha = int(sh["n"]), ev["alpha"]
    run_root = paths.results_root() / "runs" / (args.runs or cfg["name"])
    out_name = args.runs or cfg["name"]
    table_dir = paths.results_root() / "tables" / out_name
    fig_dir = paths.results_root() / "figures" / out_name
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    prior_rows, bias_rows, main_tables, pos_rows, pos_summary, mismatches = [], [], [], [], [], []
    for model in cfg["models"]:
        samples = load_shuffle_samples(
            run_root, model, sh["datasets"], rr["template"], int(rr["seed"])
        )
        priors = priors_for(samples, n)
        # Placeholder prior, averaged over the main runs' queries, for comparison only.
        placeholder = []
        main_root = paths.results_root() / "runs" / ev["main"]["runs"] / model
        for dataset in ev["main"]["datasets"]:
            f = main_root / dataset / ev["main"]["variant"] / "seed42" / "rankings.jsonl"
            if f.exists():  # the DL runs are enough for the figure; BEIR runs may still be pending
                placeholder += [
                    _ints(json.loads(line)["prior"]) for line in f.read_text().splitlines()
                ]
        place_mean = estimate_prior(placeholder, n, "arithmetic")
        for i in range(1, n + 1):
            prior_rows.append(
                {"model": model, "kind": "placeholder", "letter": i, "prob": place_mean[i]}
            )
            prior_rows.append({"model": model, "kind": "shuffle", "letter": i,
                               "prob": priors["arithmetic"]["all"][i]})  # fmt: skip
        bias_rows.append({
            "model": model, "TV placeholder": total_variation(place_mean, n),
            "TV shuffle (arithmetic)": total_variation(priors["arithmetic"]["all"], n),
            "TV shuffle (geometric)": total_variation(priors["geometric"]["all"], n),
            "top shuffle letters": ", ".join(
                f"{chr(64 + i)} {p:.2f}" for i, p in
                sorted(priors["arithmetic"]["all"].items(), key=lambda kv: -kv[1])[:3]),
            "top placeholder letters": ", ".join(
                f"{chr(64 + i)} {p:.2f}" for i, p in sorted(place_mean.items(), key=lambda kv: -kv[1])[:3]),
        })  # fmt: skip
        table, mm = eval_main(cfg, model, priors, n, alpha)
        main_tables.append(table)
        mismatches += mm
        pp, ps = eval_position(cfg, model, priors, n, alpha)
        pos_rows += pp
        pos_summary += ps
        log.info("%s done", model)

    if mismatches:
        log.warning(
            "%d rankings differ from the stored ones, e.g. %s", len(mismatches), mismatches[:3]
        )
    main_table = pd.concat(main_tables, ignore_index=True)
    summary = main_summary(main_table, list(METHODS))
    ablation = main_summary(main_table, ["base", *(name for name, _, _ in ABLATION)])
    bias = pd.DataFrame(bias_rows)
    pos_sum = pd.DataFrame(pos_summary)
    pd.DataFrame(prior_rows).to_csv(table_dir / "priors.csv", index=False)
    bias.to_csv(table_dir / "prior_bias.csv", index=False)
    main_table.to_csv(table_dir / "main_per_dataset.csv", index=False)
    summary.to_csv(table_dir / "main_summary.csv", index=False)
    ablation.to_csv(table_dir / "main_ablation.csv", index=False)
    pd.DataFrame(pos_rows).to_csv(table_dir / "position_per_position.csv", index=False)
    pos_sum.to_csv(table_dir / "position_summary.csv", index=False)
    cols = ["model", "method", "mean", "spread", "worst_position", "best_position",
            "friedman_p", "delta_vs_base", "p_vs_base"]  # fmt: skip
    text = "\n\n".join([
        "### Priors: distance from uniform (total variation)\n\n" + bias.round(3).to_markdown(index=False),
        "### RQ6 main runs, pool nDCG@10, mean over datasets\n\n" + summary.round(4).to_markdown(index=False),
        "### Ablation: prior vs correction (main runs)\n\n" + ablation.round(4).to_markdown(index=False),
        "### Controlled position test, nDCG@10 of the relevant passage\n\n"
        + pos_sum[cols].round(4).to_markdown(index=False),
        f"Stored-ranking mismatches (base / placeholder recomputed): {len(mismatches)}",
    ]) + "\n"  # fmt: skip
    (table_dir / "summary.md").write_text(text)
    print(text)
    plot_priors(pd.DataFrame(prior_rows), list(cfg["models"]), n, fig_dir / "priors")
    plot_positions(pd.DataFrame(pos_rows), list(cfg["models"]), n, fig_dir / "position_test")
    print(f"tables in {table_dir}, figures in {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
