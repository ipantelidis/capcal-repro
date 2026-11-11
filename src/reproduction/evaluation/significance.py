"""Is CapCal better than the uncalibrated baseline? Paired tests on existing per-query files.

The method is deterministic, so repeating seeds gives no variance estimate. Uncertainty comes
from the queries instead:

* per dataset: paired t-test over queries, a seeded bootstrap interval for the mean difference,
  and Holm correction across the datasets of a table;
* across datasets: paired t-test over the dataset means (n = number of datasets).

No model is run; the input is ``per_query.jsonl`` of each run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from reproduction import paths

METRIC = "nDCG@10"
AUTHORS_POOLS = [
    "dl19-qrels", "dl20-qrels", "dl21", "dl22", "dl23",
    "covid", "climate-fever", "nfcorpus", "arguana", "fiqa",
]  # fmt: skip
BM25_POOLS = [
    "dl19", "dl20", "dl21", "dl22", "dl23",
    "covid", "climate-fever", "nfcorpus", "arguana", "fiqa",
]  # fmt: skip
EXACT_POOLS = [
    "dl19-qrels", "dl20-qrels", "dl21", "dl22-authors", "dl23-authors",
    "covid-authors", "climate-fever-authors", "nfcorpus-authors", "arguana-authors", "fiqa",
]  # fmt: skip
# Name -> (datasets, scorer): the paper's setting and the one with real first-stage pools.
SETTINGS = {
    "authors": (AUTHORS_POOLS, "pool"),
    "exact": (EXACT_POOLS, "pool"),
    "standard": (BM25_POOLS, "standard"),
}


def bootstrap_ci(
    diffs: np.ndarray, *, n_resamples: int = 10_000, level: float = 0.95, seed: int = 42
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``diffs``."""
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    means = diffs[indices].mean(axis=1)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return float(low), float(high)


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order."""
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def paired_test(base: np.ndarray, capcal: np.ndarray) -> dict[str, float]:
    """Paired comparison of two aligned per-query score arrays."""
    diffs = capcal - base
    low, high = bootstrap_ci(diffs)
    # A t-test on all-zero differences is undefined: the systems are identical, so p = 1.
    p_value = float(stats.ttest_rel(capcal, base).pvalue) if np.any(diffs) else 1.0
    return {
        "n": len(diffs),
        "base": float(base.mean()),
        "capcal": float(capcal.mean()),
        "delta": float(diffs.mean()),
        "ci_low": low,
        "ci_high": high,
        "p": p_value,
        "wins": int((diffs > 0).sum()),
        "losses": int((diffs < 0).sum()),
    }


def load_scores(run_dir: Path, scorer: str, metric: str = METRIC) -> tuple[np.ndarray, np.ndarray]:
    rows = [json.loads(line) for line in (run_dir / "per_query.jsonl").read_text().splitlines()]
    base = np.array([r[f"{scorer}_base_{metric}"] for r in rows])
    capcal = np.array([r[f"{scorer}_capcal_{metric}"] for r in rows])
    return base, capcal


def analyse(
    runs_root: Path, model: str, variant: str, seed: int, datasets: list[str], scorer: str
) -> tuple[pd.DataFrame, dict[str, float] | None]:
    """Per-dataset table for the runs that exist, plus the test across datasets if all exist."""
    rows = []
    for dataset in datasets:
        run_dir = runs_root / model / dataset / variant / f"seed{seed}"
        if (run_dir / "per_query.jsonl").exists():
            rows.append({"dataset": dataset, **paired_test(*load_scores(run_dir, scorer))})
    table = pd.DataFrame(rows)
    if table.empty:
        return table, None
    table["p_holm"] = holm(table["p"].tolist())
    if len(table) < len(datasets):
        return table, None
    across = paired_test(table["base"].to_numpy(), table["capcal"].to_numpy())
    return table, across


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default="table1", help="folder under results/runs")
    parser.add_argument("--model", default="qwen3-0.6b")
    parser.add_argument("--variant", default="fixed-2.0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    runs_root = paths.results_root() / "runs" / args.runs
    out_dir = paths.results_root() / "tables" / f"{args.runs}-significance"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (datasets, scorer) in SETTINGS.items():
        table, across = analyse(runs_root, args.model, args.variant, args.seed, datasets, scorer)
        if table.empty:
            print(f"no runs for setting {name}")
            continue
        title = f"{args.model} | {args.variant} | {name} (scorer={scorer}) | {METRIC}"
        lines = [f"### {title}", "", table.round(4).to_markdown(index=False)]
        if across is not None:
            lines += [
                "",
                f"Across {across['n']} datasets: delta {across['delta']:+.4f}, "
                f"95% CI [{across['ci_low']:+.4f}, {across['ci_high']:+.4f}], "
                f"p = {across['p']:.4f}, {across['wins']} wins, {across['losses']} losses.",
            ]
        text = "\n".join(lines)
        print(f"\n{text}")
        stem = f"{args.model}_{args.variant}_{name}"
        table.to_csv(out_dir / f"{stem}.csv", index=False)
        (out_dir / f"{stem}.md").write_text(text + "\n")
    print(f"\ntables written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
