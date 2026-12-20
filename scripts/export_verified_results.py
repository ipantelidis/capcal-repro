"""Regenerate the consolidated, previously verified aggregate exports; no model inference.

Run from the repository root: python scripts/export_verified_results.py
Dependencies: numpy and scipy (the project's analysis environment).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy import stats

MODELS = ("qwen3-1.7b", "qwen3-4b")
DATASETS = ("dl19", "dl20", "dl21", "dl22", "dl23", "covid", "climate-fever", "nfcorpus", "arguana", "fiqa")
LABELS = ("DL19", "DL20", "DL21", "DL22", "DL23", "COVID", "Clim.", "NF", "Argu.", "FiQA")
DL = ("dl19-qrels", "dl20-qrels", "dl21", "dl22-authors", "dl23-authors")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export_standard(results):
    directory = results / "tables/main_reproduction/aggregate"
    source = read_csv(directory / "all_runs.csv")
    selected = [r for r in source if r["model"] in MODELS and r["dataset"] in DATASETS and r["variant"] == "adaptive" and r["seed"] == "42" and r["scorer"] == "standard"]
    keys = [(r["model"], r["dataset"], r["system"]) for r in selected]
    if len(keys) != 40 or len(set(keys)) != 40:
        raise ValueError("Expected exactly 40 unique standard-protocol model/dataset/system records")
    lookup = {(r["model"], r["dataset"], r["system"]): r for r in selected}
    full, summary = [], []
    for model in MODELS:
        model_rows = []
        for dataset in DATASETS:
            b, c = (lookup[model, dataset, s] for s in ("base", "capcal"))
            if b["n_queries"] != c["n_queries"]:
                raise ValueError((model, dataset, "query counts differ"))
            base, capcal = float(b["nDCG@10"]), float(c["nDCG@10"])
            if not (0 <= base <= 1 and 0 <= capcal <= 1):
                raise ValueError((model, dataset, "invalid nDCG"))
            full.append(dict(model=model, dataset=dataset, scorer="standard", variant="adaptive", seed=42, n=int(b["n_queries"]), base=base, capcal=capcal, delta=capcal-base, evidence_level="aggregate_export", provenance="consolidation_provenance.json"))
            model_rows.append(full[-1])
        test = stats.ttest_rel([r["capcal"] for r in model_rows], [r["base"] for r in model_rows])
        summary.append(dict(model=model, datasets=10, base=mean(r["base"] for r in model_rows), capcal=mean(r["capcal"] for r in model_rows), delta=mean(r["delta"] for r in model_rows), p_dataset_paired_t=float(test.pvalue), evidence_level="aggregate_export", query_level_inference="incomplete; see results/VERIFICATION.md"))
        stem = f"{model}_adaptive_standard_seed42"
        columns = list(LABELS) + ["avg InD", "avg OOD"]
        matrix = []
        for system in ("base", "capcal"):
            values = [r[system] for r in model_rows]
            matrix.append([f"{system} (ours)", *values, mean(values[:5]), mean(values[5:])])
            matrix.extend([[f"{system} (paper)", *([""] * 12)], [f"{system} (Δ)", *([""] * 12)]])
        with (directory / (stem + ".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["", *columns]); writer.writerows(matrix)
        shown = [[r[0], *[f"{v:.4f}" if isinstance(v, float) else "-" for v in r[1:]]] for r in matrix]
        title = f"{model} | adaptive | standard BM25 inputs and full qrels | seed=42 | nDCG@10"
        note = "Reconstructed from existing aggregate exports, not new inference. Dataset means are complete; per-query evidence is incomplete. See [verification](../../../VERIFICATION.md)."
        markdown = f"### {title}\n\n{note}\n\n" + "| | " + " | ".join(columns) + " |\n|---|" + "---:|" * len(columns) + "\n"
        markdown += "\n".join("| " + " | ".join(r) + " |" for r in shown) + "\n"
        (directory / (stem + ".md")).write_text(markdown, encoding="utf-8")
        latex = "% Aggregate exports only; incomplete per-query evidence: results/VERIFICATION.md\n\\begin{tabular}{l" + "r" * len(columns) + "}\n\\toprule\n & " + " & ".join(columns) + " \\\\\n\\midrule\n"
        latex += "\n".join(" & ".join(r).replace("Δ", "$\\Delta$") + " \\\\" for r in shown)
        latex += "\n\\bottomrule\n\\end{tabular}\n"
        (directory / (stem + ".tex")).write_text(latex, encoding="utf-8")
    write_csv(directory / "added_sizes_standard.csv", full)
    write_csv(directory / "added_sizes_standard_summary.csv", summary)


def matrix_stats(counts):
    p = counts / counts.sum(axis=1, keepdims=True)
    return dict(tv=float(.5 * np.abs(p - .05).sum(axis=1).mean()), top1=float(p[0, 0]), n_rankings=int(counts[0].sum()))


def export_bias(results):
    directory = results / "tables/shuffled_position_bias/qwen3-0.6b"
    # This matches the established simulation's implementation, seed, and sample count.
    rng = np.random.default_rng(42)
    null = []
    for _ in range(200):
        ranks = rng.permuted(np.tile(np.arange(20), (3020, 1)), axis=1)
        counts = np.zeros((20, 20), dtype=np.int64)
        np.add.at(counts, (np.tile(np.arange(20), 3020), ranks.ravel()), 1)
        null.append(matrix_stats(counts)["tv"])
    comparison, per_dataset = [], []
    for system in ("base", "capcal"):
        summaries = json.loads((directory / f"{system}_summary.json").read_text())
        matrices = []
        for dataset in DL:
            counts = np.loadtxt(directory / f"{system}_{dataset}_counts.csv", delimiter=",", dtype=np.int64)
            summary = summaries[dataset]
            if counts.shape != (20, 20) or not np.all(counts.sum(axis=1) == summary["n_rankings"]) or not np.all(counts.sum(axis=0) == summary["n_rankings"]):
                raise ValueError((system, dataset, "invalid count matrix"))
            values = matrix_stats(counts)
            if not np.isclose(values["tv"], summary["tv"], atol=1e-12, rtol=0):
                raise ValueError((system, dataset, "summary disagrees"))
            per_dataset.append(dict(system=system, dataset=dataset, n_queries=summary["n_queries"], **values, kendall=summary["kendall"], tv_null_mean=summary["tv_null_mean"]))
            matrices.append(counts)
        rows = [r for r in per_dataset if r["system"] == system]
        if sum(r["n_queries"] for r in rows) != 302:
            raise ValueError("Expected the 302-query DL cohort")
        comparison.append(dict(system=system, aggregation="pooled_302_queries", n_queries=302, **matrix_stats(sum(matrices)), kendall=sum(r["kendall"] * r["n_queries"] for r in rows)/302, tv_null_mean=float(np.mean(null)), tv_null_p95=float(np.percentile(null, 95))))
        comparison.append(dict(system=system, aggregation="macro_five_datasets", n_queries=302, n_rankings=3020, tv=mean(r["tv"] for r in rows), top1=mean(r["top1"] for r in rows), kendall=mean(r["kendall"] for r in rows), tv_null_mean=mean(r["tv_null_mean"] for r in rows)))
    write_csv(directory / "comparison.csv", comparison)
    write_csv(directory / "comparison_per_dataset.csv", per_dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = parser.parse_args()
    export_standard(args.results_root)
    export_bias(args.results_root)
    print("Regenerated added-size standard aggregates and coverage-matched bias summaries; no inference.")


if __name__ == "__main__":
    main()
