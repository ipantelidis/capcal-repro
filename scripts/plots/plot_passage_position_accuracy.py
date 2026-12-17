"""Plot ArguAna top-1 accuracy by relevant-passage position from saved shuffles."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODELS = {"qwen3-0.6b": "Qwen3-0.6B", "qwen2.5-7b-instruct": "Qwen2.5-7B-Instruct"}
ORDERS = ("original", "seed1", "seed2", "seed3")
METHODS = {"base": ("Baseline", "#0072B2"), "capcal": ("CapCal", "#D55E00")}


def read_rows(path):
    rows = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            qid = row["query_id"]
            if qid in rows:
                raise ValueError(f"Duplicate query in {path}: {qid}")
            rows[qid] = row
    return rows


def observation(order, ranking, relevant, *, exclude_doc=None):
    if len(order) != 20 or len(set(order)) != 20:
        raise ValueError("Expected 20 distinct input passages")
    if sorted(ranking) != sorted(order):
        raise ValueError("Output ranking must be a complete permutation of the input")
    if exclude_doc == relevant:
        raise ValueError("Cannot exclude the judged relevant passage")
    ranking = [doc for doc in ranking if doc != exclude_doc]
    return order.index(relevant), int(ranking[0] == relevant)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("qrels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--remove-self", action="store_true",
                        help="Remove query IDs from saved output rankings; preserve original input positions")
    args = parser.parse_args()
    # Check that input position and output correctness are measured independently.
    toy = [str(i) for i in range(20)]
    assert observation(toy, list(reversed(toy)), "19") == (19, 1)
    assert observation(toy, list(reversed(toy)), "0") == (0, 0)
    assert observation(list(reversed(toy)), toy, "0") == (19, 1)
    assert observation(toy, toy, "1", exclude_doc="0") == (1, 1)
    assert observation(toy, toy, "0", exclude_doc="19") == (0, 1)
    assert observation(toy, toy, "2", exclude_doc="0") == (2, 0)

    gold = {}
    for line in args.qrels.read_text(encoding="utf-8").splitlines():
        qid, _, docid, grade = line.split()
        if int(grade) > 0:
            gold.setdefault(qid, set()).add(docid)
    if any(len(docs) != 1 for docs in gold.values()):
        raise ValueError("This accuracy measure requires one relevant passage per query")
    gold = {qid: next(iter(docs)) for qid, docs in gold.items()}

    inputs, rankings, complete_sets = {}, {}, []
    for model in MODELS:
        directory = args.run_root / model / "arguana-authors" / "adaptive"
        for name in ORDERS:
            inputs[model, name] = read_rows(directory / name / "candidate_order.jsonl")
            rankings[model, name] = read_rows(directory / name / "rankings.jsonl")
            meta = json.loads((directory / name / "order_study.json").read_text())
            expected_seed = None if name == "original" else int(name[-1])
            if meta != dict(order_seed=expected_seed, inference_seed=42,
                            query_cap=250, query_sample_seed=42):
                raise ValueError(f"Unexpected study settings: {directory / name}")
            complete_sets.append({q for q, r in rankings[model, name].items()
                                  if r["base_complete"] and r["capcal_complete"]})

    shared = set.intersection(*complete_sets)
    reference = next(iter(MODELS))
    eligible = sorted(q for q in shared if gold[q] in inputs[reference, "original"][q]["doc_ids"])
    if len(eligible) < 2:
        raise ValueError("Too few matched queries with their relevant passage in the input")
    n = len(eligible)
    exposures = np.zeros((n, 20), dtype=int)
    hits = {model: {method: np.zeros((n, 20), dtype=int) for method in METHODS} for model in MODELS}
    raw = []
    filtered_rows = []
    chance_totals = np.zeros(20)
    for i, qid in enumerate(eligible):
        original = inputs[reference, "original"][qid]["doc_ids"]
        for name in ORDERS[1:]:
            order = inputs[reference, name][qid]["doc_ids"]
            if sorted(order) != sorted(original):
                raise ValueError(f"Candidate set changed for {qid}")
            exposures[i, order.index(gold[qid])] += 1
            chance_totals[order.index(gold[qid])] += 1 / (20 - int(args.remove_self and qid in order))
            for model in MODELS:
                if inputs[model, name][qid]["doc_ids"] != order:
                    raise ValueError(f"Models received different input orders for {qid}")
                for method in METHODS:
                    ranking = rankings[model, name][qid][f"{method}_doc_ids"]
                    position, correct = observation(order, ranking, gold[qid],
                                                    exclude_doc=qid if args.remove_self else None)
                    hits[model][method][i, position] += correct
                    raw.append(dict(model=model, order=name, query_id=qid,
                                    position=position + 1, method=method, correct=correct))
                    if args.remove_self:
                        raw[-1].update(original_correct=int(ranking[0] == gold[qid]),
                                       remaining_candidates=len(order) - int(qid in order))
                if args.remove_self:
                    filtered_rows.append(dict(model=model, order=name, query_id=qid,
                                              original_input_doc_ids=order, **{
                                                  f"{method}_doc_ids": [doc for doc in rankings[model, name][qid][f"{method}_doc_ids"] if doc != qid]
                                                  for method in METHODS
                                              }))
    totals = exposures.sum(axis=0)
    assert exposures.sum() == n * 3 and np.all(totals > 0)
    # Resample whole queries so repeated shuffles of a query stay together.
    weights = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=2000)
    denominators = weights @ exposures
    summary = []
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6), sharey=True)
    fig.subplots_adjust(left=.075, right=.985, bottom=.25, top=.77, wspace=.12)
    title = "Position accuracy after removing query self-matches" if args.remove_self else "Does passage position affect ranking accuracy?"
    fig.suptitle(title, x=.075, y=.96, ha="left", fontsize=17, fontweight="bold")
    fig.text(.075, .895, "ArguAna · Relevant passage ranked first · Baseline versus adaptive CapCal", fontsize=12)
    fig.text(.075, .85, f"{n} matched queries × 3 shuffled orders = {n * 3} observations per model", fontsize=10, color=".35")
    positions = np.arange(1, 21)
    for ax, (model, label) in zip(axes, MODELS.items()):
        for method, (name, color) in METHODS.items():
            successes = hits[model][method].sum(axis=0)
            assert np.all(successes <= totals)
            accuracy = successes / totals
            boot = np.divide(weights @ hits[model][method], denominators,
                             out=np.full(denominators.shape, np.nan), where=denominators > 0)
            low, high = np.nanpercentile(boot, [2.5, 97.5], axis=0)
            ax.fill_between(positions, 100 * low, 100 * high, color=color, alpha=.12, linewidth=0)
            ax.plot(positions, 100 * accuracy, marker="o", markersize=4, linewidth=1.8,
                    label=name, color=color)
            for j in range(20):
                summary.append(dict(model=model, method=method, position=j + 1,
                                    observations=int(totals[j]), correct=int(successes[j]),
                                    accuracy=float(accuracy[j]), ci_low=float(low[j]), ci_high=float(high[j])))
        chance_label = "Random choice (~5.3%)" if args.remove_self else "Random choice (5%)"
        ax.plot(positions, 100 * chance_totals / totals, color=".5", linestyle="--", linewidth=1, label=chance_label)
        ax.set(title=label, xlim=(.5, 20.5), ylim=(0, 100), xticks=positions,
               xlabel="Relevant passage input position (1 = first, 20 = last)")
        ax.tick_params(axis="x", labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=".9")
        ax.set_axisbelow(True)
        ax.text(-.07, -.15, "n", transform=ax.transAxes, fontsize=8, color=".4")
        for p, count in zip(positions, totals):
            ax.text(p, -.15, str(count), transform=ax.get_xaxis_transform(),
                    ha="center", fontsize=7, color=".4")
    axes[0].set_ylabel("Top-1 accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .105), ncol=3, frameon=False)
    fig.text(.075, .075, "Bands: 95% query-bootstrap intervals. n: observations at each input position.", fontsize=9, color=".35")
    note = ("Self-matches removed from output rankings only. Input positions unchanged; models still saw the self-matches."
            if args.remove_self else f"Relevant passage absent from the top 20: {len(shared) - n}/{len(shared)} matched queries excluded. Random shuffles, not a controlled position sweep.")
    fig.text(.075, .04, note, fontsize=9, color=".35")
    args.output.mkdir(parents=True, exist_ok=True)
    suffix = "_self_removed" if args.remove_self else ""
    for extension in ("png", "svg"):
        fig.savefig(args.output / f"arguana_position_accuracy{suffix}.{extension}", dpi=180, facecolor="white")
    plt.close(fig)
    for filename, rows in [(f"arguana_position_accuracy{suffix}.csv", summary), (f"arguana_position_observations{suffix}.csv", raw)]:
        with (args.output / filename).open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.remove_self:
        with (args.output / "arguana_rankings_self_removed.jsonl").open("w", encoding="utf-8") as target:
            for row in filtered_rows:
                target.write(json.dumps(row) + "\n")
    print(json.dumps(dict(matched_queries=len(shared), eligible_queries=n,
                         observations_per_model=int(totals.sum()), counts_by_position=totals.tolist())))


if __name__ == "__main__":
    main()
