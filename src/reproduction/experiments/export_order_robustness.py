"""Export the matched candidate-order study as a CSV for the PNG figures."""

import argparse
import csv
import math
import sys
from pathlib import Path
from statistics import mean, stdev

from reproduction.experiments.capcal_order_study import bootstrap_ci, load_order_conditions


MODELS = ("qwen3-0.6b", "qwen2.5-7b-instruct", "qwen3-8b")
DATASETS = ("dl19-qrels", "dl20-qrels", "dl21", "dl22", "dl23", "covid-authors",
            "climate-fever-authors", "nfcorpus-authors", "arguana-authors", "fiqa")
COMMON = "common_seeds_1_to_3"
SCORERS = ("standard", "pool")
CORE_ORDERS = ("original", "seed1", "seed2", "seed3")
COLUMNS = (
    "model", "dataset", "scorer", "design", "status", "matched_models", "input_queries",
    "paired_queries", "excluded_queries", "shuffle_count", "min_changed_orders",
    "original_baseline", "original_capcal", "original_gain", "original_gain_ci_low", "original_gain_ci_high",
    "shuffled_baseline", "shuffled_capcal", "shuffled_gain", "shuffled_gain_ci_low", "shuffled_gain_ci_high",
    "gain_change", "gain_change_ci_low", "gain_change_ci_high", "seed_gain_sd",
    "seed1_gain", "seed2_gain", "seed3_gain", "seed4_gain", "seed5_gain",
)


def result_rows(label, conditions, queries, *, resamples):
    original = conditions["original"][0]
    shuffles = [orders for name, (orders, _) in conditions.items() if name != "original"]
    counts = dict(input_queries=len(original), paired_queries=len(queries),
                  excluded_queries=len(original)-len(queries), shuffle_count=len(shuffles),
                  min_changed_orders=min(sum(order[q] != original[q] for q in queries) for order in shuffles))

    for scorer in SCORERS:
        base_key, capcal_key = f"{scorer}_base_nDCG@10", f"{scorer}_capcal_nDCG@10"
        baselines, calibrated, gains = [], [], []
        for _, scores in conditions.values():
            base = [scores[q][base_key] for q in queries]
            capcal = [scores[q][capcal_key] for q in queries]
            if any(not math.isfinite(value) or not 0 <= value <= 1 for value in (*base, *capcal)):
                raise ValueError(f"Invalid nDCG@10 for {label['model']} / {label['dataset']}")
            baselines.append(mean(base))
            calibrated.append(mean(capcal))
            gains.append([c - b for b, c in zip(base, capcal, strict=True)])
        shuffled = [mean(values) for values in zip(*gains[1:], strict=True)]
        change = [s - o for o, s in zip(gains[0], shuffled, strict=True)]
        original_lo, original_hi = bootstrap_ci(gains[0], resamples=resamples)
        shuffle_lo, shuffle_hi = bootstrap_ci(shuffled, resamples=resamples)
        change_lo, change_hi = bootstrap_ci(change, resamples=resamples)
        seed_gains = [mean(values) for values in gains[1:]]
        yield dict(
            **label, **counts, scorer=scorer, status="complete",
            original_baseline=baselines[0], original_capcal=calibrated[0], original_gain=mean(gains[0]),
            original_gain_ci_low=original_lo, original_gain_ci_high=original_hi,
            shuffled_baseline=mean(baselines[1:]), shuffled_capcal=mean(calibrated[1:]), shuffled_gain=mean(shuffled),
            shuffled_gain_ci_low=shuffle_lo, shuffled_gain_ci_high=shuffle_hi,
            gain_change=mean(change), gain_change_ci_low=change_lo, gain_change_ci_high=change_hi,
            seed_gain_sd=stdev(seed_gains), **{f"seed{i}_gain": gain for i, gain in enumerate(seed_gains, 1)},
        )


def study_rows(root, *, resamples=10_000):
    for dataset in DATASETS:
        cohorts, unavailable = {}, {}
        reference = None
        for model in MODELS:
            directory = root / model / dataset / "adaptive"
            present = {order for order in CORE_ORDERS if (directory / order / "order_study.json").is_file()}
            if len(present) < len(CORE_ORDERS):
                unavailable[model] = ("incomplete_runs" if present else "no_completed_runs", 0,
                                      len(present - {"original"}))
                continue

            have_five = model == "qwen3-0.6b" and all(
                (directory / f"seed{i}" / "order_study.json").is_file() for i in (4, 5)
            )
            conditions, _ = load_order_conditions(directory, range(1, 6 if have_five else 4))
            inputs = {name: conditions[name][0] for name in CORE_ORDERS}
            if reference is not None and inputs != reference:
                raise ValueError(f"Models received different input queries or candidate orders on {dataset}")
            reference = inputs
            paired = set.intersection(*(set(conditions[name][1]) for name in CORE_ORDERS))
            # Severe attrition can bias the comparison and shrink the sample of otherwise complete models.
            if len(paired) < 2 or len(paired) * 4 <= len(inputs["original"]):
                unavailable[model] = ("severe_query_attrition", len(paired), 3)
            else:
                cohorts[model] = (conditions, paired)

        shared = sorted(set.intersection(*(paired for _, paired in cohorts.values()))) if cohorts else []
        if cohorts and len(shared) < 2:
            raise ValueError(f"Fewer than two paired queries shared by the usable models on {dataset}")
        for model in MODELS:
            label = dict(dataset=dataset, model=model, design=COMMON, matched_models=len(cohorts))
            if model in unavailable:
                status, paired_count, shuffle_count = unavailable[model]
                n = len(reference["original"]) if reference is not None else None
                for scorer in SCORERS:
                    yield dict(**label, scorer=scorer, status=status, input_queries=n,
                               paired_queries=paired_count, excluded_queries=n-paired_count if n is not None else None,
                               shuffle_count=shuffle_count)
                continue

            conditions, _ = cohorts[model]
            core = {name: conditions[name] for name in CORE_ORDERS}
            yield from result_rows(label, core, shared, resamples=resamples)
            if len(conditions) == 6:
                matched_five = sorted(set(shared).intersection(conditions["seed4"][1], conditions["seed5"][1]))
                if len(matched_five) > 1:
                    yield from result_rows(dict(label, design="0.6b_seeds_1_to_5", matched_models=1),
                                           conditions, matched_five, resamples=resamples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path, help="The sample250-seed42 directory containing the model folders")
    parser.add_argument("--resamples", type=int, default=10_000, help="Bootstrap samples per interval")
    args = parser.parse_args()
    if not args.run_root.is_dir():
        parser.error(f"Run directory does not exist: {args.run_root}")
    if args.resamples < 2:
        parser.error("--resamples must be at least two")
    try:
        rows = list(study_rows(args.run_root, resamples=args.resamples))
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    if not any(row["status"] == "complete" for row in rows):
        parser.error("No usable original-and-three-shuffle comparisons found")
    writer = csv.DictWriter(sys.stdout, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
