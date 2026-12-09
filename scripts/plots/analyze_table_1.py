"""Summarize paired baseline and CapCal scores from five Table 1 seeds."""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean, stdev


SEEDS = (1, 2, 3, 4, 5)

# Lv et al. (2026), Table 1: https://aclanthology.org/2026.acl-short.68.pdf#page=5
# Each pair is (baseline, CapCal), in the paper's benchmark order.
PAPER_DATASETS = (
    "dl19-qrels", "dl20-qrels", "dl21", "dl22", "dl23", "covid-authors",
    "climate-fever-authors", "nfcorpus-authors", "arguana-authors", "fiqa",
)
PAPER_TABLE1 = {
    "qwen2.5-7b-instruct": dict(zip(PAPER_DATASETS, (
        (.7114, .6991), (.5151, .5020), (.8142, .8277), (.6293, .6417), (.6317, .6411),
        (.7542, .7665), (.2325, .2405), (.4858, .5088), (.2181, .2553), (.2846, .3075),
    ), strict=True)),
    "qwen3-0.6b": dict(zip(PAPER_DATASETS, (
        (.4916, .5454), (.3415, .4126), (.6278, .6666), (.4858, .5457), (.5457, .5762),
        (.6074, .6400), (.1622, .2086), (.4243, .4504), (.1097, .2448), (.1807, .2364),
    ), strict=True)),
    "qwen3-8b": dict(zip(PAPER_DATASETS, (
        (.6807, .7141), (.5405, .5613), (.8091, .8228), (.6129, .6391), (.6945, .6979),
        (.7525, .7683), (.2486, .2714), (.4981, .5094), (.2436, .2464), (.2877, .2932),
    ), strict=True)),
}


def paper_scores(row):
    return PAPER_TABLE1.get(row["model"].lower(), {}).get(row["dataset"])


def numeric_fields(document, path=()):
    """Yield the path and value of each numeric field in a JSON object."""
    if isinstance(document, dict):
        for key, value in document.items():
            yield from numeric_fields(value, (*path, key))
    elif type(document) in (int, float):
        yield path, document


def read_scores(path, base_key=None, capcal_key=None, *, scope="standard"):
    """Read an nDCG@10 pair. Explicit keys are slash-separated JSON paths."""
    fields = dict(numeric_fields(json.loads(path.read_text(encoding="utf-8"))))
    has_scoped_metrics = any(keys[:2] in (("metrics", "standard"), ("metrics", "pool")) for keys in fields)
    use_scope = has_scoped_metrics or scope != "standard"
    candidates = [keys for keys in fields if not use_scope or keys[:2] == ("metrics", scope)]
    selected = []
    for aliases, explicit_key in (({"base", "baseline"}, base_key), ({"capcal"}, capcal_key)):
        if explicit_key is None:
            matches = []
            for keys in candidates:
                tokens = re.findall(r"[a-z]+|\d+", " ".join(keys).lower())
                is_ndcg10 = ("ndcg", "10") in zip(tokens, tokens[1:]) or (
                    "ndcg", "cut", "10"
                ) in zip(tokens, tokens[1:], tokens[2:])
                if is_ndcg10 and aliases.intersection(tokens):
                    matches.append(keys)
        else:
            keys = tuple(explicit_key.split("/"))
            matches = [keys] if keys in fields else []
        if len(matches) != 1:
            available = ", ".join("/".join(keys) for keys in fields)
            label = explicit_key or "/".join(sorted(aliases)) + " nDCG@10"
            if explicit_key is None and use_scope:
                label += f" in metrics/{scope}"
            raise ValueError(f"{path}: expected one field for {label}. Found numeric fields: {available}")
        score = fields[matches[0]]
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"{path}: {'/'.join(matches[0])} must be a finite score from 0 to 1")
        selected.append(matches[0])
    if selected[0] == selected[1]:
        raise ValueError("Baseline and CapCal must use different fields")
    return tuple(fields[key] for key in selected)


def analyze_table1(run_dir, *, scope="standard", base_key=None, capcal_key=None):
    """Return per-seed scores and one summary per model, dataset, and variant."""
    root = Path(run_dir)
    per_seed, summary = [], []
    groups = sorted(
        (path for path in root.glob("*/*/*") if path.is_dir()),
        key=lambda path: (path.parent.name, path.parent.parent.name, path.name),
    )
    if not groups:
        raise ValueError(f"No model/dataset/variant folders found under {root}")
    for group in groups:
        model, dataset, variant = group.relative_to(root).parts
        labels = dict(model=model, dataset=dataset, variant=variant)
        pairs, missing, missing_metrics = [], [], []
        for seed in SEEDS:
            path = group / f"seed{seed}" / "metrics.json"
            if not path.is_file():
                missing.append(seed)
                if path.parent.is_dir():
                    missing_metrics.append(seed)
                continue
            base, capcal = read_scores(path, base_key, capcal_key, scope=scope)
            pair = dict(base=base, capcal=capcal, gain=capcal - base)
            per_seed.append(dict(**labels, seed=seed, **pair))
            pairs.append(pair)
        gains = [pair["gain"] for pair in pairs]
        summary.append(dict(
            **labels, seeds=len(pairs), missing_seeds=",".join(map(str, missing)),
            missing_metrics=",".join(map(str, missing_metrics)),
            base_mean=mean(pair["base"] for pair in pairs) if pairs else None,
            capcal_mean=mean(pair["capcal"] for pair in pairs) if pairs else None,
            gain_mean=mean(gains) if gains else None,
            gain_sd=stdev(gains) if len(gains) >= 2 else None,
        ))
    return per_seed, summary


def axis_ranges(per_seed, summary):
    """Include zero, every plotted score and gain, and both SD endpoints."""
    absolute = [0.0]
    gains = [0.0, *(row["gain"] for row in per_seed)]
    for row in summary:
        reference = paper_scores(row)
        if reference is not None:
            absolute.extend(reference)
            gains.append(reference[1] - reference[0])
        if row["seeds"]:
            absolute.extend((row["base_mean"], row["capcal_mean"]))
            gains.append(row["gain_mean"])
        if row["gain_sd"] is not None:
            gains.extend((row["gain_mean"] - row["gain_sd"], row["gain_mean"] + row["gain_sd"]))
    score_max = min(1.0, math.ceil((max(absolute) + .025) * 10) / 10)
    lower, upper = min(gains), max(gains)
    padding = max(.005, .06 * (upper - lower))
    return (-.015, score_max + .015), (lower - padding, upper + padding)


def plot_gains(per_seed, summary, output, *, ranges=None, scope=None):
    """Save absolute scores and paired gains. Return the Matplotlib figure."""
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    score_range, gain_range = axis_ranges(per_seed, summary) if ranges is None else ranges
    dataset_order = {dataset: index for index, dataset in enumerate(PAPER_DATASETS)}
    summary = sorted(summary, key=lambda row: (
        dataset_order.get(row["dataset"], len(PAPER_DATASETS)), row["dataset"],
        row["model"], row["variant"],
    ))
    models = {row["model"] for row in summary}
    variants = {row["variant"] for row in summary}
    references = [paper_scores(row) for row in summary]
    has_paper = any(reference is not None for reference in references)
    baseline, capcal, ink = "#0072B2", "#D55E00", "#252525"
    title = " · ".join(sorted(models)) if len(models) == 1 else "CapCal performance across models"
    if len(variants) == 1:
        title += f" · {next(iter(variants)).capitalize()} calibration"
    if scope:
        title += f" · Reproduction ({scope})"

    with mpl.rc_context({"font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none"}):
        figure = Figure(figsize=(7.4, max(3.5, 2.65 + 0.32 * len(summary))), facecolor="white")
        scores, gains = figure.subplots(1, 2, sharey=True)
        figure.subplots_adjust(left=.26, right=.98, bottom=.28, top=.83, wspace=.22)
        figure.suptitle(title, x=.26, y=.96, ha="left", fontsize=12, fontweight="bold")
        labels, positions, headings = [], [], set()
        family = None
        y = 0.0
        for row, reference in zip(summary, references, strict=True):
            label = row["dataset"]
            if label in PAPER_DATASETS[:5]:
                next_family = "TREC Deep Learning"
            elif label in PAPER_DATASETS[5:]:
                next_family = "BEIR"
            else:
                next_family = "Other datasets"
            if next_family != family:
                family = next_family
                headings.add(len(labels))
                labels.append(family)
                positions.append(y)
                y += .85

            if len(models) > 1:
                label += f' / {row["model"]}'
            if len(variants) > 1:
                label += f' / {row["variant"]}'
            if row["seeds"] < len(SEEDS):
                label += f' ({row["seeds"]}/{len(SEEDS)})'
            labels.append(label)
            positions.append(y)
            base_y, capcal_y = y - .18, y + .18
            if reference is not None:
                original_base, original_capcal = reference
                if row["seeds"]:
                    scores.hlines([base_y, capcal_y], reference, [row["base_mean"], row["capcal_mean"]],
                                  colors=[baseline, capcal], alpha=.5, linewidth=1)
                scores.plot(original_base, base_y, "o", markerfacecolor="white",
                            markeredgecolor=baseline, markersize=4.5)
                scores.plot(original_capcal, capcal_y, "s", markerfacecolor="white",
                            markeredgecolor=capcal, markersize=4.5)
                gains.plot(original_capcal - original_base, y - .29, "P", color="#7B3294", markersize=5)
            if row["seeds"] == 0:
                y += 1
                continue

            scores.plot(row["base_mean"], base_y, "o", color=baseline, markersize=3.7, zorder=3)
            scores.plot(row["capcal_mean"], capcal_y, "s", color=capcal, markersize=3.7, zorder=3)
            for point in per_seed:
                if all(point[key] == row[key] for key in ("model", "dataset", "variant")):
                    offset = (point["seed"] - 3) * .075
                    gains.plot(point["gain"], y + offset, "o", markersize=3.1,
                               markerfacecolor="white", markeredgecolor=".40", markeredgewidth=.7)
            gains.errorbar(row["gain_mean"], y + .28, xerr=row["gain_sd"], fmt="D",
                           color=ink, markersize=3.8, elinewidth=1, capsize=2, zorder=4)
            y += 1

        scores.set(yticks=positions, yticklabels=labels, ylim=(y - .5, -.5),
                   xlim=score_range, xlabel="nDCG@10")
        for index, tick in enumerate(scores.get_yticklabels()):
            if index in headings:
                tick.set(fontweight="bold")
        scores.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        scores.set_title("(a) Absolute performance", loc="left", fontweight="bold")
        gains.set(xlim=gain_range, xlabel="Paired nDCG@10 gain")
        gains.set_title("(b) CapCal − baseline", loc="left", fontweight="bold")
        gains.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
        gains.axvline(0, color=".35", linestyle="--", linewidth=.8, zorder=2)
        for axis in (scores, gains):
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.spines["bottom"].set_color(".55")
            axis.tick_params(axis="y", length=0)
            axis.grid(axis="x", color=".90", linewidth=.6)
            axis.set_axisbelow(True)

        handles = [
            Line2D([], [], marker="o", color=baseline, linestyle="none", label="Reproduced baseline"),
            Line2D([], [], marker="s", color=capcal, linestyle="none", label="Reproduced CapCal"),
            Line2D([], [], marker="o", color=".40", markerfacecolor="white", linestyle="none", label="Seed gain"),
            Line2D([], [], marker="D", color=ink, linestyle="-", label="Mean gain ± sample SD"),
        ]
        if has_paper:
            paper_handles = [
                Line2D([], [], marker="o", markeredgecolor=baseline, markerfacecolor="white",
                       linestyle="none", label="Paper baseline"),
                Line2D([], [], marker="s", markeredgecolor=capcal, markerfacecolor="white",
                       linestyle="none", label="Paper CapCal"),
                Line2D([], [], marker="P", color="#7B3294", linestyle="none", label="Paper gain"),
            ]
            figure.legend(handles=paper_handles, loc="lower center", bbox_to_anchor=(.5, .068),
                          ncol=3, frameon=False, fontsize=8)
        figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .111),
                      ncol=4, frameon=False, fontsize=8)
        figure.text(.5, .044, "Five paired seeds per dataset unless marked. SD shown for two or more pairs.",
                    ha="center", fontsize=8, color=".3")
        if has_paper:
            figure.text(.5, .017, "Lines in (a) connect each reproduction mean to Lv et al. (2026), Table 1.",
                        ha="center", fontsize=8, color=".3")
        figure.savefig(output, dpi=300, bbox_inches="tight", pad_inches=.12)
    return figure


def plot_models(per_seed, summary, output, *, scope=None):
    """Save one figure per model with the same gain scale across figures."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ranges = axis_ranges(per_seed, summary)
    paths = []
    for model in sorted({row["model"] for row in summary}):
        path = output.with_name(f"{output.stem}_{model}{output.suffix or '.svg'}")
        plot_gains(
            [row for row in per_seed if row["model"] == model],
            [row for row in summary if row["model"] == model],
            path, ranges=ranges, scope=scope,
        )
        paths.append(path)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--plot", type=Path,
                        default=Path(__file__).resolve().parents[2] / "results" / "figures" / "query_sampling_seeds" / "query_sampling_seeds.svg",
                        help="Base figure path (.svg, .pdf, or .png). Model names are appended.")
    parser.add_argument("--scope", choices=("standard", "pool"), default="standard",
                        help="Which metric block to use (default: standard)")
    parser.add_argument("--base-key", help="Slash-separated JSON path to baseline nDCG@10")
    parser.add_argument("--capcal-key", help="Slash-separated JSON path to CapCal nDCG@10")
    args = parser.parse_args()
    try:
        points, summaries = analyze_table1(
            args.run_dir, scope=args.scope, base_key=args.base_key, capcal_key=args.capcal_key
        )
        scope = args.scope if not (args.base_key or args.capcal_key) else None
        plot_models(points, summaries, args.plot, scope=scope)
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        parser.exit(1, "Matplotlib is required to save figures. Install it in the Python environment running this script.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    writer = csv.DictWriter(sys.stdout, fieldnames=summaries[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(summaries)
