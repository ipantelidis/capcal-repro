"""Plot the shared three-seed CapCal robustness results from the summary CSV."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = REPO_ROOT / "results" / "tables" / "order_robustness" / "summary.csv"
DATASETS = {
    "dl19-qrels": "DL19", "dl20-qrels": "DL20", "dl21": "DL21", "dl22": "DL22", "dl23": "DL23",
    "covid-authors": "TREC-COVID", "climate-fever-authors": "Climate-FEVER", "nfcorpus-authors": "NFCorpus",
    "arguana-authors": "ArguAna", "fiqa": "FiQA",
}
MODELS = {"qwen3-0.6b": "Qwen3-0.6B", "qwen2.5-7b-instruct": "Qwen2.5-7B-Instruct", "qwen3-8b": "Qwen3-8B"}
BLUE, ORANGE, PURPLE, INK = "#0072B2", "#D55E00", "#7B3294", "#252525"


def point(marker, color, label, *, hollow=False, line="none"):
    return Line2D([], [], marker=marker, color=color, linestyle=line, markersize=4.5,
                  markerfacecolor="white" if hollow else color, label=label)


def render(model, rows, output, score_limits, gain_limits):
    with mpl.rc_context({"font.size": 9, "pdf.fonttype": 42}):
        figure = Figure(figsize=(7.55, 5.65), facecolor="white")
        scores, gains = figure.subplots(1, 2, sharey=True)
        figure.subplots_adjust(left=.23, right=.985, bottom=.23, top=.83, wspace=.23)
        figure.suptitle(f"{MODELS.get(model, model)} · Candidate-order robustness",
                        x=.23, y=.96, ha="left", fontsize=13, fontweight="bold")
        positions, labels = [], []
        y = 0.0
        for index, (dataset, label) in enumerate(DATASETS.items()):
            if index in (0, 5):
                positions.append(y)
                labels.append("TREC Deep Learning" if index == 0 else "BEIR")
                y += .85

            row = rows[dataset]
            positions.append(y)
            available = int(row["paired_queries"])
            labels.append(f"{label}  (n={available})" if row["status"] == "complete" else label)
            if row["status"] != "complete":
                status = row["status"]
                reason = " (GPU memory)" if status == "severe_gpu_oom_attrition" else ""
                note = f'Only {available}/{row["input_queries"]} paired{reason}' if available else {
                    "failed_gpu_oom": "GPU memory failure",
                    "no_completed_runs": "No completed runs",
                    "incomplete_runs": "Incomplete run set",
                    "severe_query_attrition": "No paired queries",
                }[status]
                gains.text(.48, y, note, color=".42", ha="center", va="center", transform=gains.get_yaxis_transform())
                y += 1
                continue

            for name, color, marker, offset in (("baseline", BLUE, "o", -.18), ("capcal", ORANGE, "s", .18)):
                original, shuffled = (float(row[f"{order}_{name}"]) for order in ("original", "shuffled"))
                scores.hlines(y+offset, original, shuffled, color=color, alpha=.56, linewidth=1)
                scores.plot(original, y+offset, marker, markerfacecolor="white", markeredgecolor=color, markersize=4.8)
                scores.plot(shuffled, y+offset, marker, color=color, markersize=3.5)

            gains.plot(float(row["original_gain"]), y-.28, "P", color=PURPLE, markersize=4.6)
            for seed in range(1, 4):
                gains.plot(float(row[f"seed{seed}_gain"]), y+(seed-2)*.085, "o", markerfacecolor="white",
                           markeredgecolor=".42", markersize=3.1, markeredgewidth=.7)
            low, high, average = (float(row[key]) for key in ("shuffled_gain_ci_low", "shuffled_gain_ci_high", "shuffled_gain"))
            gains.hlines(y+.26, low, high, color=INK, linewidth=1)
            gains.vlines([low, high], y+.19, y+.33, color=INK, linewidth=.8)
            gains.plot(average, y+.26, "D", color=INK, markersize=3.7)
            y += 1

        scores.set(yticks=positions, yticklabels=labels, ylim=(y-.55, -.5), xlim=score_limits, xlabel="nDCG@10")
        for label in scores.get_yticklabels():
            if label.get_text() in ("TREC Deep Learning", "BEIR"):
                label.set_fontweight("bold")
        scores.set_title("(a) Original vs. shuffled scores", loc="left", fontweight="bold")
        gains.set(xlim=gain_limits, xlabel="Paired nDCG@10 gain")
        gains.set_title("(b) CapCal − baseline", loc="left", fontweight="bold")
        gains.axvline(0, color=".38", linestyle="--", linewidth=.8)
        for axis in (scores, gains):
            axis.spines[["top", "left", "right"]].set_visible(False)
            axis.spines["bottom"].set_color(".55")
            axis.tick_params(axis="y", length=0)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.grid(axis="x", color=".9", linewidth=.6)
            axis.set_axisbelow(True)

        score_handles = [point("o", BLUE, "Baseline"), point("s", ORANGE, "CapCal"),
                         point("o", ".4", "Original order", hollow=True), point("o", ".4", "Shuffled mean")]
        gain_handles = [point("P", PURPLE, "Original gain"), point("o", ".42", "Individual shuffle", hollow=True),
                        point("D", INK, "Shuffled mean and 95% CI", line="-")]
        figure.legend(handles=score_handles, loc="lower center", bbox_to_anchor=(.5, .105), ncol=4, frameon=False, fontsize=8.5)
        figure.legend(handles=gain_handles, loc="lower center", bbox_to_anchor=(.5, .064), ncol=3, frameon=False, fontsize=8.5)
        figure.text(.5, .047, "Standard scorer · Shared shuffle seeds 1–3 · n is the matched query count.",
                    ha="center", fontsize=8, color=".26")
        figure.text(.5, .025, "Confidence intervals resample paired queries after averaging the three shuffle gains.",
                    ha="center", fontsize=8, color=".26")
        figure.savefig(output / f"{model}_robustness.pdf", bbox_inches="tight", pad_inches=.12)
        figure.savefig(output / f"{model}_robustness.png", bbox_inches="tight", pad_inches=.12, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT_CSV, help="Path to the robustness summary CSV")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "figures" / "order_robustness")
    args = parser.parse_args()
    output = args.output_dir

    models = defaultdict(dict)
    with args.csv.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["design"] != "common_seeds_1_to_3" or row["scorer"] != "standard":
                continue
            model, dataset = row["model"], row["dataset"]
            if dataset in models[model]:
                parser.error(f"Duplicate row for {model} / {dataset}")
            if row["status"] not in ("complete", "failed_gpu_oom", "severe_gpu_oom_attrition",
                                      "no_completed_runs", "incomplete_runs", "severe_query_attrition"):
                parser.error(f"Unrecognized run status for {model} / {dataset}")
            models[model][dataset] = row

    for model, rows in models.items():
        if rows.keys() != DATASETS.keys():
            parser.error(f"Expected ten dataset rows for {model}, including explicit failure rows")
    usable = [row for rows in models.values() for row in rows.values() if row["status"] == "complete"]
    if not usable:
        parser.error("The CSV contains no complete standard-scorer rows for the shared three-seed comparison")
    score_columns = ("original_baseline", "original_capcal", "shuffled_baseline", "shuffled_capcal")
    gain_columns = ("original_gain", "shuffled_gain_ci_low", "shuffled_gain_ci_high", "seed1_gain", "seed2_gain", "seed3_gain")
    top = max(float(row[key]) for row in usable for key in score_columns)
    limits = [0, *(float(row[key]) for row in usable for key in gain_columns)]
    padding = max(.005, .05 * (max(limits) - min(limits)))
    output.mkdir(parents=True, exist_ok=True)
    for model, rows in models.items():
        render(model, rows, output, (-.01, math.ceil(top*10)/10+.01), (min(limits)-padding, max(limits)+padding))
        print(output / f"{model}_robustness.pdf")


if __name__ == "__main__":
    main()
