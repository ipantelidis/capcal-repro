"""Figure: CapCal gain over Base by Qwen3 model size (RQ5).

Reads the Table 1 runs (authors' setup, adaptive calibration) and writes
``results/figures/model_size/gain_vs_size.{pdf,png}`` and the data in
``results/tables/model_size/gain_vs_size.json``. The gain is CapCal minus Base in pool
nDCG@10 per dataset; the interval is the bootstrap interval of its mean over the ten datasets,
as in :mod:`reproduction.evaluation.significance`. Sized for one column of a two-column paper.
"""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from reproduction import paths  # noqa: E402
from reproduction.evaluation.significance import EXACT_POOLS, paired_test  # noqa: E402

MODELS = [("qwen3-0.6b", 0.6), ("qwen3-1.7b", 1.7), ("qwen3-4b", 4.0), ("qwen3-8b", 8.2)]
IN_DOMAIN = EXACT_POOLS[:5]
# Lv et al. (2026), Table 1: mean of the in-domain and out-of-domain gains.
PAPER = {0.6: (0.0508 + 0.0591) / 2, 8.2: (0.0195 + 0.0116) / 2}
MAIN, IND, OOD = "#1f4e79", "#6a9fcb", "#d08c2e"


def gains_by_model() -> list[dict]:
    rows = []
    runs = paths.results_root() / "runs" / "table1"
    for key, size in MODELS:
        gains = {}
        for dataset in EXACT_POOLS:
            metrics = json.loads(
                (runs / key / dataset / "adaptive" / "seed42" / "metrics.json").read_text()
            )
            pool = metrics["metrics"]["pool"]
            gains[dataset] = pool["capcal"]["nDCG@10"] - pool["base"]["nDCG@10"]
        values = np.array([gains[d] for d in EXACT_POOLS])
        test = paired_test(np.zeros_like(values), values)
        rows.append({
            "model": key, "size": size, "mean": test["delta"], "lo": test["ci_low"], "hi": test["ci_high"],
            "p": test["p"], "ind": float(np.mean([gains[d] for d in IN_DOMAIN])),
            "ood": float(np.mean([gains[d] for d in EXACT_POOLS if d not in IN_DOMAIN])),
        })  # fmt: skip
    return rows


def plot(rows: list[dict], out) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Linux Libertine O", "Libertinus Serif", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })  # fmt: skip
    fig, ax = plt.subplots(figsize=(3.35, 2.3))
    x = [r["size"] for r in rows]
    ax.axhline(0, color="#8c8c8c", lw=0.6, zorder=0)
    # Domain series and paper values are dodged on the log axis so no marker hides an error bar.
    ax.plot(
        [v * 0.93 for v in x],
        [r["ind"] for r in rows],
        color=IND,
        lw=0.9,
        ls="--",
        marker="s",
        ms=3,
        zorder=2,
    )
    ax.plot(
        [v * 1.075 for v in x],
        [r["ood"] for r in rows],
        color=OOD,
        lw=0.9,
        ls="--",
        marker="^",
        ms=3.4,
        zorder=2,
    )
    ax.errorbar(
        x, [r["mean"] for r in rows],
        yerr=[[r["mean"] - r["lo"] for r in rows], [r["hi"] - r["mean"] for r in rows]],
        color=MAIN, lw=1.5, marker="o", ms=4, capsize=2.5, capthick=0.9, elinewidth=0.9, zorder=3,
    )  # fmt: skip
    ax.scatter([s * 1.18 for s in PAPER], list(PAPER.values()), marker="D", s=16,
               facecolors="white", edgecolors="black", linewidths=0.8, zorder=4)  # fmt: skip
    ax.set_xscale("log")
    ax.set_xticks(x, ["0.6B", "1.7B", "4B", "8B"])
    ax.minorticks_off()
    ax.set_xlim(0.48, 10.5)
    ax.set_ylim(-0.03, 0.08)
    ax.set_yticks([-0.02, 0, 0.02, 0.04, 0.06, 0.08])
    ax.set_xlabel("Qwen3 model size")
    ax.set_ylabel(r"$\Delta$ nDCG@10 (CapCal $-$ Base)")
    ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [
        Line2D([], [], color=MAIN, lw=1.5, marker="o", ms=4, label="All datasets (95% CI)"),
        Line2D([], [], color=IND, lw=0.9, ls="--", marker="s", ms=3, label="In-domain (TREC DL)"),
        Line2D([], [], color=OOD, lw=0.9, ls="--", marker="^", ms=3.4, label="Out-of-domain (BEIR)"),
        Line2D([], [], color="black", lw=0, marker="D", ms=4, markerfacecolor="white",
               markeredgewidth=0.8, label="Lv et al. (2026)"),
    ]  # fmt: skip
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.0),
               handlelength=1.8, columnspacing=1.2, handletextpad=0.5)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"gain_vs_size.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)


def main() -> None:
    out = paths.results_root() / "figures" / "model_size"
    out.mkdir(parents=True, exist_ok=True)
    rows = gains_by_model()
    tables = paths.results_root() / "tables" / "model_size"
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "gain_vs_size.json").write_text(json.dumps(rows, indent=1) + "\n")
    plot(rows, out)
    for r in rows:
        print(
            f"{r['model']:11s} gain {r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] p={r['p']:.4f}"
        )
    print(f"written to {out}")


if __name__ == "__main__":
    main()
