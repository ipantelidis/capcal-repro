"""Figure 1 of the report: mean output rank per input position on shuffled candidate lists.

Qwen3-0.6B, ten random orders of every candidate list. Three panels: the released code
without calibration (DL19-DL23), every identifier scored with its closing bracket (DL19),
and CapCal with the released code (DL19-DL23). Reads only the committed summaries in
results/tables/shuffled_position_bias/qwen3-0.6b/ and writes mean_rank_panels.{pdf,png}
to results/figures/shuffled_position_bias/qwen3-0.6b/.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables" / "shuffled_position_bias" / "qwen3-0.6b"
FIGURES = ROOT / "results" / "figures" / "shuffled_position_bias" / "qwen3-0.6b"
DL = ["dl19-qrels", "dl20-qrels", "dl21", "dl22-authors", "dl23-authors"]
PANELS = [
    ("base", DL, "No calibration, released code", "DL19–23", "#8a8f98", "o"),
    ("sequence-ids", DL[:1], "No calibration, full label scored", "DL19", "#1baf7a", "o"),
    ("capcal", DL, "CapCal, released code", "DL19–23", "#2a78d6", "s"),
]
INK = "#4b525c"


def main() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8, "pdf.fonttype": 42, "axes.edgecolor": INK, "xtick.color": INK,
        "ytick.color": INK, "axes.labelcolor": INK,
    })
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.15), sharey=True)
    for ax, (name, sets, title, subtitle, colour, marker) in zip(axes, PANELS):
        summary = json.loads((TABLES / f"{name}_summary.json").read_text())
        n = np.array([summary[d]["n_rankings"] for d in sets])
        mean_rank = np.average([summary[d]["mean_output_rank_by_position"] for d in sets], axis=0, weights=n)
        tv = np.mean([summary[d]["tv"] for d in sets])
        # 95% range of one position's mean rank under random rankings
        half = 1.96 * np.sqrt((20**2 - 1) / 12 / n.sum())
        ax.axhspan(10.5 - half, 10.5 + half, color="#dcdfe4", lw=0, label="no bias (95% range of random rankings)")
        ax.plot(range(1, 21), mean_rank, color=colour, lw=1.5, marker=marker, ms=3.6, mec="white", mew=0.5, zorder=3)
        ax.set_title(title, fontsize=8.5, fontweight="bold", pad=14)
        ax.text(0.5, 1.03, f"{subtitle}, TV {tv:.2f}", transform=ax.transAxes, ha="center", fontsize=7.5, color=INK)
        ax.set(xticks=[1, 5, 10, 15, 20], yticks=[1, 5, 10, 15, 20], xlim=(0, 21), ylim=(20.6, 0.4), xlabel="input position")
        ax.grid(axis="y", color="#e8eaee", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        print(f"{title}: TV {tv:.3f}, mean rank {np.round(mean_rank, 1).tolist()}")
    axes[0].set_ylabel("mean output rank (1 = top)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "mean_rank_panels.pdf")
    fig.savefig(FIGURES / "mean_rank_panels.png", dpi=170)
    print(f"written to {FIGURES.relative_to(ROOT)}/mean_rank_panels.{{pdf,png}}")


if __name__ == "__main__":
    main()
