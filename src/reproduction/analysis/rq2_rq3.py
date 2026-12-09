"""Figures and LaTeX tables for RQ2 (design choices) and RQ3 (position bias), Qwen3-0.6B, TREC DL.

    python -m reproduction.analysis.rq2_rq3 [--out results/figures]

Reads only finished run folders under ``results/runs`` (``metrics.json``, ``per_query.jsonl``,
``rankings.jsonl``, ``trace.jsonl.gz``), the qrels under ``data/qrels``, and the Table 1
tables under ``results/tables/main_reproduction/pool_restricted``. Writes PDF + PNG figures and ``.tex`` tables.

Effectiveness numbers use the authors' pool scorer on the authors' query sets
(``dl22-authors`` / ``dl23-authors``), as in Table 1. Bias analyses read traces and rankings
of the full DL22/DL23 runs (the derived runs carry no traces).

"Authors' setting" in the RQ3 figures is ablation-alpha/norm-b10 (code-default placeholder,
"[[" context, alpha = min(10 H / log N, 2)). Their own rule, min(5 H / log N, 2), sits at its
cap of 2 in >99% of steps; both rules produce Table 1's fixed-2.0 rankings, which the
``alpha_saturation`` figure documents.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from reproduction import paths
from reproduction.config import load_experiment

MODEL = "qwen3-0.6b"
SEED = "seed42"
SCORE = "pool_{}_nDCG@10"
EVAL_SETS = ["dl19-qrels", "dl20-qrels", "dl21", "dl22-authors", "dl23-authors"]
TRACE_SETS = ["dl19-qrels", "dl20-qrels", "dl21", "dl22", "dl23"]
LABELS = ["DL19", "DL20", "DL21", "DL22", "DL23"]
QRELS = dict(zip(TRACE_SETS, ["dl19", "dl20", "dl21", "dl22", "dl23"], strict=True))

# Reference palette (dataviz skill, light mode): first three categorical slots + text inks.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
DIVERGING = ["#184f95", "#3987e5", "#86b6ef", "#f0efec", "#f2a3a2", "#e34948", "#a32a2a"]

PLACEHOLDER_NAMES = {
    "fixed-string": "Fixed string (code default)",
    "fixed-string-paper": 'Fixed string ("This is a placeholder")',
    "passage1": "Passage[1] content",
    "empty": "Empty (a space)",
    "space-x20": "Space × 20",
    "random-x20": "Random × 20",
    "space-len1": "Space × len[1]",
    "random-len1": "Random × len[1]",
    "space-leni": "Space × len[i]",
}
ALPHA_NAMES = {
    "fixed-0.5": "fixed α = 0.5",
    "fixed-1.0": "fixed α = 1.0",
    "fixed-2.0": "fixed α = 2.0 (Table 1)",
    "fixed-3.0": "fixed α = 3.0",
    "norm-b2.5": "min(2.5·H/log N, 2)",
    "adaptive": "min(5·H/log N, 2)  (authors' code)",
    "norm-b10": "min(10·H/log N, 2)",
    "norm-b5-nocap": "5·H/log N, no cap",
    "raw-b0.5": "0.5·H  (paper's formula)",
    "raw-b1.0": "1.0·H  (paper's formula)",
    "adaptive-single-bracket": "authors' code, single “[”",
}


# ------------------------------------------------------------------------------- loading
def run_dir(exp: str, dataset: str, variant: str) -> Path:
    return paths.results_root() / "runs" / exp / MODEL / dataset / variant / SEED


def dataset_scores(exp: str, variant: str) -> dict[str, dict[str, float]]:
    """{'base'|'capcal': {dataset: nDCG@10}} from metrics.json (pool scorer)."""
    out: dict[str, dict[str, float]] = {"base": {}, "capcal": {}}
    for d in EVAL_SETS:
        m = json.loads((run_dir(exp, d, variant) / "metrics.json").read_text())
        for system in out:
            out[system][d] = m["metrics"]["pool"][system]["nDCG@10"]
    return out


def table1_scores(variant: str) -> dict[str, dict[str, float]]:
    """Our Table 1 runs (authors' classes), from the committed exact tables."""
    path = paths.tables_dir("table1-exact") / f"{MODEL}_{variant}_pool_seed42.csv"
    t = pd.read_csv(path, index_col=0)
    return {
        system: dict(zip(EVAL_SETS, t.loc[f"{system} (ours)"].iloc[:5].astype(float), strict=True))
        for system in ("base", "capcal")
    }


def per_query(exp: str, variant: str, system: str) -> dict[tuple[str, str], float]:
    out = {}
    for d in EVAL_SETS:
        with open(run_dir(exp, d, variant) / "per_query.jsonl") as fh:
            for line in fh:
                r = json.loads(line)
                out[(d, r["query_id"])] = r[SCORE.format(system)]
    return out


def traces(exp: str, variant: str):
    for d in TRACE_SETS:
        with gzip.open(run_dir(exp, d, variant) / "trace.jsonl.gz", "rt") as fh:
            for line in fh:
                yield d, json.loads(line)


def rankings(exp: str, variant: str):
    for d in TRACE_SETS:
        with open(run_dir(exp, d, variant) / "rankings.jsonl") as fh:
            for line in fh:
                yield d, json.loads(line)


def load_qrels(name: str) -> dict[str, dict[str, int]]:
    q: dict[str, dict[str, int]] = defaultdict(dict)
    with open(paths.data_root() / "qrels" / f"{name}.txt") as fh:
        for line in fh:
            qid, _, doc, grade = line.split()
            q[qid][doc] = int(grade)
    return q


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


def paired_p(a: dict, b: dict) -> float:
    from scipy import stats

    keys = sorted(a)
    return float(stats.ttest_rel([b[k] for k in keys], [a[k] for k in keys]).pvalue)


# ------------------------------------------------------------------------------- styling
def _style():
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK2,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 7.5,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    import matplotlib.pyplot as plt

    plt.close(fig)
    print(f"  {name}.pdf / .png")


def _base_lines(ax, base_lines, n_rows: int) -> None:
    """Dashed reference lines, labelled above the plot; labels left/right of the line so
    two nearby references never collide."""
    order = sorted(base_lines)
    for i, (xb, lab) in enumerate(order):
        ax.axvline(xb, color=MUTED, lw=1, ls=(0, (3, 2)), zorder=1)
        left = i == 0 and len(order) > 1
        ax.text(
            xb + (-0.0006 if left else 0.0006),
            n_rows - 0.25,
            lab,
            color=INK2,
            fontsize=6.5,
            ha="right" if left else "left",
            va="bottom",
        )


def _legend_below(fig, ax, ncol: int) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 0.0))


def _dot_rows(ax, rows, series, *, base_lines=(), xlabel="mean nDCG@10 over DL19–DL23"):
    """Horizontal dot plot: rows = labels (top to bottom), series = [(label, color, values)]."""
    y = np.arange(len(rows))[::-1]
    _base_lines(ax, base_lines, len(rows))
    for lab, color, vals in series:
        ax.scatter(
            [v if v is not None else np.nan for v in vals],
            y,
            s=34,
            color=color,
            label=lab,
            edgecolor="white",
            linewidth=1.2,
            zorder=3,
        )
    ax.set_yticks(y, rows)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_ylim(-0.7, len(rows) - 0.1)


# --------------------------------------------------------------------------------- RQ2
def fig_table3(out: Path) -> pd.DataFrame:
    import matplotlib.pyplot as plt

    exp = load_experiment("table3")
    paper = exp["paper"][MODEL]
    rows = []
    t1 = table1_scores("adaptive")
    for v, name in PLACEHOLDER_NAMES.items():
        ours = t1 if v == "fixed-string" else dataset_scores("table3", v)
        ref = paper.get(v, {}).get("capcal")
        rows.append(
            {
                "variant": v,
                "name": name,
                **{f"ours_{d}": ours["capcal"][d] for d in EVAL_SETS},
                "ours_avg": mean(ours["capcal"].values()),
                **{
                    f"paper_{d}": (ref or {}).get(q)
                    for d, q in zip(EVAL_SETS, QRELS.values(), strict=True)
                },
                "paper_avg": mean(ref.values()) if ref else None,
            }
        )
    df = pd.DataFrame(rows)
    base_ours = mean(t1["base"].values())
    base_paper = mean(paper["fixed-string"]["base"].values())

    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    _dot_rows(
        ax,
        list(df.name),
        [("ours", BLUE, list(df.ours_avg)), ("paper", ORANGE, list(df.paper_avg))],
        base_lines=[(base_ours, "base (ours)"), (base_paper, "base (paper)")],
    )
    ax.set_title("Placeholder choice (Table 3), CapCal with the authors' α", pad=14)
    _legend_below(fig, ax, ncol=2)
    _save(fig, out, "placeholder_ablation")
    return df


def fig_alpha_ablation(out: Path) -> pd.DataFrame:
    import matplotlib.pyplot as plt

    rows = []
    t1_fixed2, t1_adapt = table1_scores("fixed-2.0"), table1_scores("adaptive")
    for v, name in ALPHA_NAMES.items():
        s = {"fixed-2.0": t1_fixed2, "adaptive": t1_adapt}.get(v) or dataset_scores(
            "ablation-alpha", v
        )
        rows.append(
            {
                "variant": v,
                "name": name,
                **{f"capcal_{d}": s["capcal"][d] for d in EVAL_SETS},
                "capcal_avg": mean(s["capcal"].values()),
                "base_avg": mean(s["base"].values()),
            }
        )
    df = pd.DataFrame(rows)
    # paired tests: CapCal vs the base of the same decoding, over all queries of the five sets
    ref = "norm-b10"  # rankings identical to fixed-2.0 / adaptive on 305 of 308 queries
    b2 = per_query("ablation-alpha", ref, "base")
    pvals = {}
    for v in df.variant:
        if v in ("fixed-2.0", "adaptive"):
            v_ = ref
        else:
            v_ = v
        base = per_query("ablation-alpha", v_, "base") if v_ == "adaptive-single-bracket" else b2
        pvals[v] = paired_p(base, per_query("ablation-alpha", v_, "capcal"))
    df["p_vs_base"] = df.variant.map(pvals)

    single = df[df.variant == "adaptive-single-bracket"].iloc[0]
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    colors = [AQUA if v == "adaptive-single-bracket" else BLUE for v in df.variant]
    y = np.arange(len(df))[::-1]
    _base_lines(
        ax,
        [(df.base_avg.iloc[0], "base, “[[” (authors')"), (single.base_avg, "base, single “[”")],
        len(df),
    )
    ax.scatter(df.capcal_avg, y, s=34, c=colors, edgecolor="white", linewidth=1.2, zorder=3)
    for yi, (_, r) in zip(y, df.iterrows(), strict=True):
        if r.p_vs_base >= 0.05:
            ax.text(r.capcal_avg + 0.002, yi, "n.s.", fontsize=6.5, color=INK2, va="center")
    ax.set_yticks(y, list(df.name))
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.7, len(df) - 0.1)
    ax.set_xlabel("mean nDCG@10 over DL19–DL23 (CapCal)")
    ax.set_title("α schedule and decoding context (Qwen3-0.6B)", pad=14)
    _save(fig, out, "calibration_strength_ablation")
    return df


def fig_alpha_saturation(out: Path) -> dict[str, float]:
    """Normalised entropy per decoding step, against the threshold where alpha hits its cap."""
    import matplotlib.pyplot as plt

    per_step: dict[int, list[float]] = defaultdict(list)
    capped = total = 0
    for _, t in traces("ablation-alpha", "norm-b10"):
        for k, s in enumerate(t["capcal"]):
            n = len(s["candidates"])
            if n < 2:
                continue
            h = s["entropy"] / math.log(n)
            per_step[k].append(h)
            total += 1
            capped += 5 * h >= 2.0
    steps = sorted(per_step)
    q = np.array([np.percentile(per_step[k], [10, 25, 50, 75, 90]) for k in steps])
    x = np.array(steps) + 1

    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    ax.fill_between(x, q[:, 0], q[:, 4], color=BLUE, alpha=0.12, lw=0, label="10–90th percentile")
    ax.fill_between(x, q[:, 1], q[:, 3], color=BLUE, alpha=0.25, lw=0, label="25–75th percentile")
    ax.plot(x, q[:, 2], color=BLUE, lw=2, label="median")
    ax.axhline(0.4, color=ORANGE, lw=1.5)
    share = capped / total
    ax.text(
        x[-1],
        0.41,
        f"above 0.4 the authors' α = min(5·H/log N, 2) is capped at 2  ({share:.1%} of steps)",
        color=INK,
        fontsize=7,
        ha="right",
        va="bottom",
    )
    ax.set_xlabel("decoding step (rank being filled)")
    ax.set_ylabel("H / log N")
    ax.set_xlim(1, x[-1])
    ax.set_ylim(0, 1)
    ax.set_xticks([1, 5, 10, 15, 19])
    ax.legend(loc="lower left", ncol=3)
    ax.set_title("Normalised entropy of P(d | x) during calibrated decoding")
    _save(fig, out, "adaptive_alpha_saturation")
    return {"share_capped": share, "steps": total}


# --------------------------------------------------------------------------------- RQ3
def _prior_matrix(exp: str, variant: str, n: int = 20) -> np.ndarray:
    """Mean of P(d_i | x_empty) / uniform per (step, identifier); NaN where never a candidate."""
    acc = np.zeros((n, n))
    cnt = np.zeros((n, n))
    for _, t in traces(exp, variant):
        for k, s in enumerate(t["capcal"]):
            tot = sum(s["same"])
            if tot <= 0:
                continue
            m = len(s["candidates"])
            for ident, p in zip(s["candidates"], s["same"], strict=True):
                acc[k, ident - 1] += (p / tot) * m
                cnt[k, ident - 1] += 1
    with np.errstate(invalid="ignore"):
        return np.where(cnt >= 20, acc / np.maximum(cnt, 1), np.nan)


def _first_step_prior(exp: str, variant: str, key: str = "same") -> np.ndarray:
    rows = []
    for _, t in traces(exp, variant):
        s = t["capcal" if key == "same" else "base"][0]
        p = np.array(s[key], dtype=float)
        rows.append(p / p.sum())
    return np.mean(rows, axis=0)


def fig_position_prior(out: Path) -> dict[str, list[float]]:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    curves = {
        "code-default string": _first_step_prior("ablation-alpha", "norm-b10"),
        "empty (a space)": _first_step_prior("table3", "empty"),
        "passage[1] content": _first_step_prior("table3", "passage1"),
    }
    real = _first_step_prior("ablation-alpha", "norm-b10", key="real")
    mat = _prior_matrix("ablation-alpha", "norm-b10")

    fig, (a, b) = plt.subplots(
        1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.3}
    )
    pos = np.arange(1, 21)
    a.axhline(1 / 20, color=MUTED, lw=1, ls=(0, (3, 2)))
    a.text(6.5, 1 / 20 * 1.08, "uniform (1/20)", color=INK2, fontsize=7, ha="center", va="bottom")
    a.plot(pos, real, color=INK2, lw=1.5, ls=(0, (1, 1.5)), label="real passages P(d | x)")
    for (lab, c), col in zip(curves.items(), (BLUE, ORANGE, AQUA), strict=True):
        a.plot(pos, c, color=col, lw=2, marker="o", ms=3, label=f"placeholder: {lab}")
    a.set_yscale("log")
    a.set_xticks([1, 5, 10, 15, 20])
    a.set_xlabel("identifier [i] (input position)")
    a.set_ylabel("probability of being ranked first")
    a.set_title("(a) First step, mean over 308 queries")
    a.legend(loc="upper right", fontsize=6.5)

    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    finite = mat[np.isfinite(mat)]
    lim = max(finite.max(), 1 / max(finite.min(), 1e-3))
    im = b.imshow(
        mat, cmap=cmap, norm=LogNorm(1 / lim, lim), aspect="auto", extent=(0.5, 20.5, 20.5, 0.5)
    )
    b.set_xticks([1, 5, 10, 15, 20])
    b.set_yticks([1, 5, 10, 15, 20])
    b.set_xlabel("identifier [i]")
    b.set_ylabel("decoding step")
    b.grid(False)
    b.set_title("(b) Prior ÷ uniform at every step")
    cb = fig.colorbar(im, ax=b, fraction=0.05, pad=0.02)
    cb.set_label("× uniform (log)")
    cb.outline.set_visible(False)
    _save(fig, out, "first_rank_position_prior")
    return {k: v.tolist() for k, v in {**curves, "real": real}.items()}


def fig_position_effect(out: Path) -> pd.DataFrame:
    """Mean output rank per input position, for non-relevant and relevant candidates."""
    import matplotlib.pyplot as plt

    qrels = {d: load_qrels(q) for d, q in QRELS.items()}
    systems = [
        ("base, “[[” (authors' decoding)", "ablation-alpha", "norm-b10", "base", MUTED),
        ("CapCal, authors' setting", "ablation-alpha", "norm-b10", "capcal", BLUE),
        ("base, single “[”", "ablation-alpha", "adaptive-single-bracket", "base", AQUA),
    ]
    rows = []
    for label, exp, var, system, _ in systems:
        for d, r in rankings(exp, var):
            ids = r[f"{system}_identifiers"]
            docs = r[f"{system}_doc_ids"]
            for out_rank, (ident, doc) in enumerate(zip(ids, docs, strict=True), start=1):
                grade = qrels[d].get(r["query_id"], {}).get(doc, 0)
                rows.append(
                    {
                        "system": label,
                        "in_pos": ident,
                        "out_rank": out_rank,
                        "group": "relevant (grade ≥ 2)"
                        if grade >= 2
                        else ("non-relevant (grade 0)" if grade == 0 else "other"),
                    }
                )
    df = pd.DataFrame(rows)
    df = df[df.group != "other"]
    agg = df.groupby(["group", "system", "in_pos"]).out_rank.mean().reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, group in zip(axes, ["non-relevant (grade 0)", "relevant (grade ≥ 2)"], strict=True):
        for label, *_, color in systems:
            s = agg[(agg.group == group) & (agg.system == label)]
            ax.plot(s.in_pos, s.out_rank, color=color, lw=2, marker="o", ms=3, label=label)
        ax.axhline(
            10.5, color=INK2, lw=1, ls=(0, (3, 2)), zorder=1, label="no position effect (10.5)"
        )
        ax.set_title(f"{'(a)' if 'non' in group else '(b)'} {group}")
        ax.set_xlabel("input position [i]")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_ylim(20.5, 0.5)  # rank 1 at the top
    axes[0].set_ylabel("mean output rank (1 = top)")
    _legend_below(fig, axes[0], ncol=4)
    _save(fig, out, "position_effect")
    return agg


# ------------------------------------------------------------------------------- tables
def _f(x) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.4f}"


def tex_table3(df: pd.DataFrame, out: Path) -> None:
    t1 = table1_scores("adaptive")
    paper_base = load_experiment("table3")["paper"][MODEL]["fixed-string"]["base"]
    lines = [
        r"\begin{tabular}{l" + "c" * 6 + "}",
        r"\toprule",
        "Placeholder & " + " & ".join(LABELS) + r" & Avg \\",
        r"\midrule",
        "Base (no calibration) & "
        + " & ".join(
            f"{_f(t1['base'][d])} ({_f(paper_base[q])})"
            for d, q in zip(EVAL_SETS, QRELS.values(), strict=True)
        )
        + f" & {_f(mean(t1['base'].values()))} ({_f(mean(paper_base.values()))})"
        + r" \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        cells = [
            f"{_f(r[f'ours_{d}'])}" + (f" ({_f(r[f'paper_{d}'])})" if r[f"paper_{d}"] else "")
            for d in EVAL_SETS
        ]
        avg = _f(r.ours_avg) + (f" ({_f(r.paper_avg)})" if r.paper_avg else "")
        name = r["name"].replace("×", r"$\times$")
        lines.append(f"{name} & " + " & ".join(cells) + f" & {avg}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "placeholder_ablation.tex").write_text("\n".join(lines) + "\n")
    print("  placeholder_ablation.tex")


def tex_table4(out: Path) -> None:
    paper = load_experiment("table4")["paper"][MODEL]["alpha-ids"]
    t1 = table1_scores("adaptive")
    blocks = [
        ("Numeric, authors' scoring (Table 1)", t1, None),
        ("Numeric, full-sequence scoring", dataset_scores("table4", "numeric-sequence"), None),
        ("Alphabetical, full-sequence scoring", dataset_scores("table4", "alpha-ids"), paper),
    ]
    lines = [
        r"\begin{tabular}{ll" + "c" * 6 + "}",
        r"\toprule",
        "Identifiers & & " + " & ".join(LABELS) + r" & Avg \\",
        r"\midrule",
    ]
    for name, s, ref in blocks:
        for i, system in enumerate(("base", "capcal")):
            cells = []
            for d, q in zip(EVAL_SETS, QRELS.values(), strict=True):
                cells.append(_f(s[system][d]) + (f" ({_f(ref[system][q])})" if ref else ""))
            avg = _f(mean(s[system].values())) + (
                f" ({_f(mean(ref[system].values()))})" if ref else ""
            )
            label = name if i == 0 else ""
            lines.append(
                f"{label} & {'Base' if system == 'base' else 'CapCal'} & "
                + " & ".join(cells)
                + f" & {avg}"
                + r" \\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    (out / "identifier_ablation.tex").write_text("\n".join(lines) + "\n")
    print("  identifier_ablation.tex")


def tex_ablation(df: pd.DataFrame, out: Path) -> None:
    lines = [
        r"\begin{tabular}{l" + "c" * 7 + "}",
        r"\toprule",
        r"$\alpha$ schedule & " + " & ".join(LABELS) + r" & Avg & $p$ \\",
        r"\midrule",
        "Base, ``[['' & "
        + " & ".join(_f(x) for x in dataset_scores("ablation-alpha", "norm-b10")["base"].values())
        + f" & {_f(df.base_avg.iloc[0])} & "
        + r"\\",
    ]
    for _, r in df.iterrows():
        if r.variant == "adaptive-single-bracket":
            s = dataset_scores("ablation-alpha", r.variant)["base"]
            lines.append(r"\midrule")
            lines.append(
                "Base, single ``['' & "
                + " & ".join(_f(x) for x in s.values())
                + f" & {_f(r.base_avg)} & "
                + r"\\"
            )
        name = r["name"].replace("α", r"$\alpha$").replace("·", r"$\cdot$")
        name = name.replace("“[”", "``[''").replace("(Table 1)", "(Tab.~1)")
        p = f"{r.p_vs_base:.1e}" if r.p_vs_base < 0.001 else f"{r.p_vs_base:.3f}"
        lines.append(
            f"{name} & "
            + " & ".join(_f(r[f"capcal_{d}"]) for d in EVAL_SETS)
            + f" & {_f(r.capcal_avg)} & {p}"
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "ablation_alpha.tex").write_text("\n".join(lines) + "\n")
    print("  ablation_alpha.tex")


# --------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    out = args.out or paths.results_root() / "figures"
    tex = paths.results_root() / "tables" / "report"
    tex.mkdir(parents=True, exist_ok=True)
    _style()

    print(f"figures -> {out}")
    t3 = fig_table3(out)
    ab = fig_alpha_ablation(out)
    sat = fig_alpha_saturation(out)
    prior = fig_position_prior(out)
    fig_position_effect(out)
    print(f"tables -> {tex}")
    tex_table3(t3, tex)
    tex_table4(tex)
    tex_ablation(ab, tex)

    summary = {
        "alpha_capped_share": sat["share_capped"],
        "alpha_steps": sat["steps"],
        "first_step_prior": {k: [round(x, 4) for x in v] for k, v in prior.items()},
        "table3": t3[["variant", "ours_avg", "paper_avg"]].to_dict("records"),
        "ablation": ab[["variant", "base_avg", "capcal_avg", "p_vs_base"]].to_dict("records"),
    }
    (tex / "design_and_position_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"  design_and_position_summary.json (α capped in {sat['share_capped']:.1%} of {sat['steps']} steps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
