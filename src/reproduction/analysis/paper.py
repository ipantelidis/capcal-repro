"""LaTeX tables and figures for the report, in the ACM ``acmart``/``sigconf`` format (SIGIR 2027).

    python -m reproduction.analysis.paper [--out results/paper]

Writes ``<out>/tables/*.tex`` (one table environment each, booktabs, caption above),
``<out>/figures/*.pdf|png`` sized for the two-column layout (3.33 in / 7.0 in, fonts embedded),
``<out>/capcal-macros.tex`` (the one macro the tables use) and ``<out>/figures.tex`` (figure
environments with captions and the ``\\Description`` ACM requires).

All scores are nDCG@10 x 100 with the authors' pool scorer on the authors' query sets, as in
the paper's Tables 3 and 4. Differences are ours - paper. Table 1 is not produced here.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from reproduction import paths
from reproduction.analysis import rq2_rq3 as r
from reproduction.config import load_experiment

SETS = r.EVAL_SETS
QRELS_KEYS = list(r.QRELS.values())  # paper keys dl19..dl23, same order as SETS
COL_W, PAGE_W = 3.33, 7.0  # acmart sigconf column and text width, inches
BLUE, AQUA, VIOLET, GREY = "#2a78d6", "#1baf7a", "#6250d6", "#8b919a"
INK, INK2, MUTED, GRIDC = "#13161b", "#4b525c", "#858c96", "#e6e8ec"


# ---------------------------------------------------------------------------- formatting
def pct(x: float | None) -> str:
    return "--" if x is None else f"{100 * x:.2f}"


def signed(d: float) -> str:
    v = 100 * d
    if abs(v) < 0.005:
        return "0.00"
    return ("$+$" if v > 0 else "$-$") + f"{abs(v):.2f}"


def cell(ours: float, paper: float | None, *, bold: bool = False) -> str:
    """``ours`` with ``ours - paper`` as a small grey subscript."""
    v = pct(ours)
    if bold:
        v = rf"\textbf{{{v}}}"
    return v if paper is None else rf"{v}\dd{{{signed(ours - paper)}}}"


def pval(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


MACROS = r"""% Macro used by the CapCal reproduction tables (acmart already loads booktabs and xcolor).
% \dd{<difference>}: difference to the paper (ours - paper), set small and grey after a value.
\providecommand{\dd}[1]{\textsubscript{\textcolor{gray}{#1}}}
"""


def _table(
    env: str, label: str, caption: str, colspec: str, body: list[str], size=r"\small"
) -> str:
    return "\n".join(
        [
            rf"\begin{{{env}}}[t]",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            size,
            r"\setlength{\tabcolsep}{4pt}",
            rf"\begin{{tabular}}{{{colspec}}}",
            r"\toprule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            rf"\end{{{env}}}",
            "",
        ]
    )


# ------------------------------------------------------------------------------- Table 3
PLACEHOLDERS_TEX = {
    "fixed-string": r"Fixed string (code default)$^\dagger$",
    "fixed-string-paper": r"Fixed string (``This is a placeholder'')",
    "passage1": "Passage[1] content",
    "empty": "Empty (a space)",
    "space-x20": r"Space $\times$ 20",
    "random-x20": r"Random $\times$ 20",
    "space-len1": r"Space $\times$ len[1]",
    "random-len1": r"Random $\times$ len[1]",
    "space-leni": r"Space $\times$ len[$i$]",
}


def table3() -> str:
    paper = load_experiment("table3")["paper"][r.MODEL]
    t1 = r.table1_scores("adaptive")
    rows = []
    for v in PLACEHOLDERS_TEX:
        ours = t1 if v == "fixed-string" else r.dataset_scores("table3", v)
        ref = paper.get(v, {}).get("capcal")
        vals = [ours["capcal"][d] for d in SETS]
        refs = [ref[q] for q in QRELS_KEYS] if ref else [None] * 5
        rows.append((v, vals, refs))
    best = [max(rw[1][i] for rw in rows) for i in range(5)]
    best_avg = max(r.mean(rw[1]) for rw in rows)

    base = [t1["base"][d] for d in SETS]
    pbase = [paper["fixed-string"]["base"][q] for q in QRELS_KEYS]
    head = "Placeholder & " + " & ".join(r.LABELS) + r" & Avg & Paper avg \\"
    body = [head, r"\midrule"]
    body.append(
        "No calibration (base) & "
        + " & ".join(cell(o, p) for o, p in zip(base, pbase, strict=True))
        + f" & {cell(r.mean(base), r.mean(pbase))} & {pct(r.mean(pbase))}"
        + r" \\"
    )
    body.append(r"\midrule")
    for v, vals, refs in rows:
        cells = [cell(o, p, bold=o == b) for o, p, b in zip(vals, refs, best, strict=True)]
        avg, pavg = r.mean(vals), (r.mean(refs) if refs[0] is not None else None)
        body.append(
            f"{PLACEHOLDERS_TEX[v]} & "
            + " & ".join(cells)
            + f" & {cell(avg, pavg, bold=avg == best_avg)} & {pct(pavg)}"
            + r" \\"
        )
    caption = (
        r"Placeholder content and length (paper Table 3), Qwen3-0.6B with the authors' adaptive "
        r"$\alpha$. nDCG@10 $\times$ 100; subscripts give the difference to the paper (ours $-$ "
        r"paper). Best placeholder per column in bold. $^\dagger$Our Table~1 run. Lengths are "
        r"counted in tokens and random placeholders use random word tokens; the paper specifies "
        r"neither."
    )
    return _table("table*", "tab:placeholders", caption, "l" + "r" * 7, body)


# ------------------------------------------------------------------------------- Table 4
def table4() -> str:
    paper = load_experiment("table4")["paper"][r.MODEL]["alpha-ids"]
    t1 = r.table1_scores("adaptive")
    seq = r.dataset_scores("table4", "numeric-sequence")
    alpha = r.dataset_scores("table4", "alpha-ids")
    n = len(SETS) + 2
    body = [" & " + " & ".join(r.LABELS) + r" & Avg \\", r"\midrule"]

    def block(title: str, s: dict, ref: dict | None = None) -> None:
        body.append(rf"\multicolumn{{{n}}}{{l}}{{\textit{{{title}}}}} \\")
        for system, name in (("base", "Base"), ("capcal", "CapCal")):
            vals = [s[system][d] for d in SETS]
            body.append(
                rf"\quad {name} & "
                + " & ".join(pct(x) for x in vals)
                + f" & {pct(r.mean(vals))}"
                + r" \\"
            )
        if ref:
            for system, name in (("base", "Base"), ("capcal", "CapCal")):
                p = [ref[system][q] for q in QRELS_KEYS]
                body.append(
                    rf"\quad {name}, paper & \textcolor{{gray}}{{"
                    + r"} & \textcolor{gray}{".join(pct(x) for x in p)
                    + rf"}} & \textcolor{{gray}}{{{pct(r.mean(p))}}}"
                    + r" \\"
                )
            for system, name in (("base", "Base"), ("capcal", "CapCal")):
                o = [s[system][d] for d in SETS]
                p = [ref[system][q] for q in QRELS_KEYS]
                body.append(
                    rf"\quad $\Delta$ {name} & "
                    + " & ".join(signed(a - b) for a, b in zip(o, p, strict=True))
                    + f" & {signed(r.mean(o) - r.mean(p))}"
                    + r" \\"
                )

    block("Numbers, authors' scoring (Table 1)", t1)
    body.append(r"\midrule")
    block("Numbers, full-sequence scoring", seq)
    body.append(r"\midrule")
    block("Letters [A]--[T], full-sequence scoring", alpha, paper)
    caption = (
        r"Alphabetical identifiers (paper Table 4), Qwen3-0.6B, adaptive $\alpha$, nDCG@10 "
        r"$\times$ 100. Letters need a scoring rule the released code lacks; we score the full "
        r"label $P(\text{label}, \texttt{]})$ and also apply that rule to numbers. "
        r"$\Delta$ = ours $-$ paper."
    )
    return _table("table", "tab:identifiers", caption, "l" + "r" * 6, body, size=r"\footnotesize")


# ----------------------------------------------------------------------- alpha ablation
def alpha_effective() -> dict[str, float]:
    """Mean alpha applied over all calibrated decoding steps, per schedule."""
    out: dict[str, float] = {}
    for v in (
        "norm-b2.5",
        "norm-b10",
        "norm-b5-nocap",
        "raw-b0.5",
        "raw-b1.0",
        "adaptive-single-bracket",
    ):
        a, auth = [], []
        for _, t in r.traces("ablation-alpha", v):
            for s in t["capcal"]:
                n = len(s["candidates"])
                if n < 2:
                    continue
                a.append(s["alpha"])
                if v == "norm-b10":  # the authors' rule, evaluated on identical decoding paths
                    auth.append(min(5 * s["entropy"] / math.log(n), 2.0))
        out[v] = float(np.mean(a))
        if auth:
            out["adaptive"] = float(np.mean(auth))
    out.update({"fixed-0.5": 0.5, "fixed-1.0": 1.0, "fixed-2.0": 2.0, "fixed-3.0": 3.0})
    return out


ABLATION_ROWS = [
    (
        "Fixed $\\alpha$",
        [
            ("fixed-0.5", r"$\alpha = 0.5$"),
            ("fixed-1.0", r"$\alpha = 1.0$"),
            ("fixed-2.0", r"$\alpha = 2.0^\dagger$"),
            ("fixed-3.0", r"$\alpha = 3.0$"),
        ],
    ),
    (
        r"$\min(\beta H / \log N, 2)$, released code",
        [
            ("norm-b2.5", r"$\beta = 2.5$"),
            ("adaptive", r"$\beta = 5$ (authors)$^\dagger$"),
            ("norm-b10", r"$\beta = 10$"),
        ],
    ),
    (
        r"Other entropy schedules",
        [
            ("norm-b5-nocap", r"$5 H / \log N$, no cap"),
            ("raw-b0.5", r"$0.5\,H$ (paper's formula)"),
            ("raw-b1.0", r"$1.0\,H$ (paper's formula)"),
        ],
    ),
]


def _ablation_data():
    rows = {}
    t1 = {"fixed-2.0": r.table1_scores("fixed-2.0"), "adaptive": r.table1_scores("adaptive")}
    for _, items in ABLATION_ROWS:
        for v, _ in items:
            rows[v] = t1.get(v) or r.dataset_scores("ablation-alpha", v)
    rows["adaptive-single-bracket"] = r.dataset_scores("ablation-alpha", "adaptive-single-bracket")
    base = r.per_query("ablation-alpha", "norm-b10", "base")
    pvals = {}
    for v in rows:
        if v == "adaptive-single-bracket":
            pvals[v] = r.paired_p(
                r.per_query("ablation-alpha", v, "base"), r.per_query("ablation-alpha", v, "capcal")
            )
        else:  # Table 1 runs: tested on the beta = 10 run (identical rankings on 305/308 queries)
            src = "norm-b10" if v in ("fixed-2.0", "adaptive") else v
            pvals[v] = r.paired_p(base, r.per_query("ablation-alpha", src, "capcal"))
    return rows, pvals


def table_ablation(eff: dict[str, float]) -> tuple[str, str]:
    rows, pvals = _ablation_data()
    base_avg = r.mean(rows["fixed-0.5"]["base"].values())
    single = rows["adaptive-single-bracket"]
    sb_base, sb_cap = r.mean(single["base"].values()), r.mean(single["capcal"].values())
    # bold every row whose displayed value equals the best displayed value
    best = max(
        pct(r.mean(s["capcal"].values())) for v, s in rows.items() if v != "adaptive-single-bracket"
    )

    # compact, single column
    body = [r"Schedule & $\bar\alpha$ & nDCG@10 & $\Delta$ base & $p$ \\", r"\midrule"]
    body.append(rf"No calibration & 0.00 & {pct(base_avg)} & -- & -- \\")
    for group, items in ABLATION_ROWS:
        body.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{group}}}}} \\")
        for v, name in items:
            avg = r.mean(rows[v]["capcal"].values())
            val = rf"\textbf{{{pct(avg)}}}" if pct(avg) == best else pct(avg)
            body.append(
                rf"\quad {name} & {eff[v]:.2f} & {val} & {signed(avg - base_avg)} & {pval(pvals[v])} \\"
            )
    body += [
        r"\midrule",
        r"\multicolumn{5}{l}{\textit{Single \texttt{[} in the scoring context}} \\",
        rf"\quad No calibration & 0.00 & {pct(sb_base)} & -- & -- \\",
        rf"\quad $\beta = 5$ (authors) & {eff['adaptive-single-bracket']:.2f} & {pct(sb_cap)} & "
        rf"{signed(sb_cap - sb_base)} & {pval(pvals['adaptive-single-bracket'])} \\",
    ]
    caption = (
        r"Calibration strength, Qwen3-0.6B, mean nDCG@10 $\times$ 100 over DL19--DL23. "
        r"$\bar\alpha$: $\alpha$ applied, averaged over all decoding steps. $\Delta$ base and $p$ "
        r"(paired $t$-test, 302 queries) are against the uncalibrated ranking of the same "
        r"decoding. $^\dagger$Our Table~1 runs; their $p$-values come from the $\beta = 10$ run, "
        r"whose rankings are identical on 305 of the 308 queries. The paper reports no such "
        r"ablation."
    )
    compact = _table("table", "tab:alpha", caption, "lrrrr", body)

    # full, per dataset (appendix)
    body = ["Schedule & " + " & ".join(r.LABELS) + r" & Avg \\", r"\midrule"]
    body.append(
        "No calibration & "
        + " & ".join(pct(rows["fixed-0.5"]["base"][d]) for d in SETS)
        + f" & {pct(base_avg)}"
        + r" \\"
    )
    for group, items in ABLATION_ROWS:
        body.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{group}}}}} \\")
        for v, name in items:
            s = rows[v]["capcal"]
            body.append(
                rf"\quad {name} & "
                + " & ".join(pct(s[d]) for d in SETS)
                + f" & {pct(r.mean(s.values()))}"
                + r" \\"
            )
    body += [
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Single \texttt{[} in the scoring context}} \\",
        r"\quad No calibration & "
        + " & ".join(pct(single["base"][d]) for d in SETS)
        + f" & {pct(sb_base)}"
        + r" \\",
        r"\quad $\beta = 5$ (authors) & "
        + " & ".join(pct(single["capcal"][d]) for d in SETS)
        + f" & {pct(sb_cap)}"
        + r" \\",
    ]
    caption = (
        r"Calibration strength per dataset, Qwen3-0.6B, nDCG@10 $\times$ 100 "
        r"(full version of Table~\ref{tab:alpha}). $^\dagger$Our Table~1 runs."
    )
    full = _table("table", "tab:alpha-full", caption, "l" + "r" * 6, body, size=r"\footnotesize")
    return compact, full


# ------------------------------------------------------------------- doubled bracket test
def table_bracket() -> str:
    from scipy import stats

    b2 = r.per_query("ablation-alpha", "norm-b10", "base")
    c2 = r.per_query("ablation-alpha", "norm-b10", "capcal")
    b1 = r.per_query("ablation-alpha", "adaptive-single-bracket", "base")
    c1 = r.per_query("ablation-alpha", "adaptive-single-bracket", "capcal")
    keys = sorted(b2)

    def w(a, b):
        return float(stats.wilcoxon([b[k] for k in keys], [a[k] for k in keys]).pvalue)

    m = {k: r.mean(v.values()) for k, v in {"b2": b2, "c2": c2, "b1": b1, "c1": c1}.items()}
    body = [
        r"Scoring context & Base & CapCal & $\Delta$ & $p_t$ & $p_W$ \\",
        r"\midrule",
        rf"\texttt{{[[}} (released code) & {pct(m['b2'])} & {pct(m['c2'])} & {signed(m['c2'] - m['b2'])} "
        rf"& {pval(r.paired_p(b2, c2))} & {pval(w(b2, c2))} \\",
        rf"\texttt{{[}} (single) & {pct(m['b1'])} & {pct(m['c1'])} & {signed(m['c1'] - m['b1'])} "
        rf"& {pval(r.paired_p(b1, c1))} & {pval(w(b1, c1))} \\",
        r"\midrule",
        rf"$\Delta$ (\texttt{{[}} $-$ \texttt{{[[}}) & {signed(m['b1'] - m['b2'])} & {signed(m['c1'] - m['c2'])} & & & \\",
        rf"$p_t$ & {pval(r.paired_p(b2, b1))} & {pval(r.paired_p(c2, c1))} & & & \\",
    ]
    caption = (
        r"Effect of the scoring context, Qwen3-0.6B with the authors' adaptive $\alpha$. "
        r"The released code feeds ``\texttt{[}'' twice before scoring each identifier. "
        r"nDCG@10 $\times$ 100, mean over the 302 queries of DL19--DL23; $p_t$: paired $t$-test, "
        r"$p_W$: Wilcoxon signed-rank test."
    )
    return _table("table", "tab:bracket", caption, "lrrrrr", body)


# ------------------------------------------------------------------------------ figures
def _style():
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "axes.titleweight": "bold",
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK2,
            "axes.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRIDC,
            "grid.linewidth": 0.5,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "legend.frameon": False,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,  # embedded TrueType, as ACM requires
            "ps.fonttype": 42,
        }
    )


def _save(fig, out: Path, name: str) -> None:
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"  figures/{name}.pdf")


def fig_alpha_sweep(out: Path, eff: dict[str, float]) -> None:
    import matplotlib.pyplot as plt

    rows, _ = _ablation_data()
    avg = {v: r.mean(s["capcal"].values()) * 100 for v, s in rows.items()}
    base = r.mean(rows["fixed-0.5"]["base"].values()) * 100
    sb = rows["adaptive-single-bracket"]

    fig, ax = plt.subplots(figsize=(COL_W, 2.05))
    xs = [0, 0.5, 1, 2, 3]
    ys = [base, avg["fixed-0.5"], avg["fixed-1.0"], avg["fixed-2.0"], avg["fixed-3.0"]]
    ax.plot(
        xs,
        ys,
        color=BLUE,
        lw=1.4,
        marker="o",
        ms=3.5,
        mec="white",
        mew=0.6,
        label=r"fixed $\alpha$",
        zorder=3,
    )
    # label position in data coordinates (None: just above the point); a thin leader joins
    # labels that sit away from their point
    sched = [
        ("adaptive", r"$\beta$=5 (authors), $\beta$=10", (2.2, 55.75)),
        ("norm-b2.5", r"$\beta$=2.5", (2.55, 54.35)),
        ("raw-b1.0", r"$1.0\,H$", (2.35, 53.45)),
        ("raw-b0.5", r"$0.5\,H$", (0.45, 54.45)),
        ("norm-b5-nocap", "no cap", None),
    ]
    for i, (v, lab, at) in enumerate(sched):
        ax.scatter(
            eff[v],
            avg[v],
            marker="D",
            s=16,
            color=VIOLET,
            edgecolor="white",
            linewidth=0.5,
            zorder=4,
            label="entropy schedule" if i == 0 else None,
        )
        if at is None:
            ax.annotate(
                lab,
                (eff[v], avg[v]),
                xytext=(0, 6),
                textcoords="offset points",
                fontsize=6,
                color=INK2,
                ha="center",
            )
        else:
            ax.annotate(
                lab,
                (eff[v], avg[v]),
                xytext=at,
                textcoords="data",
                fontsize=6,
                color=INK2,
                ha="left",
                va="center",
                arrowprops={
                    "arrowstyle": "-",
                    "color": MUTED,
                    "lw": 0.5,
                    "shrinkA": 1,
                    "shrinkB": 3,
                },
            )
    sbx = [0, eff["adaptive-single-bracket"]]
    sby = [r.mean(sb["base"].values()) * 100, r.mean(sb["capcal"].values()) * 100]
    ax.plot(
        sbx,
        sby,
        color=AQUA,
        lw=1.1,
        ls=(0, (3, 2)),
        marker="o",
        ms=3.5,
        mec="white",
        mew=0.6,
        label="single “[” decoding",
        zorder=3,
    )
    ax.set_xlabel(r"$\alpha$ applied (mean over decoding steps)")
    ax.set_ylabel("nDCG@10 (×100)")
    ax.set_xlim(-0.15, 4.5)
    ax.legend(loc="lower right", handlelength=1.6)
    _save(fig, out, "alpha_sweep")


def fig_alpha_saturation(out: Path) -> None:
    import matplotlib.pyplot as plt

    per_step: dict[int, list[float]] = defaultdict(list)
    for _, t in r.traces("ablation-alpha", "norm-b10"):
        for k, s in enumerate(t["capcal"]):
            n = len(s["candidates"])
            if n >= 2:
                per_step[k].append(s["entropy"] / math.log(n))
    steps = sorted(per_step)
    q = np.array([np.percentile(per_step[k], [10, 25, 50, 75, 90]) for k in steps])
    x = np.array(steps) + 1
    fig, ax = plt.subplots(figsize=(COL_W, 1.45))
    ax.fill_between(x, q[:, 0], q[:, 4], color=BLUE, alpha=0.13, lw=0, label="10–90th pct.")
    ax.fill_between(x, q[:, 1], q[:, 3], color=BLUE, alpha=0.28, lw=0, label="25–75th pct.")
    ax.plot(x, q[:, 2], color=BLUE, lw=1.4, label="median")
    ax.axhline(0.4, color="#d9622e", lw=1)
    ax.text(
        x[-1],
        0.42,
        r"$\alpha$ = 2 (cap) above this line",
        fontsize=6,
        color=INK2,
        ha="right",
        va="bottom",
    )
    ax.set_xlim(1, x[-1])
    ax.set_ylim(0, 1)
    ax.set_xticks([1, 5, 10, 15, 19])
    ax.set_xlabel("decoding step")
    ax.set_ylabel(r"$H / \log N$")
    ax.legend(loc="lower left", ncol=3, handlelength=1.2, columnspacing=1.0)
    _save(fig, out, "alpha_saturation")


def fig_first_rank(out: Path) -> None:
    import matplotlib.pyplot as plt

    panels = [
        ("Real passages", r._first_step_prior("ablation-alpha", "norm-b10", key="real"), INK2),
        ("No content (every passage a space)", r._first_step_prior("table3", "empty"), VIOLET),
        (
            "Placeholder used by CapCal (code default)",
            r._first_step_prior("ablation-alpha", "norm-b10"),
            BLUE,
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_W, 1.55), sharey=True)
    pos = np.arange(1, 21)
    for ax, (title, p, col) in zip(axes, panels, strict=True):
        alphas = [1.0] + [0.55] * 19
        for i in range(20):
            ax.bar(pos[i], p[i], width=0.75, color=col, alpha=alphas[i], lw=0)
        ax.axhline(0.05, color=INK2, lw=0.7, ls=(0, (3, 2)))
        ax.text(7, 0.06, "uniform (5%)", fontsize=6, color=INK2, ha="center", va="bottom")
        ax.text(
            1,
            p[0] + 0.015,
            f"{100 * p[0]:.0f}%",
            fontsize=6.5,
            color=INK,
            ha="center",
            va="bottom",
            fontweight="bold",
        )
        ax.set_title(title, loc="left")
        ax.set_xticks([1, 5, 10, 15, 20], ["[1]", "[5]", "[10]", "[15]", "[20]"])
        ax.set_xlim(0.3, 20.7)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("input position")
    axes[0].set_ylabel("P(ranked first), mean")
    axes[0].set_ylim(0, 0.75)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    _save(fig, out, "first_rank")


def top10_by_group() -> dict:
    qrels = {d: r.load_qrels(q) for d, q in r.QRELS.items()}
    systems = {
        "base_dd": ("norm-b10", "base"),
        "capcal": ("norm-b10", "capcal"),
        "base_single": ("adaptive-single-bracket", "base"),
    }

    def group(i: int) -> str:
        return "1" if i == 1 else ("2-9" if i <= 9 else "10-20")

    out = {}
    for key, (var, system) in systems.items():
        acc = defaultdict(lambda: [0, 0])
        for d, row in r.rankings("ablation-alpha", var):
            for rank, (ident, doc) in enumerate(
                zip(row[f"{system}_identifiers"], row[f"{system}_doc_ids"], strict=True), start=1
            ):
                g = qrels[d].get(row["query_id"], {}).get(doc, 0)
                rel = "rel" if g >= 2 else ("nonrel" if g == 0 else None)
                if rel:
                    a = acc[(rel, group(ident))]
                    a[0] += rank <= 10
                    a[1] += 1
        out[key] = {k: v[0] / v[1] for k, v in acc.items()}
    return out


def fig_top10(out: Path) -> None:
    import matplotlib.pyplot as plt

    t = top10_by_group()
    groups = [("1", "[1]"), ("2-9", "[2]–[9]"), ("10-20", "[10]–[20]")]
    systems = [
        ("base_dd", "no calibration, “[[” (released code)", GREY),
        ("capcal", "CapCal, released code", BLUE),
        ("base_single", "no calibration, single “[”", AQUA),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.75), sharey=True)
    for ax, (rel, title) in zip(
        axes, [("nonrel", "Non-relevant (grade 0)"), ("rel", "Relevant (grade ≥ 2)")], strict=True
    ):
        for gi, (g, _) in enumerate(groups):
            for si, (k, lab, col) in enumerate(systems):
                v = t[k][(rel, g)]
                x = gi + (si - 1) * 0.3
                ax.bar(x, v, width=0.27, color=col, lw=0, label=lab if gi == 0 else None)
                inside = v >= 0.9  # tall neighbouring bars: label inside so the numbers don't touch
                ax.text(
                    x,
                    v - 0.03 if inside else v + 0.02,
                    f"{100 * v:.0f}",
                    fontsize=4.6,
                    ha="center",
                    va="top" if inside else "bottom",
                    color="white" if inside else INK2,
                )
        ax.set_xticks(range(3), [g[1] for g in groups])
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 1.12)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("input position")
    axes[0].set_ylabel("in top 10")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, handlelength=1.0
    )
    _save(fig, out, "top10_by_position")


FIGURES_TEX = r"""% Figures for the CapCal reproduction (acmart sigconf). Put the PDFs in figures/.

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{figures/alpha_sweep.pdf}
  \caption{nDCG@10 (mean over DL19--DL23, Qwen3-0.6B) against the calibration strength
    $\alpha$ actually applied. Entropy-based schedules are placed at their mean $\alpha$ over
    all decoding steps; none beats a fixed $\alpha$ of the same strength.}
  \Description{Line chart of nDCG@10 against alpha. Fixed alpha rises from 49.4 at alpha 0 to
    55.2 at alpha 2 and falls to 52.8 at alpha 3. Entropy-based schedules lie on or below this
    curve. With a single bracket, the uncalibrated ranking already reaches 54.9.}
  \label{fig:alpha-sweep}
\end{figure}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{figures/alpha_saturation.pdf}
  \caption{Normalised entropy of $P(d \mid x)$ per decoding step under the released
    adaptive rule $\alpha_k = \min(5 H / \log N, 2)$. Above 0.4, $\alpha$ is capped at 2,
    which holds in 99.1\% of the 5,852 steps.}
  \Description{Band chart: the median normalised entropy stays between 0.58 and 0.9 at every
    decoding step, well above the threshold of 0.4.}
  \label{fig:alpha-saturation}
\end{figure}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/first_rank.pdf}
  \caption{Probability that Qwen3-0.6B assigns to each input position for the first rank,
    averaged over 308 queries (DL19--DL23). The dashed line is a uniform 5\%. With real
    passages, position~1 is also the retriever's top candidate on DL21--DL23, so part of its
    probability reflects relevance; the two placeholder panels contain no content.}
  \Description{Three bar charts. With real passages, position 1 receives on average 53\% of
    the first-rank probability, and the uncalibrated ranking places it first in 94.5\% of the
    queries. With every passage replaced by a space, position 1 receives 66\%. With the
    placeholder text used by the released code, it receives 23\%, while positions 16 to 20
    together receive 43\%.}
  \label{fig:first-rank}
\end{figure*}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{figures/top10_by_position.pdf}
  \caption{Share of passages that reach the top 10, by input position, for non-relevant and
    relevant passages. Without position bias, bars of one colour would be level.}
  \Description{Grouped bar charts. Without calibration and with the doubled bracket, only 11\%
    of non-relevant and 38\% of relevant passages at positions 2 to 9 reach the top 10, against
    68\% and 70\% at positions 10 to 20. CapCal levels these groups, but 96\% of
    non-relevant passages at position 1 still reach the top 10.}
  \label{fig:top10}
\end{figure}
"""


# --------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    out = args.out or paths.results_root() / "paper"
    tables, figs = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)

    (out / "capcal-macros.tex").write_text(MACROS)
    (out / "figures.tex").write_text(FIGURES_TEX)
    eff = alpha_effective()
    compact, full = table_ablation(eff)
    for name, tex in [
        ("placeholder_ablation", table3()),
        ("identifier_ablation", table4()),
        ("calibration_strength_ablation", compact),
        ("calibration_strength_ablation_full", full),
        ("bracket_ablation", table_bracket()),
    ]:
        (tables / f"{name}.tex").write_text(tex)
        print(f"  tables/{name}.tex")

    _style()
    fig_alpha_sweep(figs, eff)
    fig_alpha_saturation(figs)
    fig_first_rank(figs)
    fig_top10(figs)
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
