"""RQ5: position bias and the CapCal gain per model size (Qwen3-0.6B, 1.7B, 4B, 8B).

    python -m reproduction.analysis.size_bias [--out results/paper]

Reads ``results/runs/size-bias`` (configs/experiments/size-bias.yaml). Writes
``figures/size_bias.pdf|png``, ``tables/model_size_gain.tex``, ``tables/model_size_bias.tex``
and ``size_bias.json``. Every run must be present; nothing is skipped or substituted.

Effectiveness: nDCG@10, the authors' pool scorer and query sets (302 queries). Gains are tested
per query, pooled over the five sets, with Holm correction over the eight model/context pairs.

Bias in rankings is measured on DL19 and DL20 only (97 queries). Their candidates are sorted by
document id, so the input position says almost nothing about relevance. On DL21-DL23 the order
is BM25's and position correlates with relevance, so the same measures would mix the two.

* first   share of queries whose top-ranked passage is the one at input position 1 (5% if
          position played no role);
* tv      mean total variation distance of P(output rank | input position) from uniform. A finite
          sample is never flat, so ``tv_null`` gives the value for random rankings.

The placeholder prior is content-free, so it uses all 308 queries: the probability of [1] at the
first decoding step, normalised over the 20 identifiers.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from reproduction import paths
from reproduction.analysis import paper as pp
from reproduction.analysis import rq2_rq3 as r

MODELS = [("qwen3-0.6b", 0.6), ("qwen3-1.7b", 1.7), ("qwen3-4b", 4.0), ("qwen3-8b", 8.0)]
CONTEXTS = ["authors", "single-bracket"]
SYSTEMS = ["base", "capcal"]
CLEAN_SETS = ["dl19-qrels", "dl20-qrels"]
N = 20


def _lines(model: str, dataset: str, context: str, name: str):
    path = paths.results_root() / "runs" / "size-bias" / model / dataset / context / r.SEED / name
    opener = gzip.open if name.endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            yield json.loads(line)


def total_variation(counts: np.ndarray) -> float:
    rows = counts / counts.sum(axis=1, keepdims=True)
    return float(0.5 * np.abs(rows - 1 / counts.shape[1]).sum(axis=1).mean())


def tv_null(n_queries: int, draws: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Mean and 97.5th percentile of the TV of ``n_queries`` uniformly random rankings."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(N)
    values = []
    for _ in range(draws):
        counts = np.zeros((N, N))
        for _ in range(n_queries):
            counts[rng.permutation(N), ranks] += 1
        values.append(total_variation(counts))
    return float(np.mean(values)), float(np.percentile(values, 97.5))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(max(0, centre - half)), float(min(1, centre + half))


def holm(ps: list[float]) -> list[float]:
    out, running = [0.0] * len(ps), 0.0
    for k, i in enumerate(np.argsort(ps)):
        running = max(running, min(1.0, ps[i] * (len(ps) - k)))
        out[i] = running
    return out


def effectiveness(model: str, context: str) -> dict:
    from scipy import stats

    rows = [(d, q) for d in r.EVAL_SETS for q in _lines(model, d, context, "per_query.jsonl")]
    scores = {s: np.array([q[r.SCORE.format(s)] for _, q in rows]) for s in SYSTEMS}
    sets = np.array([d for d, _ in rows])
    macro = {s: float(np.mean([scores[s][sets == d].mean() for d in r.EVAL_SETS])) for s in SYSTEMS}
    diff = scores["capcal"] - scores["base"]
    boot = np.random.default_rng(0).integers(0, len(diff), (10000, len(diff)))
    ci = np.percentile(diff[boot].mean(axis=1), [2.5, 97.5])
    return {
        "n": len(diff),
        **macro,
        "gain": float(diff.mean()),
        "ci": [float(x) for x in ci],
        "p": float(stats.ttest_rel(scores["capcal"], scores["base"]).pvalue),
    }


def ranking_bias(model: str, context: str, system: str) -> dict:
    counts, first, n = np.zeros((N, N)), 0, 0
    for d in CLEAN_SETS:
        for row in _lines(model, d, context, "rankings.jsonl"):
            ids = row[f"{system}_identifiers"]
            if len(ids) != N:
                raise ValueError(f"{model}/{d}/{row['query_id']}: {len(ids)} candidates")
            counts[np.array(ids) - 1, np.arange(N)] += 1
            first += ids[0] == 1
            n += 1
    return {"n": n, "first": first / n, "ci": wilson(first, n), "tv": total_variation(counts)}


def traces(model: str, context: str) -> dict:
    prior, capped, steps = [], 0, 0
    for d in r.TRACE_SETS:
        for row in _lines(model, d, context, "trace.jsonl.gz"):
            same = row["capcal"][0]["same"]
            prior.append(same[0] / sum(same))
            for step in row["capcal"]:
                if len(step["candidates"]) > 1:
                    steps += 1
                    capped += step["alpha"] >= 1.9999
    return {"prior_first": float(np.mean(prior)), "n": len(prior), "alpha_capped": capped / steps}


def collect() -> dict:
    rows = []
    for model, size in MODELS:
        for context in CONTEXTS:
            rows.append(
                {
                    "model": model,
                    "size": size,
                    "context": context,
                    "ndcg": effectiveness(model, context),
                    "bias": {s: ranking_bias(model, context, s) for s in SYSTEMS},
                    **traces(model, context),
                }
            )
        print(f"  {model}")
    for row, p in zip(rows, holm([row["ndcg"]["p"] for row in rows]), strict=True):
        row["ndcg"]["p_holm"] = p
    n = rows[0]["bias"]["base"]["n"]
    mean, upper = tv_null(n)
    return {"rows": rows, "n_bias": n, "tv_null": mean, "tv_null_upper": upper}


# -------------------------------------------------------------------------------- tables
def _name(model: str) -> str:
    return "Qwen3-" + model.split("-")[1].upper()


def _context(context: str) -> str:
    return r"\texttt{[[}" if context == "authors" else r"\texttt{[}"


def table_gain(data: dict) -> str:
    body = [r"Model & Context & Base & CapCal & $\Delta$ & 95\% CI & $p$ \\", r"\midrule"]
    for i, row in enumerate(data["rows"]):
        e = row["ndcg"]
        lo, hi = (pp.signed(x) for x in e["ci"])
        delta = pp.signed(e["gain"])
        body.append(
            " & ".join(
                [
                    _name(row["model"]) if i % 2 == 0 else "",
                    _context(row["context"]),
                    pp.pct(e["base"]),
                    pp.pct(e["capcal"]),
                    delta,
                    f"[{lo}, {hi}]",
                    pp.pval(e["p_holm"]),
                ]
            )
            + r" \\"
        )
    caption = (
        r"CapCal gain per model size with the released scoring context (\texttt{[[}) and a single "
        r"bracket (\texttt{[}). Base and CapCal: nDCG@10 $\times$ 100, mean of the five DL sets. "
        r"$\Delta$: mean per-query gain over all 302 queries, with bootstrap 95\% CI and "
        r"Holm-corrected paired $t$-test."
    )
    return pp._table("table", "tab:size-gain", caption, "llrrrcr", body, size=r"\footnotesize")


def table_bias(data: dict) -> str:
    body = [
        r" & & \multicolumn{2}{c}{[1] first (\%)} & \multicolumn{2}{c}{TV} & Prior & Cap \\",
        r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}",
        r"Model & Context & Base & CapCal & Base & CapCal & [1] (\%) & (\%) \\",
        r"\midrule",
    ]
    for i, row in enumerate(data["rows"]):
        b, c = row["bias"]["base"], row["bias"]["capcal"]
        body.append(
            " & ".join(
                [
                    _name(row["model"]) if i % 2 == 0 else "",
                    _context(row["context"]),
                    f"{100 * b['first']:.1f}",
                    f"{100 * c['first']:.1f}",
                    f"{b['tv']:.2f}",
                    f"{c['tv']:.2f}",
                    f"{100 * row['prior_first']:.1f}",
                    f"{100 * row['alpha_capped']:.0f}",
                ]
            )
            + r" \\"
        )
    caption = (
        r"Position bias per model size. [1] first: queries whose top-ranked passage is input "
        r"position~1 (5\% without bias). TV: total variation of the output rank given the input "
        rf"position from uniform (random rankings: {data['tv_null']:.2f}). Both on DL19 and DL20 "
        rf"({data['n_bias']} queries), where candidates are sorted by document id. Prior: mean "
        r"placeholder probability of [1] at the first step; Cap: decoding steps with $\alpha = 2$ "
        r"(both on all 308 queries)."
    )
    return pp._table("table", "tab:size-bias", caption, "llrrrrrr", body, size=r"\footnotesize")


# -------------------------------------------------------------------------------- figure
def figure(data: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    by = {(row["model"], row["context"]): row for row in data["rows"]}
    x = np.arange(len(MODELS))
    fig, axes = plt.subplots(1, 3, figsize=(pp.PAGE_W, 1.8), gridspec_kw={"wspace": 0.34})

    def plot(ax, y, err, colour, marker, ls, label, shift):
        yerr = None if err is None else np.abs(np.array(err).T - np.array(y))
        ax.errorbar(
            x + shift, y, yerr=yerr, color=colour, marker=marker, ms=3.6, mec="white", mew=0.5,
            lw=1.2, ls=ls, elinewidth=0.7, capsize=1.5, label=label,
        )  # fmt: skip

    styles = {"authors": (pp.BLUE, "“[[” (released)"), "single-bracket": (pp.AQUA, "single “[”")}
    for k, (context, (colour, label)) in enumerate(styles.items()):
        e = [by[m, context]["ndcg"] for m, _ in MODELS]
        gain, ci = [100 * v["gain"] for v in e], [[100 * c for c in v["ci"]] for v in e]
        plot(axes[0], gain, ci, colour, "o", "-", label, 0.1 * k - 0.05)
    axes[0].axhline(0, color=pp.INK2, lw=0.7)
    axes[0].set_title("(a) CapCal gain, nDCG@10 ×100", loc="left")

    lines = [
        ("authors", "base", pp.GREY, "o", "-", "base “[[”"),
        ("authors", "capcal", pp.BLUE, "o", "-", "CapCal “[[”"),
        ("single-bracket", "base", pp.AQUA, "s", "-", "base “[”"),
        ("single-bracket", "capcal", pp.AQUA, "s", (0, (2, 1.5)), "CapCal “[”"),
    ]
    for k, (context, system, colour, marker, ls, label) in enumerate(lines):
        b = [by[m, context]["bias"][system] for m, _ in MODELS]
        first = [100 * v["first"] for v in b]
        ci = [[100 * c for c in v["ci"]] for v in b]
        plot(axes[1], first, ci, colour, marker, ls, label, 0.07 * (k - 1.5))
        plot(axes[2], [v["tv"] for v in b], None, colour, marker, ls, label, 0)
    axes[1].axhline(5, color=pp.INK2, lw=0.7, ls=(0, (3, 2)))
    axes[1].set_title("(b) [1] ranked first (%), DL19–20", loc="left")
    axes[1].set_ylim(-3, 100)
    axes[2].axhline(data["tv_null"], color=pp.INK2, lw=0.7, ls=(0, (3, 2)))
    axes[2].set_title("(c) Position bias (TV), DL19–20", loc="left")
    axes[2].set_ylim(0, 0.55)
    axes[2].text(
        -0.2, data["tv_null"] - 0.015, "random rankings", fontsize=6, color=pp.INK2, va="top"
    )
    axes[1].text(-0.35, 7, "no bias: 5%", fontsize=6, color=pp.INK2, va="bottom")
    for ax in axes:
        ax.set_xticks(x, [f"{size:g}B" for _, size in MODELS])
        ax.set_xlim(-0.4, 3.4)
        ax.set_xlabel("Qwen3 model size")
    axes[0].legend(loc="upper right", handlelength=1.4)
    handles, labels = axes[1].get_legend_handles_labels()
    axes[1].legend(handles, labels, loc="upper right", handlelength=1.6, fontsize=6)
    pp._save(fig, out, "size_bias")


def mean_output_rank(model: str, context: str, system: str) -> np.ndarray:
    """Mean output rank of the passage shown at each input position (10.5 without bias)."""
    ranks = []
    for d in CLEAN_SETS:
        for row in _lines(model, d, context, "rankings.jsonl"):
            out = np.empty(N)
            out[np.array(row[f"{system}_identifiers"]) - 1] = np.arange(1, N + 1)
            ranks.append(out)
    return np.mean(ranks, axis=0)


def figure_by_model(data: dict, out: Path) -> None:
    """One panel per model size: where does each input position end up?"""
    import matplotlib.pyplot as plt

    by = {(row["model"], row["context"]): row for row in data["rows"]}
    # 95% range of the mean rank of one position under random rankings
    band = 1.96 * np.sqrt((N**2 - 1) / 12 / data["n_bias"])
    x = np.arange(1, N + 1)
    fig, axes = plt.subplots(
        1, len(MODELS), figsize=(pp.PAGE_W, 1.75), sharey=True, gridspec_kw={"wspace": 0.1}
    )
    for ax, (model, size) in zip(axes, MODELS, strict=True):
        ax.axhspan(10.5 - band, 10.5 + band, color=pp.GRIDC, lw=0, label="no bias (95% range)")
        for system, colour, marker, label in (
            ("base", pp.GREY, "o", "no calibration"),
            ("capcal", pp.BLUE, "s", "CapCal"),
        ):
            y = mean_output_rank(model, "authors", system)
            ax.plot(
                x, y, color=colour, marker=marker, ms=2.6, mec="white", mew=0.3, lw=1.1, label=label
            )
        b = by[model, "authors"]["bias"]
        ax.set_title(f"Qwen3-{size:g}B", loc="center", pad=12, fontsize=8)
        ax.text(
            0.5, 1.02, rf"TV {b['base']['tv']:.2f} $\rightarrow$ {b['capcal']['tv']:.2f}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5, color=pp.INK2,
        )  # fmt: skip
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlim(0.2, 20.8)
        ax.set_ylim(20.5, 0.5)
        ax.set_yticks([1, 5, 10, 15, 20])
        ax.set_xlabel("input position")
    axes[0].set_ylabel("mean output rank (1 = top)")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [1, 2, 0]
    fig.legend(
        [handles[i] for i in order], [labels[i] for i in order],
        loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3,
    )  # fmt: skip
    pp._save(fig, out, "size_bias_by_model")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    out = args.out or paths.results_root() / "paper"
    data = collect()
    (out / "tables").mkdir(parents=True, exist_ok=True)
    for name, tex in (("model_size_gain", table_gain(data)), ("model_size_bias", table_bias(data))):
        (out / "tables" / f"{name}.tex").write_text(tex)
        print(f"  tables/{name}.tex")
    (out / "size_bias.json").write_text(json.dumps(data, indent=1))
    pp._style()
    figure(data, out / "figures")
    figure_by_model(data, out / "figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
