"""Position bias and the CapCal gain per model family (Qwen3, Llama 3.2, Gemma 3, Mistral).

    python -m reproduction.analysis.family_bias [--out results/paper] [--variant sequence]

Reads ``results/runs/family-bias`` (configs/experiments/family-bias.yaml) and, for runs that
experiment does not repeat, ``results/runs/size-bias``: Qwen3-4B with the authors' scoring
and the Qwen3 size series used as grey reference points. Each row records the folder it came
from. A (model, variant) row is used only when all its runs exist; missing rows are listed
and skipped, never substituted. A ``sequence-single`` run (Gemma: scoring after one "[" since
after "[[" it puts almost no probability on the identifiers) gets its own row in the tables
and replaces the family's ``[[`` runs in every figure.

Writes ``tables/table_family_gain.tex``, ``tables/table_family_bias.tex``,
``tables/table_family_beir.tex`` (only when stage 3 runs exist), ``figures/family_bias_*.pdf|png``
and ``family_bias.json``.

The measures are those of :mod:`reproduction.analysis.size_bias` (its helpers are imported,
not copied): nDCG@10 gain over the 302 DL queries with bootstrap CI and Holm-corrected paired
t-test; on DL19 and DL20 (candidates sorted by document id, so position says little about
relevance) the share of rankings that put input position 1 first and the total variation of
P(output rank | input position) from uniform, against random rankings; from the traces, the
placeholder prior of [1] at the first step and the share of steps with alpha at its cap.

New here, from the first decoding step on DL19 and DL20: the mean probability the model gives
each input position with the real passages (``real``) next to the placeholder prior
(``prior``), both normalised over the 20 identifiers. CapCal subtracts the second from the
first, so it corrects the model's position preference only as far as the two profiles agree;
``profile_r`` is their Pearson correlation over the 20 positions.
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
from reproduction.analysis import size_bias as sb

FAMILIES = [
    ("qwen3-4b", "Qwen3-4B"),
    ("llama-3.2-3b-instruct", "Llama-3.2-3B"),
    ("gemma-3-4b-it", "Gemma-3-4B"),
    ("mistral-7b-instruct-v0.3", "Mistral-7B"),
]
VARIANTS = ["authors", "sequence", "sequence-single"]
# Scoring column per variant; `-single` runs score after one "[", not "[[".
SCORING = {"authors": "digits", "sequence": "sequence", "sequence-single": "sequence, one ["}
SOURCES = ["family-bias", "size-bias"]  # first folder holding a run wins
BEIR = ["covid-authors", "climate-fever-authors", "nfcorpus-authors", "arguana-authors", "fiqa"]
SYSTEMS = sb.SYSTEMS
N = sb.N


class MissingRunsError(Exception):
    pass


# ------------------------------------------------------------------------------- loading
def find_run(model: str, dataset: str, variant: str, sources=SOURCES) -> Path | None:
    for exp in sources:
        path = paths.results_root() / "runs" / exp / model / dataset / variant / r.SEED
        if (path / "metrics.json").exists():
            return path
    return None


def locate(model: str, variant: str, datasets: list[str], sources=SOURCES) -> dict[str, Path]:
    dirs = {d: find_run(model, d, variant, sources) for d in datasets}
    missing = [d for d, p in dirs.items() if p is None]
    if missing:
        raise MissingRunsError(f"{model}/{variant}: no runs for {missing}")
    return dirs


def _lines(path: Path, name: str):
    opener = gzip.open if name.endswith(".gz") else open
    with opener(path / name, "rt") as fh:
        for line in fh:
            yield json.loads(line)


def _source(dirs: dict[str, Path]) -> str:
    """runs/<experiment> the row was read from (several when sources were mixed)."""
    return "+".join(sorted({p.parts[-5] for p in dirs.values()}))


# ------------------------------------------------------------------------------ measures
def effectiveness(dirs: dict[str, Path], sets: list[str]) -> dict:
    """As ``size_bias.effectiveness``: macro means per system, pooled per-query gain."""
    from scipy import stats

    rows = [(d, q) for d in sets for q in _lines(dirs[d], "per_query.jsonl")]
    scores = {s: np.array([q[r.SCORE.format(s)] for _, q in rows]) for s in SYSTEMS}
    where = np.array([d for d, _ in rows])
    per_set = {d: {s: float(scores[s][where == d].mean()) for s in SYSTEMS} for d in sets}
    macro = {s: float(np.mean([per_set[d][s] for d in sets])) for s in SYSTEMS}
    diff = scores["capcal"] - scores["base"]
    boot = np.random.default_rng(0).integers(0, len(diff), (10000, len(diff)))
    ci = np.percentile(diff[boot].mean(axis=1), [2.5, 97.5])
    return {
        "n": len(diff),
        **macro,
        "per_set": per_set,
        "gain": float(diff.mean()),
        "ci": [float(x) for x in ci],
        "p": float(stats.ttest_rel(scores["capcal"], scores["base"]).pvalue),
    }


def _orders(dirs: dict[str, Path], system: str):
    for d in sb.CLEAN_SETS:
        for row in _lines(dirs[d], "rankings.jsonl"):
            ids = row[f"{system}_identifiers"]
            if len(ids) != N:
                raise ValueError(f"{dirs[d]}/{row['query_id']}: {len(ids)} candidates")
            yield ids


def ranking_bias(dirs: dict[str, Path], system: str) -> dict:
    """As ``size_bias.ranking_bias``, on DL19 and DL20."""
    counts, first, n = np.zeros((N, N)), 0, 0
    for ids in _orders(dirs, system):
        counts[np.array(ids) - 1, np.arange(N)] += 1
        first += ids[0] == 1
        n += 1
    return {"n": n, "first": first / n, "ci": sb.wilson(first, n), "tv": sb.total_variation(counts)}


def mean_output_rank(dirs: dict[str, Path], system: str) -> list[float]:
    """Mean output rank of the passage shown at each input position (10.5 without bias)."""
    ranks = []
    for ids in _orders(dirs, system):
        out = np.empty(N)
        out[np.array(ids) - 1] = np.arange(1, N + 1)
        ranks.append(out)
    return [float(x) for x in np.mean(ranks, axis=0)]


def relevant_by_position(dirs: dict[str, Path], qrels: dict) -> dict:
    """Per input position on DL19 and DL20: the nDCG@10 a relevant passage (grade >= 2) there
    would give if it were the query's only relevant passage, 1 / log2(1 + output rank) within
    the top 10. Mean, standard error and number of passages per position."""
    out = {}
    for system in SYSTEMS:
        acc = [[] for _ in range(N)]
        for d in sb.CLEAN_SETS:
            for row in _lines(dirs[d], "rankings.jsonl"):
                grades = qrels[d].get(row["query_id"], {})
                pairs = zip(row[f"{system}_identifiers"], row[f"{system}_doc_ids"], strict=True)
                for rank, (ident, doc) in enumerate(pairs, start=1):
                    if grades.get(doc, 0) >= 2:
                        acc[ident - 1].append(1 / np.log2(rank + 1) if rank <= 10 else 0.0)
        out[system] = {
            "mean": [float(np.mean(a)) if a else float("nan") for a in acc],
            "se": [
                float(np.std(a, ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float("nan")
                for a in acc
            ],  # fmt: skip
            "n": [len(a) for a in acc],
            "all": float(np.mean([x for a in acc for x in a])),
        }
    return out


def trace_stats(dirs: dict[str, Path]) -> dict:
    """Prior of [1] and alpha cap over all DL sets; first-step profiles on DL19 and DL20."""
    prior_first, real_mass, capped, steps = [], [], 0, 0
    real_profile, prior_profile = [], []
    for d in r.TRACE_SETS:
        for row in _lines(dirs[d], "trace.jsonl.gz"):
            first = row["capcal"][0]
            if first["candidates"] != list(range(1, N + 1)):
                raise ValueError(f"{dirs[d]}: first step does not list identifiers 1..{N}")
            same = np.array(first["same"])
            prior_first.append(same[0] / same.sum())
            # unnormalised: how much probability the scoring finds on the 20 identifiers at all
            real_mass.append(float(np.sum(first["real"])))
            if d in sb.CLEAN_SETS:
                real = np.array(first["real"])
                real_profile.append(real / real.sum())
                prior_profile.append(same / same.sum())
            for step in row["capcal"]:
                if len(step["candidates"]) > 1:
                    steps += 1
                    capped += step["alpha"] >= 1.9999
    real_mean, prior_mean = np.mean(real_profile, axis=0), np.mean(prior_profile, axis=0)
    return {
        "prior_first": float(np.mean(prior_first)),
        "real_mass_first": float(np.mean(real_mass)),
        "real_mass_first_below_0.001": sum(m < 1e-3 for m in real_mass),
        "n_traces": len(prior_first),
        "alpha_capped": capped / steps,
        "real_profile": [float(x) for x in real_mean],
        "prior_profile": [float(x) for x in prior_mean],
        "profile_r": float(np.corrcoef(real_mean, prior_mean)[0, 1]),
    }


# ------------------------------------------------------------------------------- collect
def collect(sources=SOURCES) -> dict:
    rows, missing = [], []
    dl_sets = sorted(set(r.EVAL_SETS) | set(r.TRACE_SETS), key=(r.EVAL_SETS + r.TRACE_SETS).index)
    qrels = {d: r.load_qrels(r.QRELS[d]) for d in sb.CLEAN_SETS}
    for model, name in FAMILIES:
        for variant in VARIANTS:
            try:
                dirs = locate(model, variant, dl_sets, sources)
            except MissingRunsError as err:
                missing.append(str(err))
                continue
            rows.append(
                {
                    "model": model,
                    "name": name,
                    "variant": variant,
                    "source": _source(dirs),
                    "ndcg": effectiveness(dirs, r.EVAL_SETS),
                    "bias": {s: ranking_bias(dirs, s) for s in SYSTEMS},
                    "rank": {s: mean_output_rank(dirs, s) for s in SYSTEMS},
                    "relevant": relevant_by_position(dirs, qrels),
                    **trace_stats(dirs),
                }
            )
            print(f"  {model}/{variant} ({rows[-1]['source']})")
    if not rows:
        raise MissingRunsError(
            "no complete (model, variant) row; missing:\n  " + "\n  ".join(missing)
        )
    for row, p in zip(rows, sb.holm([row["ndcg"]["p"] for row in rows]), strict=True):
        row["ndcg"]["p_holm"] = p
    n = {row["bias"]["base"]["n"] for row in rows}
    if len(n) != 1:
        raise ValueError(f"rows disagree on the number of DL19/DL20 queries: {n}")
    mean, upper = sb.tv_null(n.pop())
    return {
        "rows": rows,
        "missing": missing,
        "n_bias": rows[0]["bias"]["base"]["n"],
        "tv_null": mean,
        "tv_null_upper": upper,
        "qwen_sizes": qwen_sizes(),
        "beir": beir(sources),
    }


def qwen_sizes() -> list[dict]:
    """Base TV and CapCal gain of the Qwen3 size series (size-bias, authors), when present."""
    out = []
    for model, size in sb.MODELS:
        try:
            dirs = locate(model, "authors", r.EVAL_SETS + sb.CLEAN_SETS, ["size-bias"])
        except MissingRunsError:
            continue
        e = effectiveness(dirs, r.EVAL_SETS)
        out.append({"model": model, "size": size, "gain": e["gain"], "ci": e["ci"],
                    "base": e["base"], "capcal": e["capcal"],
                    "tv_base": ranking_bias(dirs, "base")["tv"],
                    "tv_capcal": ranking_bias(dirs, "capcal")["tv"]})  # fmt: skip
    return out


def beir(sources=SOURCES) -> list[dict]:
    """Stage 3: per-set nDCG@10 on the five BEIR sets, for rows whose runs all exist."""
    out = []
    for model, name in FAMILIES:
        for variant in VARIANTS:
            try:
                dirs = locate(model, variant, BEIR, sources)
            except MissingRunsError:
                continue
            out.append({"model": model, "name": name, "variant": variant,
                        "ndcg": effectiveness(dirs, BEIR)})  # fmt: skip
    for row, p in zip(out, sb.holm([row["ndcg"]["p"] for row in out]), strict=True):
        row["ndcg"]["p_holm"] = p
    return out


# -------------------------------------------------------------------------------- tables
def _scoring(variant: str) -> str:
    return SCORING[variant].replace("[", r"\texttt{[}")


def _single_note(data: dict) -> str:
    """Caption sentence for the single-bracket rows, when there are any."""
    if not any(row["variant"].endswith("-single") for row in data["rows"]):
        return ""
    return (
        r" All rows score after the authors' doubled bracket \texttt{[[}, except "
        r"``one \texttt{[}'', which scores after a single \texttt{[}."
    )


def table_gain(data: dict) -> str:
    body = [r"Model & Scoring & Base & CapCal & $\Delta$ & 95\% CI & $p$ \\", r"\midrule"]
    previous = None
    for row in data["rows"]:
        e = row["ndcg"]
        lo, hi = (pp.signed(x) for x in e["ci"])
        body.append(
            " & ".join(
                [
                    row["name"] if row["model"] != previous else "",
                    _scoring(row["variant"]),
                    pp.pct(e["base"]),
                    pp.pct(e["capcal"]),
                    pp.signed(e["gain"]),
                    f"[{lo}, {hi}]",
                    pp.pval(e["p_holm"]),
                ]
            )
            + r" \\"
        )
        previous = row["model"]
    caption = (
        r"CapCal gain per model family. Digits: the authors' identifier scoring (not valid for "
        r"Llama, whose tokenizer writes 10--20 as one token); sequence: $P(\text{label}, "
        r"\texttt{]})$ for every model. Base and CapCal: nDCG@10 $\times$ 100, mean of the five "
        rf"DL sets. $\Delta$: mean per-query gain over all {data['rows'][0]['ndcg']['n']} queries, "
        r"with bootstrap 95\% CI and Holm-corrected paired $t$-test." + _single_note(data)
    )
    return pp._table("table", "tab:family-gain", caption, "llrrrcr", body, size=r"\footnotesize")


def table_bias(data: dict) -> str:
    body = [
        r" & & \multicolumn{2}{c}{[1] first (\%)} & \multicolumn{2}{c}{TV} & Prior & Real & Cap \\",
        r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}",
        r"Model & Scoring & Base & CapCal & Base & CapCal & [1] (\%) & [1] (\%) & (\%) \\",
        r"\midrule",
    ]
    previous = None
    for row in data["rows"]:
        b, c = row["bias"]["base"], row["bias"]["capcal"]
        body.append(
            " & ".join(
                [
                    row["name"] if row["model"] != previous else "",
                    _scoring(row["variant"]),
                    f"{100 * b['first']:.1f}",
                    f"{100 * c['first']:.1f}",
                    f"{b['tv']:.2f}",
                    f"{c['tv']:.2f}",
                    f"{100 * row['prior_first']:.1f}",
                    f"{100 * row['real_profile'][0]:.1f}",
                    f"{100 * row['alpha_capped']:.0f}",
                ]
            )
            + r" \\"
        )
        previous = row["model"]
    caption = (
        r"Position bias per model family. [1] first: queries whose top-ranked passage is input "
        r"position~1 (5\% without bias). TV: total variation of the output rank given the input "
        rf"position from uniform (random rankings: {data['tv_null']:.2f}). Both on DL19 and DL20 "
        rf"({data['n_bias']} queries), where candidates are sorted by document id. Prior: mean "
        r"placeholder probability of [1] at the first step (all DL queries); Real: the same with "
        r"the real passages (DL19 and DL20); Cap: decoding steps with $\alpha = 2$."
        + _single_note(data)
    )
    return pp._table("table", "tab:family-bias", caption, "llrrrrrrr", body, size=r"\footnotesize")


def table_beir(data: dict) -> str:
    labels = ["COVID", "Clim.", "NF", "Argu.", "FiQA"]
    body = [
        "Model & Scoring & " + " & ".join(labels) + r" & $\Delta$ & $p$ \\",
        r"\midrule",
    ]
    for row in data["beir"]:
        e = row["ndcg"]
        cells = [
            f"{pp.pct(e['per_set'][d]['base'])}/{pp.pct(e['per_set'][d]['capcal'])}" for d in BEIR
        ]
        body.append(
            " & ".join([row["name"], _scoring(row["variant"]), *cells, pp.signed(e["gain"]),
                        pp.pval(e["p_holm"])]) + r" \\"
        )  # fmt: skip
    caption = (
        r"CapCal per model family on BEIR (500 sampled queries per set, as the authors). Cells: "
        r"Base/CapCal nDCG@10 $\times$ 100. $\Delta$: mean per-query gain, Holm-corrected paired "
        r"$t$-test."
    )
    return pp._table("table*", "tab:family-beir", caption, "ll" + "c" * 5 + "rr", body,
                     size=r"\footnotesize")  # fmt: skip


# ------------------------------------------------------------------------------- figures
def _panels(data: dict, variant: str):
    """(title, row) per family; a ``<variant>-single`` run replaces the family's ``[[`` run.
    The figure does not mark the replacement, so the caption has to."""
    by = {(row["model"], row["variant"]): row for row in data["rows"]}
    return [
        (name, by.get((model, f"{variant}-single")) or by.get((model, variant)))
        for model, name in FAMILIES
    ]


def _figure_rows(data: dict) -> list[dict]:
    """Rows for the scatter figures: a family with a single-bracket run shows only that run,
    since its ``[[`` runs score near-zero probabilities (Gemma)."""
    replaced = {row["model"] for row in data["rows"] if row["variant"].endswith("-single")}
    return [
        row
        for row in data["rows"]
        if row["model"] not in replaced or row["variant"].endswith("-single")
    ]


def _legend(axes, panels):
    """Handles and labels of the first panel that has data."""
    for ax, (_, row) in zip(axes, panels, strict=True):
        if row is not None:
            return ax.get_legend_handles_labels()
    return [], []


def figure_by_model(data: dict, out: Path, variant: str) -> None:
    """One panel per family: mean output rank of each input position (DL19 and DL20)."""
    import matplotlib.pyplot as plt

    band = 1.96 * np.sqrt((N**2 - 1) / 12 / data["n_bias"])
    x = np.arange(1, N + 1)
    panels = _panels(data, variant)
    fig, axes = plt.subplots(
        1, len(panels), figsize=(pp.PAGE_W, 1.75), sharey=True, gridspec_kw={"wspace": 0.1}
    )
    for ax, (name, row) in zip(axes, panels, strict=True):
        ax.axhspan(10.5 - band, 10.5 + band, color=pp.GRIDC, lw=0, label="no bias (95% range)")
        ax.set_title(name, loc="center", pad=12, fontsize=8)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlim(0.2, 20.8)
        ax.set_ylim(20.5, 0.5)
        ax.set_yticks([1, 5, 10, 15, 20])
        ax.set_xlabel("input position")
        if row is None:
            ax.text(10.5, 10.5, "not run", ha="center", va="center", color=pp.MUTED)
            continue
        for system, colour, marker, label in (
            ("base", pp.GREY, "o", "no calibration"),
            ("capcal", pp.BLUE, "s", "CapCal"),
        ):
            ax.plot(x, row["rank"][system], color=colour, marker=marker, ms=2.6, mec="white",
                    mew=0.3, lw=1.1, label=label)  # fmt: skip
        b = row["bias"]
        ax.text(
            0.5, 1.02, rf"TV {b['base']['tv']:.2f} $\rightarrow$ {b['capcal']['tv']:.2f}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5, color=pp.INK2,
        )  # fmt: skip
    axes[0].set_ylabel("mean output rank (1 = top)")
    fig.legend(*_legend(axes, panels), loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    pp._save(fig, out, f"family_bias_by_model_{variant}")


def figure_relevant_position(data: dict, out: Path, variant: str) -> None:
    """One panel per family: nDCG@10 of a relevant passage by its input position (DL19, DL20).

    As DebiasFirst's Fig. 4, but read off the runs instead of moving one relevant passage:
    on DL19 and DL20 the candidates are sorted by document id, so relevant passages sit at
    random positions. Bands: one standard error (10 to 21 passages per position)."""
    import matplotlib.pyplot as plt

    x = np.arange(1, N + 1)
    panels = _panels(data, variant)
    fig, axes = plt.subplots(
        1, len(panels), figsize=(pp.PAGE_W, 1.75), sharey=True, gridspec_kw={"wspace": 0.1}
    )
    for ax, (name, row) in zip(axes, panels, strict=True):
        ax.set_title(name, loc="center", pad=4, fontsize=8)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlim(0.2, 20.8)
        ax.set_xlabel("input position")
        if row is None:
            ax.text(10.5, 0.5, "not run", transform=ax.get_xaxis_transform(), ha="center",
                    color=pp.MUTED)  # fmt: skip
            continue
        for system, colour, marker, label in (
            ("base", pp.GREY, "o", "no calibration"),
            ("capcal", pp.BLUE, "s", "CapCal"),
        ):
            rel = row["relevant"][system]
            mean, se = 100 * np.array(rel["mean"]), 100 * np.array(rel["se"])
            ax.fill_between(x, mean - se, mean + se, color=colour, alpha=0.15, lw=0)
            ax.plot(x, mean, color=colour, marker=marker, ms=2.6, mec="white", mew=0.3, lw=1.1,
                    label=label)  # fmt: skip
            ax.axhline(100 * rel["all"], color=colour, lw=0.6, ls=(0, (3, 2)))
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("nDCG@10 (%)")
    fig.legend(*_legend(axes, panels), loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    pp._save(fig, out, f"family_bias_relevant_position_{variant}")


def figure_prior(data: dict, out: Path, variant: str) -> None:
    """One panel per family: first-step P(input position) with real passages vs placeholder."""
    import matplotlib.pyplot as plt

    x = np.arange(1, N + 1)
    panels = _panels(data, variant)
    fig, axes = plt.subplots(
        1, len(panels), figsize=(pp.PAGE_W, 1.6), sharey=True, gridspec_kw={"wspace": 0.1}
    )
    for ax, (name, row) in zip(axes, panels, strict=True):
        ax.axhline(100 / N, color=pp.INK2, lw=0.7, ls=(0, (3, 2)), label="uniform")
        ax.set_title(name, loc="center", pad=12, fontsize=8)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlim(0.2, 20.8)
        ax.set_xlabel("input position")
        if row is None:
            ax.text(10.5, 0.5, "not run", transform=ax.get_xaxis_transform(), ha="center",
                    color=pp.MUTED)  # fmt: skip
            continue
        ax.plot(x, 100 * np.array(row["real_profile"]), color=pp.GREY, marker="o", ms=2.6,
                mec="white", mew=0.3, lw=1.1, label="real passages")  # fmt: skip
        ax.plot(x, 100 * np.array(row["prior_profile"]), color=pp.VIOLET, marker="s", ms=2.6,
                mec="white", mew=0.3, lw=1.1, label="placeholder prior")  # fmt: skip
        ax.text(0.5, 1.02, f"r = {row['profile_r']:.2f}", transform=ax.transAxes, ha="center",
                va="bottom", fontsize=6.5, color=pp.INK2)  # fmt: skip
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("P(identifier), step 1 (%)")
    fig.legend(*_legend(axes, panels), loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    pp._save(fig, out, f"family_bias_prior_{variant}")


def _marker(row: dict) -> dict:
    """Plot style of a row: colour per family, hollow for digits, diamond for one bracket."""
    colours = [pp.BLUE, pp.AQUA, pp.VIOLET, pp.INK]
    colour = colours[[model for model, _ in FAMILIES].index(row["model"])]
    return {
        "color": colour,
        "marker": "D" if row["variant"].endswith("-single") else "s",
        "mfc": "white" if row["variant"] == "authors" else colour,
        "label": f"{row['name']}, {SCORING[row['variant'].removesuffix('-single')]}",
    }


def _random_line(ax, data: dict, top: bool = True) -> None:
    ax.axvline(data["tv_null"], color=pp.INK2, lw=0.7, ls=(0, (3, 2)))
    ax.text(data["tv_null"], 1.0 if top else 0.0, " random", transform=ax.get_xaxis_transform(),
            ha="left", va="top" if top else "bottom", fontsize=5.5, color=pp.INK2)  # fmt: skip


def figure_ndcg_vs_bias(data: dict, out: Path) -> None:
    """nDCG@10 against position bias; per row an arrow from the base model to CapCal."""
    import matplotlib.pyplot as plt

    def arrow(x0, y0, x1, y1, colour, lw):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops={"arrowstyle": "-|>", "color": colour, "lw": lw,
                                "mutation_scale": 6, "shrinkA": 2, "shrinkB": 0})  # fmt: skip

    fig, ax = plt.subplots(figsize=(pp.COL_W, 2.3))
    _random_line(ax, data, top=False)
    heads = []  # arrow ends do not enter the axis limits by themselves
    rightmost = max((q["tv_base"] for q in data["qwen_sizes"]), default=0)
    for q in data["qwen_sizes"]:
        if q["size"] == 4:
            continue  # the same run as the "Qwen3-4B, digits" row
        x0, y0 = q["tv_base"], 100 * q["base"]
        heads.append((q["tv_capcal"], 100 * q["capcal"]))
        arrow(x0, y0, *heads[-1], pp.MUTED, 0.7)
        ax.plot(x0, y0, marker="o", ms=3, color=pp.MUTED, ls="none")
        left = x0 == rightmost  # beside the point, away from its arrow; inside the axes
        ax.annotate(f"Qwen3-{q['size']:g}B", (x0, y0), xytext=(-4 if left else 4, 0),
                    textcoords="offset points", ha="right" if left else "left", va="center",
                    fontsize=5.5, color=pp.MUTED)  # fmt: skip
    for row in _figure_rows(data):
        style = _marker(row)
        e, b = row["ndcg"], row["bias"]
        x0, y0 = b["base"]["tv"], 100 * e["base"]
        heads.append((b["capcal"]["tv"], 100 * e["capcal"]))
        arrow(x0, y0, *heads[-1], style["color"], 0.9)
        ax.plot(x0, y0, ms=3.6, ls="none", **style)
    ax.update_datalim(heads)
    ax.margins(y=0.1)  # room for the size labels under the lowest point
    ax.autoscale_view()
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.set_xlabel("position bias, TV (DL19–20)")
    ax.set_ylabel("nDCG@10 ×100 (DL19–23)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=5.5, handlelength=1.2,
              ncol=2, frameon=False)  # fmt: skip
    pp._save(fig, out, "family_bias_ndcg_vs_bias")


def figure_gain_vs_bias(data: dict, out: Path) -> None:
    """CapCal gain against the base model's position bias, per family and Qwen3 size."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(pp.COL_W, 2.1))
    ax.axhline(0, color=pp.INK2, lw=0.7)
    _random_line(ax, data)
    for q in data["qwen_sizes"]:
        if q["size"] == 4:
            continue  # the same run as the "Qwen3-4B, digits" row
        ax.errorbar(q["tv_base"], 100 * q["gain"],
                    yerr=[[100 * (q["gain"] - q["ci"][0])], [100 * (q["ci"][1] - q["gain"])]],
                    color=pp.MUTED, marker="o", ms=3, elinewidth=0.6, capsize=1.2)  # fmt: skip
        ax.annotate(f"Qwen3-{q['size']:g}B", (q["tv_base"], 100 * q["gain"]), xytext=(-4, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=5.5,
                    color=pp.MUTED)  # fmt: skip
    for row in _figure_rows(data):
        e, tv = row["ndcg"], row["bias"]["base"]["tv"]
        ax.errorbar(tv, 100 * e["gain"],
                    yerr=[[100 * (e["gain"] - e["ci"][0])], [100 * (e["ci"][1] - e["gain"])]],
                    ms=3.6, elinewidth=0.7, capsize=1.5, **_marker(row))  # fmt: skip
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.set_xlabel("base position bias, TV (DL19–20)")
    ax.set_ylabel("CapCal gain, nDCG@10 ×100")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=5.5, handlelength=1.2,
              ncol=2, frameon=False)  # fmt: skip
    pp._save(fig, out, "family_bias_gain_vs_bias")


# ---------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--variant",
        default="sequence",
        choices=VARIANTS,
        help="scoring shown in the per-family figures",
    )
    args = parser.parse_args(argv)
    out = args.out or paths.results_root() / "paper"
    data = collect()
    for line in data["missing"]:
        print(f"  skipped: {line}")
    tables = [("table_family_gain", table_gain(data)), ("table_family_bias", table_bias(data))]
    if data["beir"]:
        tables.append(("table_family_beir", table_beir(data)))
    (out / "tables").mkdir(parents=True, exist_ok=True)
    for name, tex in tables:
        (out / "tables" / f"{name}.tex").write_text(tex)
        print(f"  tables/{name}.tex")
    (out / "family_bias.json").write_text(json.dumps(data, indent=1))
    print("  family_bias.json")
    pp._style()
    figure_by_model(data, out / "figures", args.variant)
    figure_prior(data, out / "figures", args.variant)
    figure_relevant_position(data, out / "figures", args.variant)
    figure_gain_vs_bias(data, out / "figures")
    figure_ndcg_vs_bias(data, out / "figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
