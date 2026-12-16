"""The data behind the paper's tables and figures, one folder per study.

    python -m reproduction.analysis.exports [STUDY ...]

STUDY is any of alpha_ablation, placeholders, identifiers, first_rank, family_bias and
model_size (default: all). Each writes ``results/tables/<study>/``: CSV or JSON data, the LaTeX
tables, ``runs.csv`` (every run folder read, with queries, failures and GPU time) and a
``README.md`` naming this command and those folders. Figures go to ``results/figures/<study>/``.

Reads finished runs under ``results/runs`` and two committed exports (the Table 1
pool-restricted tables and the shuffled-list counts); nothing is re-run. Tables and figures
come from the existing modules (:mod:`paper`, :mod:`size_bias`, :mod:`family_bias`), so they
match what those modules write. nDCG@10 is on the 0-1 scale with the authors' pool scorer
and query sets, as in Table 1; the LaTeX tables show it x 100.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from reproduction import paths
from reproduction.analysis import paper as pp
from reproduction.analysis import rq2_rq3 as r
from reproduction.config import load_experiment

SETS = r.EVAL_SETS
LABEL = dict(zip(SETS, r.LABELS, strict=True))  # dl19-qrels -> DL19
PAPER_KEY = dict(zip(SETS, pp.QRELS_KEYS, strict=True))  # dl19-qrels -> dl19
DL_RUN_SETS = ["dl19-qrels", "dl20-qrels", "dl21", "dl22", "dl22-authors", "dl23", "dl23-authors"]
H100_SBU_PER_GPU_HOUR = 192  # gpu_h100, one GPU; the repository records no rate for A100 or MIG
TABLE1 = "results/tables/main_reproduction/pool_restricted/qwen3-0.6b_{}_pool_seed42.csv"
SHUFFLED = "results/tables/shuffled_position_bias/qwen3-0.6b"


# --------------------------------------------------------------------------------- helpers
def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_rows(dirs) -> list[dict]:
    """One row per run folder: what it ran, how many queries failed, GPU and GPU time.

    A derived run (``dl22-authors`` from ``dl22``) re-scores its parent's rankings, so its GPU
    time is 0 here; its metrics.json repeats the parent's. SBU is filled in for H100 runs only.
    """
    rows = []
    for d in sorted(set(dirs)):
        m = json.loads((d / "metrics.json").read_text())
        manifest = d / "manifest.json"
        gpu = ""
        if manifest.exists():
            gpu = json.loads(manifest.read_text()).get("hardware", {}).get("gpu") or ""
        derived = m.get("derived_from") or ""
        hours = 0.0 if derived else m["seconds_total"] / 3600
        rows.append(
            {
                "folder": d.relative_to(paths.results_root().parent).as_posix(),
                "experiment": m["experiment"],
                "model": m["model"],
                "dataset": m["dataset"],
                "variant": m["variant"],
                "queries": m["n_queries"],
                "failed_queries": m["n_failed"],
                "derived_from": derived,
                "gpu": gpu,
                "gpu_hours": round(hours, 3),
                "sbu": round(hours * H100_SBU_PER_GPU_HOUR) if "H100" in gpu else "",
            }
        )
    return rows


def _run_summary(runs: list[dict]) -> list[str]:
    """Run folders grouped as results/runs/<experiment>/<model>/{datasets}/<variant>/seed42."""
    groups: dict[tuple, list[str]] = defaultdict(list)
    for row in runs:
        groups[row["experiment"], row["model"], row["variant"]].append(row["dataset"])
    lines = []
    for (exp, model, variant), sets in groups.items():
        sets = sorted(sets, key=lambda d: (DL_RUN_SETS + [d]).index(d))
        lines.append(f"- `results/runs/{exp}/{model}/{{{','.join(sets)}}}/{variant}/seed42`")
    lines.append("")
    for exp in dict.fromkeys(row["experiment"] for row in runs):
        rows = [row for row in runs if row["experiment"] == exp]
        hours = sum(row["gpu_hours"] for row in rows)
        sbu = sum(row["sbu"] for row in rows if row["sbu"] != "")
        no_rate = sum(1 for row in rows if row["sbu"] == "" and row["gpu_hours"] > 0)
        lines.append(
            f"- {exp}: {len(rows)} run folders, "
            f"{sum(row['failed_queries'] for row in rows)} failed queries, "
            f"{hours:.1f} GPU-hours of decoding"
            + (f", {sbu:,} SBU on H100" if sbu else "")
            + (f"; {no_rate} runs on other or unrecorded GPUs have no SBU" if no_rate else "")
        )
    lines += ["", "Model loading is not included. Details per folder: `runs.csv`."]
    return lines


def write_readme(
    tables: Path,
    figures: Path | None,
    study: str,
    title: str,
    about: str,
    files: dict[str, str],
    runs: list[dict],
    inputs: list[str] = (),
) -> None:
    """``runs.csv`` and a README for ``tables`` (and a pointer in ``figures``); every file
    in the two folders must be described."""
    write_csv(tables / "runs.csv", runs)
    files = files | {
        "runs.csv": "every run folder read: model, variant, dataset, queries, failed queries, "
        "GPU, GPU-hours of decoding and SBU (H100 at 192 SBU per GPU-hour; blank for other GPUs, "
        "whose rate the repository does not record)"
    }
    present = {p.name for p in tables.iterdir() if p.name != "README.md"}
    if figures is not None:
        present |= {p.name for p in figures.iterdir() if p.suffix in (".pdf", ".png")}
    undescribed = present - set(files)
    if undescribed:
        raise ValueError(f"{study}: no description for {sorted(undescribed)}")
    lines = [
        f"# {title}",
        "",
        about.strip(),
        "",
        "## Command",
        "",
        "Run from the repository root on `main`, with the run folders below under the git-ignored",
        "`results/runs/`:",
        "",
        "```bash",
        f"python -m reproduction.analysis.exports {study}",
        "```",
        "",
        "## Files",
        "",
    ]
    lines += [f"- `{name}`: {text}" for name, text in files.items() if name in present]
    lines += ["", "## Inputs", ""] + _run_summary(runs)
    if inputs:
        lines += ["", "Committed exports read:", ""] + [f"- `{p}`" for p in inputs]
    (tables / "README.md").write_text("\n".join(lines) + "\n")
    if figures is not None:
        (figures / "README.md").write_text(
            f"# {title}: figures\n\nWritten by `python -m reproduction.analysis.exports {study}`. "
            f"The data and the run folders behind them are described in "
            f"[`results/tables/{study}/README.md`](../../tables/{study}/README.md).\n"
        )
    print(f"  {tables.relative_to(paths.results_root().parent)}/README.md")


def _per_set(scores: dict[str, float]) -> dict[str, float]:
    return {LABEL[d]: scores[d] for d in SETS}


def _at(scores: dict, system: str, d: str, key=None) -> float:
    """``scores[system][d]``, or the mean over the five DL sets when ``d`` is "mean"; ``key``
    maps our dataset names to the paper's (dl19-qrels -> dl19)."""
    key = key or (lambda x: x)
    if d == "mean":
        return r.mean(scores[system][key(x)] for x in SETS)
    return scores[system][key(d)]


def _dl_runs(exp: str, variants, sets=DL_RUN_SETS) -> list[Path]:
    return [r.run_dir(exp, d, v) for v in variants for d in sets]


# -------------------------------------------------------------------------- alpha ablation
GROUP_NAMES = ["fixed alpha", "min(beta H / log N, 2), released code", "other entropy schedules"]
ALPHA_VARIANTS = ["fixed-0.5", "fixed-1.0", "fixed-3.0", "norm-b2.5", "norm-b10", "norm-b5-nocap",
                  "raw-b0.5", "raw-b1.0", "adaptive-single-bracket"]  # fmt: skip


def saturation() -> dict:
    """Normalised entropy per decoding step and the share of steps where the released rule
    min(5 H / log N, 2) sits at its cap, on the decoding paths of ablation-alpha/norm-b10."""
    per_step: dict[int, list[float]] = defaultdict(list)
    capped = total = queries = 0
    for _, t in r.traces("ablation-alpha", "norm-b10"):
        queries += 1
        for k, s in enumerate(t["capcal"]):
            n = len(s["candidates"])
            if n < 2:
                continue
            h = s["entropy"] / math.log(n)
            per_step[k].append(h)
            total += 1
            capped += 5 * h >= 2.0
    return {
        "rule": "min(5 H / log N, 2)",
        "decoding": "ablation-alpha/norm-b10, DL19-DL23 with the full DL22/DL23 runs",
        "queries": queries,
        "steps": total,
        "capped_steps": int(capped),
        "share_capped": capped / total,
        "per_step": [
            {"step": k + 1, "n": len(per_step[k])}
            | dict(
                zip(
                    ["p10", "p25", "p50", "p75", "p90"],
                    np.percentile(per_step[k], [10, 25, 50, 75, 90]).tolist(),
                    strict=True,
                )
            )
            for k in sorted(per_step)
        ],  # fmt: skip
    }


def bracket_rows() -> list[dict]:
    from scipy import stats

    q = {
        ("[[", "base"): r.per_query("ablation-alpha", "norm-b10", "base"),
        ("[[", "capcal"): r.per_query("ablation-alpha", "norm-b10", "capcal"),
        ("[", "base"): r.per_query("ablation-alpha", "adaptive-single-bracket", "base"),
        ("[", "capcal"): r.per_query("ablation-alpha", "adaptive-single-bracket", "capcal"),
    }
    keys = sorted(q["[[", "base"])

    def wilcoxon(a, b):
        return float(stats.wilcoxon([b[k] for k in keys], [a[k] for k in keys]).pvalue)

    m = {k: r.mean(v.values()) for k, v in q.items()}
    rows = []
    for ctx, name in (("[[", "released code (doubled bracket)"), ("[", "single bracket")):
        b, c = q[ctx, "base"], q[ctx, "capcal"]
        rows.append({"comparison": f"CapCal - base, {name}", "context": ctx, "queries": len(keys),
                     "base": m[ctx, "base"], "capcal": m[ctx, "capcal"],
                     "delta": m[ctx, "capcal"] - m[ctx, "base"],
                     "p_t": r.paired_p(b, c), "p_wilcoxon": wilcoxon(b, c)})  # fmt: skip
    for system in ("base", "capcal"):
        a, b = q["[[", system], q["[", system]
        rows.append({"comparison": f"single - doubled bracket, {system}", "context": "[ vs [[",
                     "queries": len(keys), "base": "", "capcal": "",
                     "delta": m["[", system] - m["[[", system],
                     "p_t": r.paired_p(a, b), "p_wilcoxon": wilcoxon(a, b)})  # fmt: skip
    return rows


def alpha_ablation(tables: Path, figures: Path) -> None:
    eff = pp.alpha_effective()
    rows, pvals = pp._ablation_data()
    base = rows["fixed-0.5"]["base"]
    base_avg = r.mean(base.values())
    out = [{"group": "none", "variant": "none", "label": "no calibration",
            "source": "ablation-alpha (base ranking, identical in every variant)", "mean_alpha": 0.0,
            **_per_set(base), "mean": base_avg, "delta_vs_base": "", "p_vs_base": ""}]  # fmt: skip
    for group, (_, items) in zip(GROUP_NAMES, pp.ABLATION_ROWS, strict=True):
        for v, _ in items:
            s = rows[v]["capcal"]
            table1 = v in ("fixed-2.0", "adaptive")
            out.append({"group": group, "variant": v, "label": r.ALPHA_NAMES[v],
                        "source": "Table 1 export; p from ablation-alpha/norm-b10" if table1
                        else f"ablation-alpha/{v}",
                        "mean_alpha": eff[v], **_per_set(s), "mean": r.mean(s.values()),
                        "delta_vs_base": r.mean(s.values()) - base_avg,
                        "p_vs_base": pvals[v]})  # fmt: skip
    single = rows["adaptive-single-bracket"]
    sb_base = r.mean(single["base"].values())
    out.append({"group": "single [", "variant": "adaptive-single-bracket (base)",
                "label": "no calibration, single [", "source": "ablation-alpha/adaptive-single-bracket",
                "mean_alpha": 0.0, **_per_set(single["base"]), "mean": sb_base,
                "delta_vs_base": "", "p_vs_base": ""})  # fmt: skip
    out.append({"group": "single [", "variant": "adaptive-single-bracket",
                "label": "authors' rule, single [", "source": "ablation-alpha/adaptive-single-bracket",
                "mean_alpha": eff["adaptive-single-bracket"], **_per_set(single["capcal"]),
                "mean": r.mean(single["capcal"].values()),
                "delta_vs_base": r.mean(single["capcal"].values()) - sb_base,
                "p_vs_base": pvals["adaptive-single-bracket"]})  # fmt: skip
    write_csv(tables / "calibration_strength.csv", out)
    write_csv(tables / "bracket.csv", bracket_rows())

    top10 = pp.top10_by_group()
    systems = {"base_dd": ("[[", "none"), "capcal": ("[[", "capcal"), "base_single": ("[", "none")}
    write_csv(tables / "top10_by_position.csv", [
        {"context": systems[k][0], "calibration": systems[k][1],
         "relevance": "grade >= 2" if rel == "rel" else "grade 0",
         "input_positions": {"1": "[1]", "2-9": "[2]-[9]", "10-20": "[10]-[20]"}[g],
         "share_in_top10": v}
        for k, shares in top10.items() for (rel, g), v in sorted(shares.items())
    ])  # fmt: skip
    sat = saturation()
    sat["mean_alpha"] = eff
    (tables / "alpha_saturation.json").write_text(json.dumps(sat, indent=1))

    compact, full = pp.table_ablation(eff)
    for name, tex in (("calibration_strength_ablation", compact),
                      ("calibration_strength_ablation_full", full),
                      ("bracket_ablation", pp.table_bracket())):  # fmt: skip
        (tables / f"{name}.tex").write_text(tex)
    pp._style()
    pp.fig_alpha_sweep(figures, eff)
    pp.fig_alpha_saturation(figures)
    pp.fig_top10(figures)

    write_readme(
        tables,
        figures,
        "alpha_ablation",
        "Calibration strength and bracket ablation",
        """
Qwen3-0.6B on TREC DL 2019-2023 (302 queries for nDCG@10, the authors' pool scorer and query
sets; traces from the full DL22/DL23 runs, 308 queries). `calibration_strength.csv` averages the five
dataset means, as Table 1 does; `bracket.csv` averages over the 302 queries, as
`bracket_ablation.tex` does, so its means differ slightly (base 49.64 against 49.35). Every row uses the code-default
placeholder. The fixed alpha = 2 and authors' rule rows are our Table 1 runs; their p-values
come from the ablation-alpha `norm-b10` run (beta = 10), whose rankings match the authors' rule
on 305 of 308 queries, because both sit at the cap of 2 almost everywhere. Base is the
uncalibrated ranking of the same decoding; p is a paired t-test over the 302 queries.
""",
        {
            "calibration_strength.csv": "one row per strength rule: mean alpha applied over all "
            "decoding steps, nDCG@10 per DL set and mean, difference to base and p; the last "
            "two rows are the single-bracket runs (difference and p against their own base)",
            "alpha_saturation.json": "share of decoding steps where min(5 H / log N, 2) is at its "
            "cap (`steps`, `capped_steps`, `share_capped`), the normalised-entropy percentiles "
            "per step behind `alpha_saturation`, and the mean alpha per schedule",
            "bracket.csv": "doubled `[[` (released code) against a single `[`: mean nDCG@10, "
            "difference, paired t-test and Wilcoxon p",
            "top10_by_position.csv": "share of passages that reach the top 10, by relevance and "
            "input position group, for the three systems in `top10_by_position`",
            "calibration_strength_ablation.tex": "Table: calibration strength (compact)",
            "calibration_strength_ablation_full.tex": "Table: calibration strength per dataset",
            "bracket_ablation.tex": "Table: effect of the scoring context",
            "alpha_sweep.pdf": "Figure: nDCG@10 against the mean alpha applied (also `.png`)",
            "alpha_sweep.png": "PNG of the same figure",
            "alpha_saturation.pdf": "Figure: normalised entropy per decoding step against the "
            "cap threshold (also `.png`)",
            "alpha_saturation.png": "PNG of the same figure",
            "top10_by_position.pdf": "Figure: top-10 share by input position and relevance",
            "top10_by_position.png": "PNG of the same figure",
        },
        run_rows(_dl_runs("ablation-alpha", ALPHA_VARIANTS)),
        [TABLE1.format("{adaptive,fixed-2.0}")],
    )


# ---------------------------------------------------------------------------- placeholders
def placeholders(tables: Path, figures: None = None) -> None:
    paper = load_experiment("table3")["paper"][r.MODEL]
    t1 = r.table1_scores("adaptive")
    rows = []
    for v in pp.PLACEHOLDERS_TEX:
        ours = t1 if v == "fixed-string" else r.dataset_scores("table3", v)
        ref = paper.get(v)
        source = "Table 1 export" if v == "fixed-string" else f"table3/{v}"
        for d in SETS + ["mean"]:
            b, c = _at(ours, "base", d), _at(ours, "capcal", d)
            pb = _at(ref, "base", d, PAPER_KEY.get) if ref else ""
            pc = _at(ref, "capcal", d, PAPER_KEY.get) if ref else ""
            rows.append({"placeholder": v, "label": r.PLACEHOLDER_NAMES[v], "source": source,
                         "dataset": "mean" if d == "mean" else LABEL[d], "base": b, "capcal": c,
                         "gain": c - b, "paper_base": pb, "paper_capcal": pc,
                         "capcal_minus_paper": "" if pc == "" else c - pc})  # fmt: skip
    write_csv(tables / "placeholders.csv", rows)
    (tables / "placeholder_ablation.tex").write_text(pp.table3())
    write_readme(
        tables,
        None,
        "placeholders",
        "Placeholder content and length",
        """
Qwen3-0.6B, the authors' adaptive alpha, TREC DL 2019-2023 (302 queries, pool scorer).
`fixed-string` is our Table 1 run, which uses the released code's string ("This is a
placeholder passage for bias testing"); `fixed-string-paper` uses the paper's "This is a
placeholder". As in `placeholder_ablation.tex`, the paper's "Fixed String" row is set beside
the code-default run, and `fixed-string-paper` has no paper value. Lengths are counted in
tokens and random placeholders use random word tokens; the paper specifies neither.
""",
        {
            "placeholders.csv": "per placeholder and DL set (and the mean): base and CapCal "
            "nDCG@10, the gain, and the paper's base and CapCal values where it reports them",
            "placeholder_ablation.tex": "Table: placeholder content and length",
        },
        run_rows(
            _dl_runs("table3", [v for v in pp.PLACEHOLDERS_TEX if v != "fixed-string"], SETS)
        ),  # fmt: skip
        [TABLE1.format("adaptive")],
    )


# ----------------------------------------------------------------------------- identifiers
def identifiers(tables: Path, figures: None = None) -> None:
    paper_t1 = load_experiment("table1")["paper"][r.MODEL]
    paper_t4 = load_experiment("table4")["paper"][r.MODEL]["alpha-ids"]
    blocks = [
        ("numbers", "digits (authors' rule)", "Table 1 export", r.table1_scores("adaptive"),
         paper_t1),
        ("numbers", "full sequence", "table4/numeric-sequence",
         r.dataset_scores("table4", "numeric-sequence"), None),
        ("letters [A]-[T]", "full sequence", "table4/alpha-ids",
         r.dataset_scores("table4", "alpha-ids"), paper_t4),
    ]  # fmt: skip
    rows = []
    for ids, scoring, source, s, ref in blocks:
        for d in SETS + ["mean"]:
            b, c = _at(s, "base", d), _at(s, "capcal", d)
            rows.append({"identifiers": ids, "scoring": scoring, "source": source,
                         "dataset": "mean" if d == "mean" else LABEL[d],
                         "base": b, "capcal": c, "gain": c - b,
                         "paper_base": _at(ref, "base", d, PAPER_KEY.get) if ref else "",
                         "paper_capcal": _at(ref, "capcal", d, PAPER_KEY.get) if ref else ""})  # fmt: skip
    write_csv(tables / "identifiers.csv", rows)
    (tables / "identifier_ablation.tex").write_text(pp.table4())
    write_readme(
        tables,
        None,
        "identifiers",
        "Identifier format and scoring",
        """
Qwen3-0.6B, the authors' adaptive alpha, TREC DL 2019-2023 (302 queries, pool scorer).
Letters need a scoring rule the released code lacks, so we score the full label including the
closing bracket, P(label, "]"), and apply the same rule to numbers (`numeric-sequence`) to
separate the identifier alphabet from the scoring rule. The released rule for numbers adds the
closing bracket only for [1]-[9]. Paper values: Table 1 for numbers with the authors' rule,
Table 4 for letters. The letter rows on the `rq6-debiasfirst` branch are for FIRST and
DebiasFirst, not for Qwen3-0.6B.
""",
        {
            "identifiers.csv": "per identifier format, scoring rule and DL set (and the mean): "
            "base and CapCal nDCG@10, the gain and the paper's values where it reports them",
            "identifier_ablation.tex": "Table: identifier format",
        },
        run_rows(_dl_runs("table4", ["numeric-sequence", "alpha-ids"], SETS)),
        [TABLE1.format("adaptive")],
    )


# ------------------------------------------------------------------------------ first rank
FIRST_RANK_PANELS = [  # (panel, experiment, variant, trace key)
    ("real passages", "ablation-alpha", "norm-b10", "real"),
    ("placeholder: empty (a space)", "table3", "empty", "same"),
    ("placeholder: code default string", "ablation-alpha", "norm-b10", "same"),
    ("placeholder: paper string", "table3", "fixed-string-paper", "same"),
    ("placeholder: passage[1] content", "table3", "passage1", "same"),
]


def shuffled_first(system: str) -> tuple[np.ndarray, int, int]:
    """Share of shuffled rankings whose top passage sat at each input position, DL19-DL23."""
    root = paths.results_root() / "tables" / "shuffled_position_bias" / r.MODEL
    summary = json.loads((root / f"{system}_summary.json").read_text())
    first = np.zeros(20)
    for d in SETS:
        counts = np.loadtxt(root / f"{system}_{d}_counts.csv", delimiter=",")
        first += counts[:, 0]  # rows: input position, columns: output rank
    queries = sum(summary[d]["n_queries"] for d in SETS)
    return first / first.sum(), queries, int(first.sum())


def first_rank(tables: Path, figures: Path) -> None:
    rows = []
    for panel, exp, variant, key in FIRST_RANK_PANELS:
        p = r._first_step_prior(exp, variant, key=key)
        n = sum(1 for _ in r.traces(exp, variant))
        measure = "mean P(ranked first), first decoding step, original order"
        rows += [{"panel": panel, "measure": measure, "position": i + 1, "value": float(v),
                  "queries": n, "rankings": "", "source": f"{exp}/{variant}"}
                 for i, v in enumerate(p)]  # fmt: skip
    for system in ("base", "capcal"):
        share, queries, rankings = shuffled_first(system)
        rows += [{"panel": f"shuffled real passages, {system}",
                  "measure": "share of rankings that put this input position first",
                  "position": i + 1, "value": float(v), "queries": queries, "rankings": rankings,
                  "source": f"{SHUFFLED}/{system}_*_counts.csv"}
                 for i, v in enumerate(share)]  # fmt: skip
    write_csv(tables / "first_rank.csv", rows)
    pp._style()
    pp.fig_first_rank(figures)
    write_readme(
        tables,
        figures,
        "first_rank",
        "Which input position is ranked first",
        """
Qwen3-0.6B on TREC DL 2019-2023. The probability panels are the mean probability of each
identifier at the first decoding step, normalised over the 20 identifiers, from the traces of
all 308 queries in their original order. With real passages, position 1 is also BM25's top
candidate on DL21-DL23, so part of its probability reflects relevance. The figure shows three
of the panels (real, empty, code default); the paper-string and passage[1] panels are extra.
The shuffled panels count selections, not probabilities: ten shuffles of each of the 302
evaluated queries, base and CapCal (from the PSC runs, committed under
`results/tables/shuffled_position_bias/`).
""",
        {
            "first_rank.csv": "long format: one row per panel and input position (20 each), "
            "with the value, the number of queries and, for the shuffled panels, rankings",
            "first_rank.pdf": "Figure: first-rank probability by input position",
            "first_rank.png": "PNG of the same figure",
        },
        run_rows(
            [r.run_dir(exp, d, v) for _, exp, v, _ in FIRST_RANK_PANELS for d in r.TRACE_SETS]
        ),  # fmt: skip
        [
            f"{SHUFFLED}/{{base,capcal}}_{{{','.join(SETS)}}}_counts.csv",
            f"{SHUFFLED}/{{base,capcal}}_summary.json",
        ],  # fmt: skip
    )


# ---------------------------------------------------------------------------- model family
def family_bias(tables: Path, figures: Path) -> None:
    from reproduction.analysis import family_bias as fb

    data = fb.collect()
    (tables / "family_bias.json").write_text(json.dumps(data, indent=1))
    texs = [("table_family_gain", fb.table_gain(data)), ("table_family_bias", fb.table_bias(data))]
    if data["beir"]:
        texs.append(("table_family_beir", fb.table_beir(data)))
    for name, tex in texs:
        (tables / f"{name}.tex").write_text(tex)
    pp._style()
    fb.figure_by_model(data, figures, "sequence")
    fb.figure_prior(data, figures, "sequence")
    fb.figure_relevant_position(data, figures, "sequence")
    fb.figure_gain_vs_bias(data, figures)
    fb.figure_ndcg_vs_bias(data, figures)

    dl_sets = sorted(set(SETS) | set(r.TRACE_SETS), key=(SETS + r.TRACE_SETS).index)
    dirs = [p for row in data["rows"]
            for p in fb.locate(row["model"], row["variant"], dl_sets).values()]  # fmt: skip
    for row in data["qwen_sizes"]:
        dirs += fb.locate(row["model"], "authors", SETS + ["dl19-qrels", "dl20-qrels"],
                          ["size-bias"]).values()  # fmt: skip
    runs = run_rows(dirs)

    figs = {}
    for stem, text in (
        ("family_bias_by_model_sequence", "mean output rank per input position, before and "
         "after CapCal, one panel per family (sequence scoring; Gemma after one `[`)"),
        ("family_bias_prior_sequence", "first-step probability per input position with real "
         "passages and with placeholders, one panel per family"),
        ("family_bias_relevant_position_sequence", "where the relevant passages end up, by "
         "input position"),
        ("family_bias_gain_vs_bias", "CapCal gain against base position bias (TV), with the "
         "Qwen3 sizes in grey"),
        ("family_bias_ndcg_vs_bias", "nDCG@10 against position bias, base and CapCal"),
    ):  # fmt: skip
        figs[f"{stem}.pdf"] = f"Figure: {text}"
        figs[f"{stem}.png"] = "PNG of the same figure"
    write_readme(
        tables,
        figures,
        "family_bias",
        "Position bias and CapCal gain per model family",
        """
Qwen3-4B, Llama-3.2-3B-Instruct, Gemma-3-4B-it and Mistral-7B-Instruct-v0.3 with the
authors' prompt, FP32, top 20. Gains: nDCG@10 over the 302 DL19-DL23 queries (pool scorer),
bootstrap 95% CI, paired t-test with Holm correction over all rows. Bias: DL19 and DL20 only
(97 queries, candidates in document-id order), share of rankings with input position 1 first
and total variation of P(output rank | input position) against random rankings. `digits` is
the authors' scoring rule, `sequence` scores the full label. Gemma puts almost no probability
on the identifiers after the authors' doubled bracket, so its `sequence-single` run (one `[`)
gets its own table row and replaces its `[[` runs in every figure. Llama cannot use the
digits rule (it writes 10-20 as one token). Qwen3-4B with the digits rule and the grey Qwen3
size points come from the size-bias runs. `family_bias.json` lists every (model, variant)
pair without runs under `missing`.
""",
        {
            "family_bias.json": "everything behind the tables and figures: per row the nDCG@10 "
            "gain with CI and p, bias (first share with Wilson CI, TV), mean output rank per "
            "position, relevant-passage positions, placeholder prior and real first-step "
            "profile with their correlation, share of steps at the alpha cap; plus the random-"
            "ranking TV, the Qwen3 size points and the missing rows",
            "table_family_gain.tex": "Table: nDCG@10 and CapCal gain per family and scoring",
            "table_family_bias.tex": "Table: position bias per family and scoring",
            "table_family_beir.tex": "Table: BEIR results per family (only when those runs exist)",
            **figs,
        },
        runs,
    )


# ------------------------------------------------------------------------------ model size
def model_size(tables: Path, figures: Path) -> None:
    from reproduction.analysis import size_bias as sb

    data = sb.collect()
    (tables / "size_bias.json").write_text(json.dumps(data, indent=1))
    for name, tex in (("model_size_gain", sb.table_gain(data)),
                      ("model_size_bias", sb.table_bias(data))):  # fmt: skip
        (tables / f"{name}.tex").write_text(tex)
    summary = []
    for row in data["rows"]:
        e, b = row["ndcg"], row["bias"]
        summary.append({
            "model": row["model"], "size_b": row["size"], "context": row["context"],
            "queries": e["n"], "base": e["base"], "capcal": e["capcal"], "gain": e["gain"],
            "gain_ci_low": e["ci"][0], "gain_ci_high": e["ci"][1], "p": e["p"],
            "p_holm": e["p_holm"], "bias_queries": b["base"]["n"],
            **{f"{k}_{s}": v for s in sb.SYSTEMS
               for k, v in (("first", b[s]["first"]), ("first_ci_low", b[s]["ci"][0]),
                            ("first_ci_high", b[s]["ci"][1]), ("tv", b[s]["tv"]))},
            "tv_random": data["tv_null"], "tv_random_upper": data["tv_null_upper"],
            "prior_first": row["prior_first"], "prior_queries": row["n"],
            "alpha_capped": row["alpha_capped"],
        })  # fmt: skip
    write_csv(tables / "size_bias_summary.csv", summary)
    write_csv(tables / "size_bias_mean_rank.csv", [
        {"model": model, "context": context, "system": system, "position": i + 1,
         "mean_output_rank": float(v)}
        for model, _ in sb.MODELS for context in sb.CONTEXTS for system in sb.SYSTEMS
        for i, v in enumerate(sb.mean_output_rank(model, context, system))
    ])  # fmt: skip
    pp._style()
    sb.figure(data, figures)
    sb.figure_by_model(data, figures)
    runs = run_rows(paths.results_root() / "runs" / "size-bias" / model / d / context / r.SEED
                    for model, _ in sb.MODELS for context in sb.CONTEXTS for d in DL_RUN_SETS)  # fmt: skip
    band = 1.96 * math.sqrt((sb.N**2 - 1) / 12 / data["n_bias"])
    write_readme(
        tables,
        figures,
        "model_size",
        "Position bias and CapCal gain per Qwen3 size",
        f"""
Qwen3-0.6B, 1.7B, 4B and 8B with the authors' prompt and adaptive alpha, each with the
released doubled bracket (`authors`) and with a single `[` (`single-bracket`). Gains: nDCG@10
over the 302 DL19-DL23 queries (pool scorer), bootstrap 95% CI, paired t-test with Holm
correction over the eight model/context pairs. These DL-only gains differ from the
ten-dataset gains in `gain_vs_size.json`. Bias: DL19 and DL20 only ({data["n_bias"]} queries,
candidates in document-id order): share of rankings with input position 1 first (Wilson
95% CI) and total variation of P(output rank | input position); random rankings give
TV {data["tv_null"]:.3f}. Placeholder prior of [1] at the first step and the share of steps at
the alpha cap come from the traces of all 308 queries. In `size_bias_by_model`, the grey band
is 10.5 +/- {band:.2f}, the 95% range of one position's mean rank under random rankings.
""",
        {
            "size_bias.json": "everything behind the tables and both figures, per model and "
            "context",
            "size_bias_summary.csv": "one row per model and context: nDCG@10 base and CapCal, "
            "gain with CI, p and Holm p; [1]-first share with Wilson CI and TV, base and CapCal; "
            "TV of random rankings; placeholder prior of [1]; share of steps at the alpha cap",
            "size_bias_mean_rank.csv": "mean output rank of each input position, per model, "
            "context and system (the `authors` rows are plotted in `size_bias_by_model`)",
            "model_size_gain.tex": "Table: CapCal gain per size and scoring context",
            "model_size_bias.tex": "Table: position bias per size and scoring context",
            "gain_vs_size.json": "not written by this command: ten-dataset gains from "
            "`python scripts/plots/gain_vs_size.py`",
            "size_bias.pdf": "Figure: (a) gain, (b) [1] ranked first, (c) TV, per size",
            "size_bias.png": "PNG of the same figure",
            "size_bias_by_model.pdf": "Figure: mean output rank per input position, per size",
            "size_bias_by_model.png": "PNG of the same figure",
            "gain_vs_size.pdf": "not written by this command: `scripts/plots/gain_vs_size.py`",
            "gain_vs_size.png": "PNG of the same figure",
        },
        runs,
    )


# ------------------------------------------------------------------------------------ main
STUDIES = {
    "alpha_ablation": (alpha_ablation, True),
    "placeholders": (placeholders, False),
    "identifiers": (identifiers, False),
    "first_rank": (first_rank, True),
    "family_bias": (family_bias, True),
    "model_size": (model_size, True),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("studies", nargs="*", metavar="STUDY", help=", ".join(STUDIES))
    args = parser.parse_args(argv)
    unknown = sorted(set(args.studies) - set(STUDIES))
    if unknown:
        parser.error(f"unknown study {unknown}; choose from {', '.join(STUDIES)}")
    for study in args.studies or STUDIES:
        fn, has_figures = STUDIES[study]
        tables = paths.results_root() / "tables" / study
        figures = paths.results_root() / "figures" / study if has_figures else None
        for d in (tables, figures):
            if d is not None:
                d.mkdir(parents=True, exist_ok=True)
        print(study)
        fn(tables, figures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
