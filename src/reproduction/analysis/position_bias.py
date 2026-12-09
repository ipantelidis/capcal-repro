"""Position bias measured on shuffled candidate lists.

When the candidates are shuffled, a passage's input position carries no information about its
relevance, on average over shuffles. Any dependence of a passage's output rank on its input
position is therefore position bias. The input is ``shuffles.jsonl`` as written by
:mod:`reproduction.experiments.run_psc`: per query, ``permutations[j][p]`` is the candidate shown
at input position ``p`` in shuffle ``j``, and ``preferences[j]`` lists candidates best first.

Measures, all on rankings of the same model:

* ``counts[p, r]``: how often the passage at input position ``p`` ends at output rank ``r``.
  Its row-normalised form is the bias heatmap; an unbiased ranker gives flat rows.
* ``tv``: mean total variation distance of the heatmap rows from uniform, with a permutation null
  (``tv_null``) because finite samples are never exactly flat.
* ``spearman``: mean rank correlation between input position and output rank (0 = no bias,
  1 = output equals input order).
* ``kendall``: permutation sensitivity, the mean normalised Kendall tau distance between the
  outputs for two shuffles of the same query (0 = order invariant, 0.5 = unrelated rankings).
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from reproduction import paths
from reproduction.utils import get_logger, read_jsonl, write_json

log = get_logger(__name__)

N_CANDIDATES = 20


def position_rank_counts(rows: Iterable[dict[str, Any]], n: int = N_CANDIDATES) -> np.ndarray:
    """``counts[input position, output rank]`` over every shuffle of every query with ``n`` candidates."""
    counts = np.zeros((n, n), dtype=np.int64)
    for row in rows:
        if row["n_candidates"] != n:
            continue
        for permutation, preference in zip(row["permutations"], row["preferences"], strict=True):
            input_position = np.empty(n, dtype=np.int64)
            input_position[np.asarray(permutation)] = np.arange(n)
            counts[input_position[np.asarray(preference)], np.arange(n)] += 1
    return counts


def row_distributions(counts: np.ndarray) -> np.ndarray:
    """Each row as a probability distribution over output ranks."""
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros(counts.shape), where=totals > 0)


def tv_from_uniform(counts: np.ndarray) -> float:
    """Mean total variation distance of the rows from the uniform distribution."""
    n = counts.shape[1]
    return float(0.5 * np.abs(row_distributions(counts) - 1 / n).sum(axis=1).mean())


def tv_null(n_rankings: int, n: int = N_CANDIDATES, n_sim: int = 200, seed: int = 42) -> np.ndarray:
    """TV of ``n_rankings`` uniformly random permutations, ``n_sim`` times: the no-bias reference."""
    rng = np.random.default_rng(seed)
    out = np.empty(n_sim)
    for s in range(n_sim):
        ranks = rng.permuted(np.tile(np.arange(n), (n_rankings, 1)), axis=1)
        counts = np.zeros((n, n), dtype=np.int64)
        np.add.at(counts, (np.tile(np.arange(n), n_rankings), ranks.ravel()), 1)
        out[s] = tv_from_uniform(counts)
    return out


def _output_ranks(preference: Sequence[int]) -> np.ndarray:
    ranks = np.empty(len(preference), dtype=np.int64)
    ranks[np.asarray(preference)] = np.arange(len(preference))
    return ranks


def spearman_input_output(permutation: Sequence[int], preference: Sequence[int]) -> float:
    """Spearman correlation between each candidate's input position and output rank."""
    n = len(permutation)
    input_position = _output_ranks(permutation)  # same inversion: position of each candidate
    d = input_position - _output_ranks(preference)
    return float(1 - 6 * np.sum(d**2) / (n * (n**2 - 1)))


def kendall_distance(a: Sequence[int], b: Sequence[int]) -> float:
    """Normalised Kendall tau distance between two rankings of the same candidates."""
    ra, rb = _output_ranks(a), _output_ranks(b)
    n = len(ra)
    i, j = np.triu_indices(n, k=1)
    discordant = np.sum((ra[i] - ra[j]) * (rb[i] - rb[j]) < 0)
    return float(discordant / (n * (n - 1) / 2))


def summarise(rows: list[dict[str, Any]], n: int = N_CANDIDATES, seed: int = 42) -> dict[str, Any]:
    """All measures for one set of shuffled rankings."""
    counts = position_rank_counts(rows, n)
    n_rankings = int(counts.sum() // n)
    full = [r for r in rows if r["n_candidates"] == n]
    spearman = [
        spearman_input_output(p, q)
        for r in full
        for p, q in zip(r["permutations"], r["preferences"], strict=True)
    ]
    kendall_per_query = [
        np.mean([kendall_distance(a, b) for a, b in combinations(r["preferences"], 2)])
        for r in rows
        if r["n_candidates"] >= 2 and len(r["preferences"]) >= 2
    ]
    null = tv_null(n_rankings, n, seed=seed) if n_rankings else np.array([np.nan])
    top = row_distributions(counts)[:, 0]
    return {
        "n_queries": len(rows),
        "n_queries_full_length": len(full),
        "n_rankings": n_rankings,
        "tv": tv_from_uniform(counts),
        "tv_null_mean": float(null.mean()),
        "tv_null_p95": float(np.percentile(null, 95)),
        "spearman": float(np.mean(spearman)),
        "spearman_se": float(np.std(spearman, ddof=1) / np.sqrt(len(spearman))),
        "kendall": float(np.mean(kendall_per_query)),
        "kendall_se": float(np.std(kendall_per_query, ddof=1) / np.sqrt(len(kendall_per_query))),
        "top1_from_first_position": float(top[0]),
        "top1_from_last_position": float(top[-1]),
        "mean_output_rank_by_position": (row_distributions(counts) @ np.arange(1, n + 1)).tolist(),
    }


def plot_heatmaps(matrices: dict[str, np.ndarray], path: Path, title: str) -> None:
    """Small multiples of P(output rank | input position), as a ratio to uniform."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    names = list(matrices)
    cols = min(4, len(names))
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 3.0 * rows), squeeze=False)
    norm = TwoSlopeNorm(vmin=0, vcenter=1, vmax=4)
    image = None
    for ax, name in zip(axes.ravel(), names, strict=False):
        n = matrices[name].shape[0]
        image = ax.imshow(
            row_distributions(matrices[name]) * n, cmap="RdBu_r", norm=norm, origin="upper"
        )
        ax.set_title(name, fontsize=10)
        ax.set_xticks([0, n // 2 - 1, n - 1], [1, n // 2, n], fontsize=8)
        ax.set_yticks([0, n // 2 - 1, n - 1], [1, n // 2, n], fontsize=8)
        ax.set_xlabel("output rank", fontsize=8)
        ax.set_ylabel("input position", fontsize=8)
    for ax in axes.ravel()[len(names) :]:
        ax.axis("off")
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8, label="probability / uniform")
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_mean_rank(summaries: dict[str, dict[str, Any]], path: Path, title: str) -> None:
    """Mean output rank per input position; a flat line at (n + 1) / 2 means no bias."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    n = N_CANDIDATES
    for name, summary in summaries.items():
        ax.plot(
            range(1, n + 1),
            summary["mean_output_rank_by_position"],
            marker="o",
            ms=3,
            lw=1.2,
            label=name,
        )
    ax.axhline((n + 1) / 2, color="grey", lw=1, ls="--", label="no bias")
    ax.set_xlabel("input position")
    ax.set_ylabel("mean output rank")
    ax.set_xticks(range(1, n + 1, 2))
    ax.invert_yaxis()
    ax.legend(fontsize=7, ncol=2, frameon=False)
    ax.set_title(title, fontsize=11)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shuffles-root", type=Path, required=True,
                        help="folder holding <model>/<dataset>/psc-k<k>/seed<seed>/shuffles.jsonl")  # fmt: skip
    parser.add_argument("--model", default="qwen3-0.6b")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", default="base", help="name of the ranker, used in file names")
    parser.add_argument("--run-name", default=None, help="run folder name, default psc-k<k>")
    parser.add_argument("--out", type=Path, default=None,
                        help="custom output directory for both tables and figures")
    args = parser.parse_args(argv)

    out = args.out or paths.results_root() / "tables" / "shuffled_position_bias" / args.model
    figures = args.out or paths.results_root() / "figures" / "shuffled_position_bias" / args.model
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or f"psc-k{args.k}"
    files = sorted(
        args.shuffles_root.glob(f"{args.model}/*/{run_name}/seed{args.seed}/shuffles.jsonl")
    )
    if not files:
        raise SystemExit(f"no shuffles under {args.shuffles_root}/{args.model}")

    summaries, matrices, pooled = {}, {}, []
    for f in files:
        dataset = f.parents[2].name
        rows = list(read_jsonl(f))
        pooled.extend(rows)
        summaries[dataset] = summarise(rows, seed=args.seed)
        matrices[dataset] = position_rank_counts(rows)
        np.savetxt(
            out / f"{args.label}_{dataset}_counts.csv", matrices[dataset], fmt="%d", delimiter=","
        )
    summaries["all"] = summarise(pooled, seed=args.seed)
    matrices["all"] = position_rank_counts(pooled)

    write_json(out / f"{args.label}_summary.json", summaries)
    header = "| dataset | queries | TV (null 95%) | Spearman | Kendall | top-1 from pos. 1 / 20 |"
    lines = [header, "|---|---|---|---|---|---|"]
    for name, s in summaries.items():
        lines.append(
            f"| {name} | {s['n_queries']} | {s['tv']:.3f} ({s['tv_null_p95']:.3f}) | {s['spearman']:.3f} "
            f"| {s['kendall']:.3f} | {s['top1_from_first_position']:.3f} / {s['top1_from_last_position']:.3f} |"
        )
    (out / f"{args.label}_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    plot_heatmaps(
        matrices,
        figures / f"{args.label}_heatmaps.png",
        f"{args.model}, {args.label}: P(output rank | input position)",
    )
    plot_mean_rank({k: v for k, v in summaries.items() if k != "all"}, figures / f"{args.label}_mean_rank.png",
                   f"{args.model}, {args.label}: mean output rank by input position")  # fmt: skip
    log.info("written to %s", out)
    log.info("figures written to %s", figures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
