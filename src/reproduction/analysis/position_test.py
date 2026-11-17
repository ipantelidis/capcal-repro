"""Controlled position test: one relevant passage moved through every input position.

Follows the controlled experiment of DebiasFirst (Qiao et al., 2026, Sec. 6, Fig. 4), which
places the relevant passage at positions 1 to 20 of a 20-passage list. Their paper does not
say how the other passages are chosen or which metric is plotted; our choices:

* one relevant passage per query: the highest grade in the BM25 list, at least ``min_grade``
  (TREC DL binary relevance starts at grade 2); ties go to the higher BM25 rank;
* ``n - 1`` negatives: the highest-ranked BM25 passages *judged* not relevant (grade 0),
  kept in BM25 order; unjudged passages are never used, so no hidden relevant passage
  can enter the list;
* queries without such a passage or without enough judged negatives are skipped.

With a single relevant passage, nDCG@10 within the list is ``1 / log2(rank + 1)`` for
``rank <= 10`` and 0 otherwise, whatever its grade (the gain cancels against the ideal).
This module holds the pure logic; the model runs in
:mod:`reproduction.experiments.run_position_test`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from reproduction.data.schema import Candidate, RankingInstance


@dataclass(frozen=True)
class PositionCase:
    """One query of the test: its relevant passage and its fixed negatives."""

    dataset: str
    query_id: str
    query_text: str
    relevant: Candidate
    grade: int
    negatives: tuple[Candidate, ...]

    @property
    def n(self) -> int:
        return len(self.negatives) + 1

    def passages(self, position: int) -> list[Candidate]:
        """The list with the relevant passage at ``position`` (1-based), negatives in order."""
        if not 1 <= position <= self.n:
            raise ValueError(f"position {position} outside 1..{self.n}")
        out = list(self.negatives)
        out.insert(position - 1, self.relevant)
        return out


def build_case(inst: RankingInstance, *, n: int = 20, min_grade: int = 2) -> PositionCase | None:
    """The case for one query, or ``None`` when the BM25 list cannot supply it."""
    graded = [(c, inst.qrels.get(c.doc_id)) for c in inst.candidates]
    relevant = [(c, g) for c, g in graded if g is not None and g >= min_grade]
    negatives = [c for c, g in graded if g == 0][: n - 1]
    if not relevant or len(negatives) < n - 1:
        return None
    best = max(g for _, g in relevant)
    doc, grade = next((c, g) for c, g in relevant if g == best)  # first = highest BM25 rank
    return PositionCase(inst.dataset, inst.query_id, inst.query_text, doc, grade, tuple(negatives))


def build_cases(
    instances: Iterable[RankingInstance], *, n: int = 20, min_grade: int = 2
) -> list[PositionCase]:
    return [c for inst in instances if (c := build_case(inst, n=n, min_grade=min_grade))]


# --------------------------------------------------------------------------------- metrics
def rank_of(order: Sequence[int], identifier: int) -> int:
    """1-based output rank of ``identifier`` in ``order`` (a full permutation of 1..n)."""
    return list(order).index(identifier) + 1


def ndcg10_single(rank: int) -> float:
    return 1.0 / math.log2(rank + 1) if rank <= 10 else 0.0


def bootstrap_mean_ci(
    values: Sequence[float], *, n_resamples: int = 10_000, seed: int = 42
) -> tuple[float, float]:
    """95% percentile interval of the mean, same resampling as the significance module."""
    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_resamples, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def per_position(ranks: dict[str, dict[int, int]], n: int) -> list[dict]:
    """Per position: mean nDCG@10 (with CI), top-1 rate and mean rank over queries.

    ``ranks[query_id][position]`` is the output rank of the relevant passage.
    """
    rows = []
    for p in range(1, n + 1):
        r = [ranks[q][p] for q in ranks]
        nd = [ndcg10_single(x) for x in r]
        lo, hi = bootstrap_mean_ci(nd)
        rows.append({
            "position": p, "queries": len(r), "nDCG@10": float(np.mean(nd)), "ci_low": lo,
            "ci_high": hi, "top1": float(np.mean([x == 1 for x in r])),
            "mean_rank": float(np.mean(r)),
        })  # fmt: skip
    return rows


def position_summary(rows: list[dict], ranks: dict[str, dict[int, int]], n: int) -> dict:
    """How much the score depends on position: spread over positions and a Friedman test.

    The Friedman test treats queries as blocks and positions as treatments; a small p means
    the relevant passage's nDCG@10 depends on where it is placed.
    """
    from scipy.stats import friedmanchisquare

    values = [r["nDCG@10"] for r in rows]
    by_position = [[ndcg10_single(ranks[q][p]) for q in ranks] for p in range(1, n + 1)]
    flat = all(len(set(col)) == 1 for col in zip(*by_position, strict=True))
    stat, p = (0.0, 1.0) if flat else friedmanchisquare(*by_position)
    worst = min(range(n), key=lambda i: values[i])
    best = max(range(n), key=lambda i: values[i])
    return {
        "mean": float(np.mean(values)), "min": values[worst], "worst_position": worst + 1,
        "max": values[best], "best_position": best + 1, "spread": values[best] - values[worst],
        "std": float(np.std(values)), "friedman_chi2": float(stat), "friedman_p": float(p),
    }  # fmt: skip
