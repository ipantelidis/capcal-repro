"""A position prior measured on real passages under shuffling, and two ways to remove it.

CapCal (Lv et al., 2026) estimates the position bias by replacing every passage with a
placeholder. Here the bias is measured with real content instead: each candidate list is
shuffled ``k`` times and the probability the model gives each identifier letter is averaged.
After shuffling, relevance is independent of position, so any departure from uniform is
position bias as it appears on real content. The prior is per model, not per query.

Two estimators and two corrections:

* ``arithmetic``: mean probability per letter, renormalised; used with the CapCal correction
  ``p - alpha * (prior - 1/N)`` (``subtract``), so only the prior changes;
* ``geometric``: softmax of the mean log-probability per letter, the estimator of PriDe
  (Zheng et al., ICLR 2024, Eq. 7); used with their correction ``p / prior`` (``divide``,
  their Eq. 8). PriDe permutes cyclically; random shuffles are used here (20 passes per
  query would be needed for a full cycle of 20 passages).

Priors are estimated leave-one-dataset-out: the prior for a dataset comes from the shuffles
of the other datasets, so no list is ranked with a prior that saw it. No relevance labels
are used at any point.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping, Sequence

from reproduction.reranking.single_step import Ranking, rank_identifiers

ESTIMATORS = ("arithmetic", "geometric")
LOG_FLOOR = 1e-12  # probabilities below this are treated as this in the log mean


def shuffles(n: int, k: int, key: str) -> list[list[int]]:
    """``k`` random orders of ``range(n)`` (Fisher-Yates), deterministic for ``key``."""
    rng = random.Random(key)
    out = []
    for _ in range(k):
        order = list(range(n))
        rng.shuffle(order)
        out.append(order)
    return out


def estimate_prior(
    samples: Iterable[Mapping[int, float]], n: int, estimator: str = "arithmetic"
) -> dict[int, float]:
    """Prior over identifiers ``1..n`` from per-list letter probabilities (all letters, no cut).

    The result sums to 1. ``arithmetic`` averages probabilities; ``geometric`` averages
    log-probabilities and applies a softmax, as PriDe does.
    """
    if estimator not in ESTIMATORS:
        raise ValueError(f"unknown estimator {estimator!r}; allowed: {ESTIMATORS}")
    totals = [0.0] * n
    count = 0
    for sample in samples:
        for i in range(1, n + 1):
            p = sample.get(i, 0.0)
            totals[i - 1] += p if estimator == "arithmetic" else math.log(max(p, LOG_FLOOR))
        count += 1
    if count == 0:
        raise ValueError("no samples to estimate a prior from")
    means = [t / count for t in totals]
    if estimator == "arithmetic":
        z = sum(means)
        return {i + 1: m / z for i, m in enumerate(means)}
    top = max(means)
    exp = [math.exp(m - top) for m in means]
    z = sum(exp)
    return {i + 1: e / z for i, e in enumerate(exp)}


def leave_one_out(
    by_dataset: Mapping[str, Sequence[Mapping[int, float]]], n: int, estimator: str
) -> dict[str, dict[int, float]]:
    """For every dataset, the prior estimated from all the other datasets."""
    if len(by_dataset) < 2:
        raise ValueError("leave-one-dataset-out needs at least two datasets")
    return {
        held_out: estimate_prior(
            (s for d, samples in by_dataset.items() if d != held_out for s in samples),
            n,
            estimator,
        )
        for held_out in by_dataset
    }


def total_variation(prior: Mapping[int, float], n: int) -> float:
    """Distance of a prior from uniform: 0 = no position preference, near 1 = one letter."""
    return 0.5 * sum(abs(prior.get(i, 0.0) - 1.0 / n) for i in range(1, n + 1))


# ---------------------------------------------------------------------------- corrections
def rank_divide(real: Mapping[int, float], n: int, prior: Mapping[int, float]) -> Ranking:
    """PriDe's correction ``p / prior`` on the scored letters; unscored ones keep input order."""
    scores = {i: p / max(prior.get(i, 0.0), LOG_FLOOR) for i, p in real.items()}
    ranked = sorted(scores, key=lambda i: (-scores[i], i))
    rest = [i for i in range(1, n + 1) if i not in scores]
    return Ranking(ranked + rest, len(scores), 0.0, 0.0)


def rank_with(
    method: str,
    real: Mapping[int, float],
    n: int,
    *,
    placeholder_prior: Mapping[int, float] | None = None,
    shuffle_priors: Mapping[str, Mapping[int, float]] | None = None,
    alpha: str | float = "adaptive",
) -> Ranking:
    """One of the compared methods on a single list.

    ``base``: their reader. ``placeholder``: one-step CapCal (placeholder prior, subtract).
    ``shuffle-subtract``: the same correction with the arithmetic shuffle prior.
    ``shuffle-divide``: PriDe's correction with the geometric shuffle prior.
    ``placeholder-divide``: PriDe's correction with the placeholder prior (ablation).
    """
    real = dict(real)
    if method == "base":
        return rank_identifiers(real, n)
    if method == "placeholder":
        return rank_identifiers(real, n, prior=dict(placeholder_prior), alpha=alpha)
    if method == "shuffle-subtract":
        return rank_identifiers(real, n, prior=dict(shuffle_priors["arithmetic"]), alpha=alpha)
    if method == "shuffle-divide":
        return rank_divide(real, n, shuffle_priors["geometric"])
    if method == "placeholder-divide":  # ablation: CapCal's per-query prior, PriDe's correction
        return rank_divide(real, n, placeholder_prior)
    raise ValueError(f"unknown method {method!r}")


METHODS = ("base", "placeholder", "shuffle-subtract", "shuffle-divide")
# Ablation on the main runs: is it the prior or the correction that matters? (name, method, alpha)
ABLATION = (
    ("placeholder-divide", "placeholder-divide", None),
    *((f"placeholder-subtract a={a}", "placeholder", a) for a in (0.25, 0.5, 1.0)),
    *((f"shuffle-subtract a={a}", "shuffle-subtract", a) for a in (0.25, 0.5, 1.0)),
)
