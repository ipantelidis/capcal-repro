"""Permutation Self-Consistency: shuffles and rank aggregation, with no model involved.

``borda`` and ``rrf`` follow the definitions in the original ``perm-sc`` library, and ``kemeny``
solves the same integer program. Ties are broken in favour of the earlier first-stage position,
so results are deterministic. A preference is a list of candidate positions, best first.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def shuffled_positions(seed: int, query_id: str, shuffle: int, n: int) -> list[int]:
    """Candidate positions in the order shown to the model for this shuffle."""
    positions = list(range(n))
    random.Random(f"{seed}:{query_id}:{shuffle}").shuffle(positions)
    return positions


def to_original(preference: Sequence[int], permutation: Sequence[int]) -> list[int]:
    """Map a ranking of shuffled positions back to original candidate positions."""
    return [permutation[position] for position in preference]


def ranks_from_preferences(preferences: Sequence[Sequence[int]]) -> np.ndarray:
    """``ranks[v, i]`` is the 0-based rank that voter ``v`` gives candidate ``i``."""
    preferences = np.asarray(preferences, dtype=int)
    ranks = np.empty_like(preferences)
    rows = np.arange(len(preferences))[:, None]
    ranks[rows, preferences] = np.arange(preferences.shape[1])
    return ranks


def borda(preferences: Sequence[Sequence[int]]) -> list[int]:
    """Candidates by mean rank across shuffles."""
    return np.argsort(ranks_from_preferences(preferences).mean(axis=0), kind="stable").tolist()


def rrf(preferences: Sequence[Sequence[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion."""
    scores = (1 / (ranks_from_preferences(preferences) + k)).mean(axis=0)
    return np.argsort(-scores, kind="stable").tolist()


def kemeny(preferences: Sequence[Sequence[int]]) -> list[int]:
    """The permutation with the smallest total Kendall tau distance to all preferences."""
    ranks = ranks_from_preferences(preferences)
    n = ranks.shape[1]
    if n == 1:
        return [0]
    pairs = list(combinations(range(n), 2))
    index = {pair: i for i, pair in enumerate(pairs)}
    # x[(i, j)] = 1 places i before j. The perturbation sums to under 1, so it only breaks ties.
    tie_break = 0.5 / len(pairs)
    cost = np.array(
        [
            int(np.sum(ranks[:, j] < ranks[:, i]) - np.sum(ranks[:, i] < ranks[:, j])) - tie_break
            for i, j in pairs
        ]  # fmt: skip
    )
    triples = list(combinations(range(n), 3))
    constraints = None
    if triples:
        matrix = np.zeros((len(triples), len(pairs)))
        for row, (i, j, k) in enumerate(triples):
            matrix[row, index[(i, j)]] = 1
            matrix[row, index[(j, k)]] = 1
            matrix[row, index[(i, k)]] = -1
        constraints = LinearConstraint(matrix, 0, 1)  # transitivity
    result = milp(
        cost,
        integrality=np.ones(len(pairs)),
        bounds=Bounds(0, 1),
        constraints=constraints,
    )
    if not result.success:
        raise RuntimeError(f"Kemeny solver failed: {result.message}")
    before = np.round(result.x).astype(bool)
    wins = np.zeros(n, dtype=int)
    for (i, j), i_first in zip(pairs, before, strict=True):
        wins[i if i_first else j] += 1
    return np.argsort(-wins, kind="stable").tolist()


AGGREGATORS = {"borda": borda, "rrf": rrf, "kemeny": kemeny}
