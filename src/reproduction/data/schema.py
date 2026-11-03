"""The single in-memory representation of a reranking problem.

Every loader produces :class:`RankingInstance` objects and every reranker consumes
them, so model code never has to know where the data came from (TREC DL, BEIR, the
authors' pickles, synthetic test fixtures, ...).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Candidate:
    """One first-stage retrieved passage."""

    doc_id: str
    text: str
    title: str = ""
    score: float | None = None  # first-stage retrieval score (e.g. BM25)
    rank: int | None = None  # 1-based first-stage rank

    def content(self, *, include_title: bool = True) -> str:
        """Text shown to the reranker. RankGPT-style prompts prepend the title when present."""
        if include_title and self.title:
            return f"{self.title} {self.text}".strip()
        return self.text.strip()


@dataclass
class RankingInstance:
    """A query, its ordered candidate list and the full relevance judgements for the query.

    ``qrels`` holds *all* judged documents for this query, not only those among the
    candidates. Evaluation must use the full set so that the ideal DCG is computed the
    standard way (relevant documents missing from the pool count against the system).
    """

    dataset: str
    query_id: str
    query_text: str
    candidates: list[Candidate]
    qrels: dict[str, int] = field(default_factory=dict)

    # ------------------------------------------------------------------ convenience
    def __len__(self) -> int:
        return len(self.candidates)

    @property
    def doc_ids(self) -> list[str]:
        return [c.doc_id for c in self.candidates]

    def relevance_of(self, doc_id: str) -> int:
        return int(self.qrels.get(doc_id, 0))

    @property
    def candidate_relevance(self) -> list[int]:
        """Relevance grade of each candidate, in candidate order."""
        return [self.relevance_of(c.doc_id) for c in self.candidates]

    def num_relevant(self, min_grade: int = 1) -> int:
        """Number of judged documents with grade >= ``min_grade`` for this query (pool-independent)."""
        return sum(1 for g in self.qrels.values() if g >= min_grade)

    def top(self, k: int) -> RankingInstance:
        """Copy with only the first ``k`` candidates (first-stage order preserved)."""
        return replace(self, candidates=list(self.candidates[:k]))

    def reordered(self, order: Sequence[int]) -> RankingInstance:
        """Copy with candidates permuted by 0-based positions ``order``."""
        if sorted(order) != list(range(len(self.candidates))):
            raise ValueError("order must be a permutation of candidate positions")
        return replace(self, candidates=[self.candidates[i] for i in order])

    def with_candidates(self, candidates: Iterable[Candidate]) -> RankingInstance:
        return replace(self, candidates=list(candidates))
