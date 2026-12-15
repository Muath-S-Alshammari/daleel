"""Reciprocal rank fusion (Cormack et al. 2009) of article rankings.

score(a) = sum over rankings of 1 / (k + rank of a), ranks counted from 1; an article missing
from a ranking adds nothing for it. Ties break by the best single rank, then article id.
"""

from collections.abc import Sequence
from typing import Protocol

from daleel.retrieval.chunks import Hit

RRF_K = 60


class Retriever(Protocol):
    def search(self, query: str, k: int | None = None) -> list[Hit]: ...


def rrf(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[Hit]:
    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for ranking in rankings:
        for rank, article_id in enumerate(ranking, 1):
            scores[article_id] = scores.get(article_id, 0.0) + 1 / (k + rank)
            best_rank[article_id] = min(rank, best_rank.get(article_id, rank))
    ranked = sorted(scores, key=lambda a: (-scores[a], best_rank[a], a))
    return [Hit(a, scores[a]) for a in ranked]


class HybridRetriever:
    """Fuses full rankings of retrievers that were built with the same exclude set."""

    def __init__(self, retrievers: Sequence[Retriever], k: int = RRF_K) -> None:
        self.retrievers = list(retrievers)
        self.k = k

    def search(self, query: str, k: int | None = None) -> list[Hit]:
        rankings = [[h.article_id for h in r.search(query)] for r in self.retrievers]
        return rrf(rankings, self.k)[:k]
