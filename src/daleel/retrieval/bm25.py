"""BM25 over in-force articles (Lucene idf and saturation, the bm25s default variant).

Own implementation rather than bm25s: the corpus is about 200 articles, exclusion must remove an
article from the collection statistics (bm25s's weight_mask only zeros its score), and ties must
break deterministically by corpus order. With chunking, chunks are the BM25 documents and an
article scores the maximum over its chunks.
"""

import math
from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from daleel.retrieval.chunks import (
    CHUNK_TOKENS,
    Hit,
    chunk_articles,
    rank_articles,
    select_articles,
)
from daleel.text.normalize import analyze

__all__ = ["CHUNKED_CONFIGS", "CONFIGS", "BM25Index", "Config", "Hit"]


@dataclass(frozen=True)
class Config:
    name: str
    strip_prefixes: bool
    k1: float = 1.5
    b: float = 0.75
    chunk_tokens: int | None = None


CONFIGS = (Config("bm25-plain", strip_prefixes=False), Config("bm25-prefix", strip_prefixes=True))
CHUNKED_CONFIGS = (
    Config("bm25-plain-chunked", strip_prefixes=False, chunk_tokens=CHUNK_TOKENS),
    Config("bm25-prefix-chunked", strip_prefixes=True, chunk_tokens=CHUNK_TOKENS),
)


class BM25Index:
    def __init__(
        self,
        articles: Iterable[Mapping[str, Any]],
        config: Config,
        exclude: Collection[str] = frozenset(),
    ) -> None:
        self.config = config
        self.chunks = chunk_articles(select_articles(articles, exclude), config.chunk_tokens)
        self.article_ids = self.chunks.article_ids
        term_counts = [Counter(analyze(t, config.strip_prefixes)) for t in self.chunks.texts]
        lengths = [sum(c.values()) for c in term_counts]
        avg_length = sum(lengths) / len(lengths) if lengths else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, counts in enumerate(term_counts):
            for term, tf in counts.items():
                self.postings.setdefault(term, []).append((i, tf))
        n = len(term_counts)
        self.idf = {
            t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()
        }
        self.norms = [
            config.k1 * (1 - config.b + config.b * length / avg_length) for length in lengths
        ]

    def __len__(self) -> int:
        return len(self.article_ids)

    def scores(self, query: str) -> dict[int, float]:
        """Scores by chunk row; without chunking a row is an article."""
        k1 = self.config.k1
        out: dict[int, float] = {}
        for term in sorted(set(analyze(query, self.config.strip_prefixes))):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in self.postings[term]:
                out[i] = out.get(i, 0.0) + idf * tf * (k1 + 1) / (tf + self.norms[i])
        return out

    def search(self, query: str, k: int | None = None) -> list[Hit]:
        positive = {i: s for i, s in self.scores(query).items() if s > 0}
        return rank_articles(positive, self.chunks)[:k]
