"""BM25 over in-force articles (Lucene idf and saturation, the bm25s default variant).

Own implementation rather than bm25s: the corpus is about 200 articles, exclusion must remove an
article from the collection statistics (bm25s's weight_mask only zeros its score), and ties must
break deterministically by corpus order.
"""

import math
from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from daleel.text.normalize import analyze


@dataclass(frozen=True)
class Config:
    name: str
    strip_prefixes: bool
    k1: float = 1.5
    b: float = 0.75


CONFIGS = (Config("bm25-plain", strip_prefixes=False), Config("bm25-prefix", strip_prefixes=True))


@dataclass(frozen=True)
class Hit:
    article_id: str
    score: float


class BM25Index:
    def __init__(
        self,
        articles: Iterable[Mapping[str, Any]],
        config: Config,
        exclude: Collection[str] = frozenset(),
    ) -> None:
        articles = list(articles)
        unknown = set(exclude) - {a["article_id"] for a in articles}
        if unknown:
            raise ValueError(f"exclude has unknown article ids {sorted(unknown)}")
        docs = [a for a in articles if a["status"] == "in_force" and a["article_id"] not in exclude]
        self.config = config
        self.article_ids = [a["article_id"] for a in docs]
        term_counts = [Counter(analyze(a["text"], config.strip_prefixes)) for a in docs]
        lengths = [sum(c.values()) for c in term_counts]
        avg_length = sum(lengths) / len(lengths) if lengths else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, counts in enumerate(term_counts):
            for term, tf in counts.items():
                self.postings.setdefault(term, []).append((i, tf))
        n = len(docs)
        self.idf = {
            t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()
        }
        self.norms = [
            config.k1 * (1 - config.b + config.b * length / avg_length) for length in lengths
        ]

    def __len__(self) -> int:
        return len(self.article_ids)

    def scores(self, query: str) -> dict[int, float]:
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
        ranked = sorted(self.scores(query).items(), key=lambda item: (-item[1], item[0]))
        return [Hit(self.article_ids[i], s) for i, s in ranked[:k] if s > 0]
