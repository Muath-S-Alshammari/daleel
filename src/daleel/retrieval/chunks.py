"""Indexing units shared by every retriever: in-force selection, exclusion and paragraph chunks.

An article longer than the chunk threshold is split at line breaks into chunks of consecutive
paragraphs, each at most the threshold unless a single paragraph is longer. Retrieval scores
chunks; an article's score is the maximum over its chunks, so results and citations stay at
article level.
"""

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from daleel.text.normalize import analyze

# About 2.7 times the median in-force article (48 tokens), just above the 90th percentile (116).
# Chunks then stay close to a typical article's length.
CHUNK_TOKENS = 128


@dataclass(frozen=True)
class Hit:
    article_id: str
    score: float


@dataclass(frozen=True)
class Chunks:
    article_ids: list[str]
    texts: list[str]
    chunk_article: list[int]

    def subset(self, rows: Sequence[int]) -> "Chunks":
        kept = sorted({self.chunk_article[r] for r in rows})
        position = {a: i for i, a in enumerate(kept)}
        return Chunks(
            article_ids=[self.article_ids[a] for a in kept],
            texts=[self.texts[r] for r in rows],
            chunk_article=[position[self.chunk_article[r]] for r in rows],
        )


def token_count(text: str) -> int:
    return len(analyze(text))


def check_exclude(articles: Sequence[Mapping[str, Any]], exclude: Collection[str]) -> None:
    unknown = set(exclude) - {a["article_id"] for a in articles}
    if unknown:
        raise ValueError(f"exclude has unknown article ids {sorted(unknown)}")


def select_articles(
    articles: Iterable[Mapping[str, Any]], exclude: Collection[str] = frozenset()
) -> list[Mapping[str, Any]]:
    articles = list(articles)
    check_exclude(articles, exclude)
    return [a for a in articles if a["status"] == "in_force" and a["article_id"] not in exclude]


def split_article(text: str, max_tokens: int | None) -> list[str]:
    if max_tokens is None or token_count(text) <= max_tokens:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for line in (line.strip() for line in text.split("\n")):
        if not line:
            continue
        n = token_count(line)
        if current and size + n > max_tokens:
            chunks.append("\n".join(current))
            current, size = [], 0
        current.append(line)
        size += n
    if current:
        chunks.append("\n".join(current))
    return chunks


def chunk_articles(articles: Sequence[Mapping[str, Any]], max_tokens: int | None) -> Chunks:
    texts: list[str] = []
    chunk_article: list[int] = []
    for i, article in enumerate(articles):
        for text in split_article(article["text"], max_tokens):
            texts.append(text)
            chunk_article.append(i)
    return Chunks([a["article_id"] for a in articles], texts, chunk_article)


def rank_articles(chunk_scores: Mapping[int, float], chunks: Chunks) -> list[Hit]:
    """Article score is the maximum over its chunks; ties break by corpus order."""
    best: dict[int, float] = {}
    for row, score in chunk_scores.items():
        article = chunks.chunk_article[row]
        if article not in best or score > best[article]:
            best[article] = score
    ranked = sorted(best.items(), key=lambda item: (-item[1], item[0]))
    return [Hit(chunks.article_ids[a], s) for a, s in ranked]
