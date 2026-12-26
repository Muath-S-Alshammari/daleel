"""Dense retrieval: cosine similarity between a query vector and article or chunk vectors.

The encoder sits behind a small protocol so this module never imports torch. Document vectors
are always computed for every in-force chunk and cached; exclusion drops rows afterwards, which
is exact because a vector depends only on its own text.
"""

import hashlib
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from daleel.retrieval.chunks import (
    Hit,
    check_exclude,
    chunk_articles,
    rank_articles,
    select_articles,
)


class Encoder(Protocol):
    @property
    def fingerprint(self) -> str: ...

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray: ...


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


def vectors_key(encoder_fingerprint: str, texts: Sequence[str]) -> str:
    """sha256 over the encoder (model, revision, precision) and every text."""
    digest = hashlib.sha256(encoder_fingerprint.encode("utf-8"))
    for text in texts:
        digest.update(b"\0" + text.encode("utf-8"))
    return digest.hexdigest()


def document_vectors(
    encoder: Encoder, texts: Sequence[str], cache: Path | None = None
) -> tuple[np.ndarray, bool]:
    """Return normalized vectors for texts and whether they came from the cache file."""
    key = vectors_key(encoder.fingerprint, texts)
    if cache is not None and cache.is_file():
        with np.load(cache) as data:
            if str(data["fingerprint"]) == key:
                return data["vectors"], True
    vectors = normalize_rows(encoder.encode_documents(texts))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        partial = cache.with_name(cache.stem + ".partial.npz")
        np.savez(partial, vectors=vectors, fingerprint=np.array(key))
        partial.replace(cache)
    return vectors, False


class DenseIndex:
    def __init__(
        self,
        articles: Iterable[Mapping[str, Any]],
        encoder: Encoder,
        chunk_tokens: int | None = None,
        exclude: Collection[str] = frozenset(),
        cache: Path | None = None,
    ) -> None:
        articles = list(articles)
        check_exclude(articles, exclude)
        full = chunk_articles(select_articles(articles), chunk_tokens)
        vectors, self.from_cache = document_vectors(encoder, full.texts, cache)
        rows = [i for i, a in enumerate(full.chunk_article) if full.article_ids[a] not in exclude]
        self.encoder = encoder
        self.chunks = full.subset(rows)
        self.article_ids = self.chunks.article_ids
        self.vectors = vectors[rows]

    def __len__(self) -> int:
        return len(self.article_ids)

    def rank(self, query_vector: np.ndarray, k: int | None = None) -> list[Hit]:
        scores = self.vectors @ query_vector
        return rank_articles(dict(enumerate(scores.tolist())), self.chunks)[:k]

    def search_many(self, queries: Sequence[str], k: int | None = None) -> list[list[Hit]]:
        if not queries:
            return []
        vectors = normalize_rows(self.encoder.encode_queries(queries))
        return [self.rank(v, k) for v in vectors]

    def search(self, query: str, k: int | None = None) -> list[Hit]:
        return self.search_many([query], k)[0]
