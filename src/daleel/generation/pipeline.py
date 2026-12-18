"""Retrieve, fit the context to the model, generate and parse citations for one question.

Retrieval uses the config selected for generation in daleel.eval.compare. Chunk scores are
max-pooled per article there, so a top-k list is k unique parent articles in rank order. If the
prompt plus the generation budget exceeds the model context, the lowest-ranked articles are
dropped one at a time and reported.
"""

from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from daleel.eval.compare import CHUNK_OPTIONS, GENERATION_K, SELECTED, dense_name
from daleel.generation.citations import is_refusal, parse_citations
from daleel.generation.llm import Generation
from daleel.generation.prompt import Message, build_messages
from daleel.retrieval.chunks import Hit
from daleel.retrieval.dense import DenseIndex, Encoder
from daleel.retrieval.encoders import MODELS, ModelSpec

Article = Mapping[str, Any]


class Generator(Protocol):
    context_window: int
    max_new_tokens: int

    def count_tokens(self, messages: Sequence[Message]) -> int: ...

    def generate(self, messages: Sequence[Message]) -> Generation: ...


def selected_retriever(name: str = SELECTED) -> tuple[ModelSpec, int | None]:
    for spec in MODELS:
        for chunk_tokens in CHUNK_OPTIONS:
            if dense_name(spec, chunk_tokens) == name:
                return spec, chunk_tokens
    raise ValueError(f"no dense config named {name}")


def build_index(
    articles: Iterable[Article],
    encoder: Encoder,
    exclude: Collection[str] = frozenset(),
    cache: Path | None = None,
) -> DenseIndex:
    _, chunk_tokens = selected_retriever()
    return DenseIndex(articles, encoder, chunk_tokens, exclude=exclude, cache=cache)


def retrieve(
    index: DenseIndex, questions: Sequence[str], k: int | None = GENERATION_K
) -> list[list[Hit]]:
    return index.search_many(questions, k)


def fit_context(
    question: str, articles: Sequence[Article], generator: Generator
) -> tuple[list[Article], list[Article]]:
    """Kept and dropped articles, each in rank order."""
    kept = list(articles)
    dropped: list[Article] = []
    while (
        generator.count_tokens(build_messages(question, kept)) + generator.max_new_tokens
        > generator.context_window
    ):
        if not kept:
            raise ValueError("the question alone does not fit the model context")
        dropped.insert(0, kept.pop())
    return kept, dropped


def answer(
    question: str,
    articles: Sequence[Article],
    generator: Generator,
    labels: Mapping[str, str],
) -> dict[str, Any]:
    kept, dropped = fit_context(question, articles, generator)
    generation = generator.generate(build_messages(question, kept))
    citations = parse_citations(generation.text, labels)
    return {
        "context": [a["article_id"] for a in kept],
        "dropped": [a["article_id"] for a in dropped],
        "prompt_tokens": generation.prompt_tokens,
        "new_tokens": generation.new_tokens,
        "hit_max_tokens": generation.hit_max_tokens,
        "seconds": generation.seconds,
        "output": generation.text,
        "refusal": is_refusal(generation.text),
        "cited": citations.article_ids,
        "unknown_citations": citations.unknown,
        "unparsed_citations": citations.unparsed,
    }
