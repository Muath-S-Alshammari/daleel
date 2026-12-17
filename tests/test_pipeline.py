import subprocess
import sys
from collections.abc import Sequence

import pytest
from fake_encoder import FakeEncoder

from daleel.generation.citations import label_index
from daleel.generation.llm import Generation
from daleel.generation.pipeline import (
    answer,
    build_index,
    fit_context,
    retrieve,
    selected_retriever,
)
from daleel.generation.prompt import Message, build_messages
from daleel.retrieval.chunks import CHUNK_TOKENS


class FakeGenerator:
    """One token per whitespace-separated word of the message contents; a canned reply."""

    def __init__(self, reply: str, context_window: int = 10_000, max_new_tokens: int = 20) -> None:
        self.reply = reply
        self.context_window = context_window
        self.max_new_tokens = max_new_tokens
        self.seen: list[Sequence[Message]] = []

    def count_tokens(self, messages: Sequence[Message]) -> int:
        return sum(len(m["content"].split()) for m in messages)

    def generate(self, messages: Sequence[Message]) -> Generation:
        self.seen.append(messages)
        return Generation(
            text=self.reply,
            prompt_tokens=self.count_tokens(messages),
            new_tokens=len(self.reply.split()),
            hit_max_tokens=False,
            seconds=0.0,
        )


def article(aid: str, number: int, text: str, bis: bool = False) -> dict:
    return {"article_id": aid, "number": number, "bis": bis, "status": "in_force", "text": text}


ARTICLES = [
    article("art-053", 53, "مدة التجربة لا تزيد على مائة وثمانين يوماً"),
    article("art-079-bis", 79, "يعد طلب الاستقالة مقبولاً إذا مضى على تقديمه ثلاثون يوماً", True),
    article("art-054", 54, "لا يجوز وضع العامل تحت التجربة أكثر من مرة"),
    article("art-011", 11, "إذا عهد صاحب العمل لأي شخص بعمل من أعماله الأصلية"),
]
QUESTION = "ما مدة التجربة؟"
LABELS = label_index(ARTICLES)


def ids(articles) -> list[str]:
    return [a["article_id"] for a in articles]


def window_for(n: int, generator: FakeGenerator) -> int:
    """Smallest context window that fits the first n articles."""
    return generator.count_tokens(build_messages(QUESTION, ARTICLES[:n])) + generator.max_new_tokens


def test_everything_fits_when_the_window_is_large() -> None:
    kept, dropped = fit_context(QUESTION, ARTICLES, FakeGenerator(""))
    assert (ids(kept), dropped) == (ids(ARTICLES), [])


def test_budget_drops_lowest_ranked_articles_first() -> None:
    generator = FakeGenerator("")
    generator.context_window = window_for(2, generator)
    kept, dropped = fit_context(QUESTION, ARTICLES, generator)
    assert ids(kept) == ["art-053", "art-079-bis"]
    assert ids(dropped) == ["art-054", "art-011"]

    generator.context_window -= 1
    kept, dropped = fit_context(QUESTION, ARTICLES, generator)
    assert ids(kept) == ["art-053"]
    assert ids(dropped) == ["art-079-bis", "art-054", "art-011"]


def test_budget_can_drop_every_article() -> None:
    generator = FakeGenerator("")
    generator.context_window = window_for(0, generator)
    kept, dropped = fit_context(QUESTION, ARTICLES, generator)
    assert (kept, ids(dropped)) == ([], ids(ARTICLES))


def test_question_alone_too_long_is_an_error() -> None:
    generator = FakeGenerator("")
    generator.context_window = window_for(0, generator) - 1
    with pytest.raises(ValueError, match="question alone"):
        fit_context(QUESTION, ARTICLES, generator)


def test_answer_generates_from_kept_articles_and_maps_citations() -> None:
    generator = FakeGenerator("المدة ١٨٠ يوماً حسب المادة [المادة ٥٣]، والاستقالة [المادة 79 مكرر].")
    generator.context_window = window_for(3, generator)
    record = answer(QUESTION, ARTICLES, generator, LABELS)
    assert generator.seen == [build_messages(QUESTION, ARTICLES[:3])]
    assert record["context"] == ["art-053", "art-079-bis", "art-054"]
    assert record["dropped"] == ["art-011"]
    assert record["cited"] == ["art-053", "art-079-bis"]
    assert record["unknown_citations"] == []
    assert record["refusal"] is False


def test_answer_detects_refusal() -> None:
    generator = FakeGenerator(" لم أجد نصاً صريحاً في نظام العمل  يجيب عن هذا السؤال\n")
    record = answer(QUESTION, ARTICLES, generator, LABELS)
    assert record["refusal"] is True
    assert record["cited"] == []


def test_selected_retriever_is_chunked_me5() -> None:
    spec, chunk_tokens = selected_retriever()
    assert (spec.name, chunk_tokens) == ("me5-large-instruct", CHUNK_TOKENS)


def test_retrieve_returns_unique_parent_articles_in_rank_order_with_exclude() -> None:
    long_text = "\n".join(["salary notice"] * CHUNK_TOKENS)
    corpus = [
        {"article_id": "art-001", "status": "in_force", "text": long_text},
        {"article_id": "art-002", "status": "in_force", "text": "annual leave\nsalary"},
        {"article_id": "art-003", "status": "in_force", "text": "leave"},
        {"article_id": "art-004", "status": "repealed", "text": "salary salary"},
    ]
    index = build_index(corpus, FakeEncoder())
    assert len(index.chunks.texts) > len(index)
    full = retrieve(index, ["salary leave"], k=5)[0]
    assert [h.article_id for h in full] == ["art-002", "art-003", "art-001"]
    ablated = retrieve(build_index(corpus, FakeEncoder(), exclude={"art-002"}), ["salary leave"])
    assert [h.article_id for h in ablated[0]] == ["art-003", "art-001"]
    top1 = retrieve(build_index(corpus, FakeEncoder()), ["salary leave"], k=1)[0]
    assert [h.article_id for h in top1] == ["art-002"]


def test_generation_modules_do_not_import_torch() -> None:
    code = (
        "import sys; import daleel.generation.prompt, daleel.generation.citations, "
        "daleel.generation.llm, daleel.generation.pipeline, daleel.generation.run; "
        "print('torch' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"
