import math
import re
from collections.abc import Sequence

import pytest

from daleel.generation import verify
from daleel.generation.prompt import Message

TOKEN = re.compile(r" ?\S+|\s")


class FakeModel:
    """Word tokens that keep their leading space; next-token log probabilities from a table."""

    context_window = 4096

    def __init__(self, probs: dict[str, float], tail: str = "ASSISTANT:\n") -> None:
        self.vocab: dict[str, int] = {}
        self.tail = tail
        self.probs = probs
        self.calls: list[tuple[list[int], list[int]]] = []

    def render(self, messages: Sequence[Message]) -> str:
        return "".join(f"{m['role']}: {m['content']}\n" for m in messages) + self.tail

    def encode_text(self, text: str) -> list[int]:
        return [self.vocab.setdefault(t, len(self.vocab)) for t in TOKEN.findall(text)]

    def next_token_logprobs(self, ids: Sequence[int], token_ids: Sequence[int]) -> list[float]:
        self.calls.append((list(ids), list(token_ids)))
        words = {i: w for w, i in self.vocab.items()}
        return [math.log(self.probs.get(words[i], 0.0) or 1e-300) for i in token_ids]


ARTICLES = [
    {"article_id": "art-098", "number": 98, "bis": False, "text": "ساعات العمل ثماني ساعات."},
    {"article_id": "art-011-bis", "number": 11, "bis": True, "text": "نص المكرر."},
]


def test_prompt_holds_every_cited_article_in_full_then_the_question() -> None:
    messages = verify.build_messages("كم ساعات العمل؟", ARTICLES)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == verify.SYSTEM
    assert messages[1]["content"] == (
        "المواد:\n\n[المادة 98]\nساعات العمل ثماني ساعات.\n\n[المادة 11 مكرر]\nنص المكرر.\n\n"
        f"السؤال: كم ساعات العمل؟\n\n{verify.INSTRUCTION}"
    )
    assert verify.YES in verify.INSTRUCTION and verify.NO in verify.INSTRUCTION


def test_answer_ids_cover_both_spellings() -> None:
    model = FakeModel({})
    prompt = model.render(verify.build_messages("", []))
    yes = verify.answer_token_ids(model, prompt, verify.YES)
    no = verify.answer_token_ids(model, prompt, verify.NO)
    assert [model.vocab[w] for w in ("نعم", " نعم")] == list(yes)
    assert [model.vocab[w] for w in ("لا", " لا")] == list(no)
    assert not set(yes) & set(no)


def test_answer_ids_require_the_word_to_start_a_new_token() -> None:
    model = FakeModel({}, tail="ASSISTANT:")
    with pytest.raises(ValueError, match="does not extend"):
        verify.answer_token_ids(model, model.render([]), verify.YES)


def test_yes_score_normalizes_over_the_two_words() -> None:
    score, mass = verify.yes_score([math.log(0.6)], [math.log(0.2)])
    assert score == pytest.approx(0.75) and mass == pytest.approx(0.8)
    score, mass = verify.yes_score([math.log(0.3), math.log(0.3)], [math.log(0.2)])
    assert score == pytest.approx(0.75) and mass == pytest.approx(0.8)
    assert verify.yes_score([-1.0], [-1.0])[0] == pytest.approx(0.5)


def test_yes_score_handles_extremes() -> None:
    assert verify.yes_score([-2000.0], [0.0]) == (0.0, pytest.approx(1.0))
    assert verify.yes_score([0.0], [-2000.0])[0] == pytest.approx(1.0)
    assert verify.yes_score([-math.inf], [-math.inf]) == (0.5, 0.0)


def test_verify_reads_one_next_token_distribution_on_the_full_prompt() -> None:
    model = FakeModel({"نعم": 0.5, " نعم": 0.1, "لا": 0.1, " لا": 0.1})
    verifier = verify.Verifier(model)
    result = verifier.verify("كم ساعات العمل؟", ARTICLES)
    assert result.score == pytest.approx(0.75)
    assert result.mass == pytest.approx(0.8)
    expected = model.encode_text(model.render(verify.build_messages("كم ساعات العمل؟", ARTICLES)))
    assert len(model.calls) == 1
    assert model.calls[0] == (expected, [*verifier.yes_ids, *verifier.no_ids])
    assert result.prompt_tokens == len(expected)
    assert result.seconds >= 0
