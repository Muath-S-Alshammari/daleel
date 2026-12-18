import pytest

from daleel.generation import gate
from daleel.generation.citations import label_index
from daleel.generation.prompt import REFUSAL


def article(aid: str, number: int, text: str) -> dict:
    return {"article_id": aid, "number": number, "bis": False, "text": text, "status": "in_force"}


CORPUS = {
    a["article_id"]: a
    for a in (
        article("art-016", 16, "على صاحب العمل أن يبلغ مكتب العمل خلال سبعة أيام."),
        article("art-091", 91, "يرد ما اقتطع خلال سبعة أيام، ويكون التظلم خلال خمسة عشر يوم عمل."),
        article("art-097", 97, "يستمر صاحب العمل في دفع 50% من الأجر."),
    )
}
LABELS = label_index(CORPUS.values())
CONTEXT = ["art-016", "art-091"]


def verdict(output: str, context: list[str] = CONTEXT) -> gate.Verdict:
    return gate.check(output, context, CORPUS, LABELS)


def test_grounded_answer_passes() -> None:
    v = verdict("يبلغ صاحب العمل مكتب العمل خلال ٧ أيام [المادة 16].")
    assert v.answered and v.reason is None
    assert v.cited == ["art-016"]
    assert v.final.startswith("يبلغ")


@pytest.mark.parametrize(
    ("output", "reason"),
    [
        ("يبلغ خلال سبعة أيام.", gate.NO_CITATION),
        ("يبلغ خلال سبعة أيام [المادة 999].", gate.NO_CITATION),
        ("يبلغ خلال سبعة أيام [المادة 16] [229 أ].", gate.UNPARSED_OR_UNKNOWN),
        ("يبلغ خلال سبعة أيام [المادة 16] [المادة 999].", gate.UNPARSED_OR_UNKNOWN),
        ("يدفع 50% من الأجر [المادة 97].", gate.OUTSIDE_CONTEXT),
        ("يبلغ خلال خمسة عشر يومًا [المادة 16].", gate.NUMBER_NOT_GROUNDED),
        ("يبلغ خلال 7 أيام، ويدفع 50% [المادة 16].", gate.NUMBER_NOT_GROUNDED),
    ],
)
def test_first_failing_check_refuses(output: str, reason: str) -> None:
    v = verdict(output)
    assert not v.answered
    assert v.reason == reason
    assert v.final == REFUSAL


GROUNDED = "يبلغ صاحب العمل مكتب العمل خلال ٧ أيام [المادة 16]."


def test_low_verify_refuses_an_answer_that_passed_g1_to_g5() -> None:
    passed = verdict(GROUNDED)
    v = gate.verify_gate(passed, 0.79)
    assert (v.reason, v.final, v.answered) == (gate.LOW_VERIFY, REFUSAL, False)
    assert (v.cited, v.support) == (passed.cited, passed.support)


@pytest.mark.parametrize("score", [gate.MIN_VERIFY, 0.94, None])
def test_verify_at_or_above_the_threshold_or_missing_keeps_the_answer(score: float | None) -> None:
    passed = verdict(GROUNDED)
    assert gate.verify_gate(passed, score) == passed


@pytest.mark.parametrize(
    "output", ["يبلغ خلال سبعة أيام.", f"لا يوجد. {REFUSAL}", "يبلغ خلال 15 يوما [المادة 16]."]
)
def test_verify_never_overrides_an_earlier_refusal(output: str) -> None:
    refused = verdict(output)
    assert gate.verify_gate(refused, 0.0) == refused


def test_min_verify_is_the_dev_tuned_value() -> None:
    assert gate.MIN_VERIFY == 0.80
    assert "G6 low_verify refuses verify_score < 0.8" in gate.THRESHOLD_NOTE


def test_checks_run_in_order() -> None:
    v = verdict("يدفع خمسة عشر يومًا [المادة 97] [7/3]")
    assert v.reason == gate.UNPARSED_OR_UNKNOWN
    assert v.outside == ["art-097"]
    assert v.ungrounded == ["15"]


def test_number_in_another_context_article_is_not_grounded() -> None:
    v = verdict("التظلم خلال خمسة عشر يوم عمل [المادة 16].")
    assert v.reason == gate.NUMBER_NOT_GROUNDED
    assert verdict("التظلم خلال خمسة عشر يوم عمل [91].").answered


def test_low_support_refuses() -> None:
    v = verdict("تقدر المحكمة التعويض بحسب جسامة الضرر [المادة 16].")
    assert v.reason == gate.LOW_SUPPORT
    assert v.support is not None and v.support < gate.MIN_SUPPORT
    assert v.final == REFUSAL


def test_answer_with_no_content_tokens_is_low_support() -> None:
    v = verdict("وفقاً للمادة [المادة 16].")
    assert v.support is None
    assert v.reason == gate.LOW_SUPPORT


def test_partial_support_above_the_threshold_passes() -> None:
    v = verdict("صاحب العمل يبلغ المحكمة قبل التاريخ المحدد [المادة 16].")
    assert v.support == pytest.approx(3 / 7)
    assert v.answered


def test_number_check_runs_before_support() -> None:
    v = verdict("تقدر المحكمة التعويض بخمسة عشر ضعفا [المادة 16].")
    assert v.reason == gate.NUMBER_NOT_GROUNDED
    assert v.support is not None and v.support < gate.MIN_SUPPORT


def test_refusal_anywhere_is_a_model_refusal() -> None:
    v = verdict(f"المحكمة تقدر الأجر [المادة 16]، و{REFUSAL}.")
    assert v.model_refused and not v.answered
    assert v.reason == gate.MODEL_REFUSAL
    assert v.final == REFUSAL
    assert v.support is None


def test_support_is_share_of_content_tokens_in_cited_text() -> None:
    assert gate.support("صاحب العمل يبلغ [المادة 16]", [CORPUS["art-016"]["text"]]) == 1.0
    assert gate.support("صاحب العمل يدفع", [CORPUS["art-016"]["text"]]) == pytest.approx(2 / 3)
    assert gate.support("يدفع", []) == 0.0
    assert gate.support("وفقاً للمادة [16]", []) is None


def test_stopwords_and_labels_are_not_content() -> None:
    assert gate.content_tokens("وذلك وفقاً للمادة [المادة 16] من النظام") == []
