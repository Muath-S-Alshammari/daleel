import json
from pathlib import Path

import pytest

from daleel.eval import perturb
from daleel.text.normalize import normalize

DEV = Path(__file__).parents[1] / "data" / "dev" / "dev_v1.jsonl"
QUESTIONS = [json.loads(line)["question"] for line in DEV.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize(
    ("make", "text", "expected"),
    [
        (perturb.hamza_alef, "إذا تأخر الأجر أقصى مدة", "اذا تاخر الاجر اقصي مدة"),
        (perturb.hamza_alef, "آخر مسألة على العامل", "اخر مسالة علي العامل"),
        (perturb.hamza_alef, "متى استقالة العامل", "متي استقالة العامل"),
        (perturb.hamza_alef, "وقت الجرد استقالة انتقال", "وقت الجرد أستقالة أنتقال"),
        (perturb.ta_marbuta, "مدة الإجازة السنوية؟", "مده الإجازه السنويه؟"),
        (perturb.ta_marbuta, "كم يوم عليه", "كم يوم علية"),
        (perturb.diacritics, "العمل والشركة بالأجر", "الْعمل والشّركة بالْأجر"),
        (perturb.diacritics, "اللائحة الذي واللي الى", "اللّائحة الذي واللي الى"),
    ],
)
def test_variant(make, text: str, expected: str) -> None:
    assert make(text) == expected


@pytest.mark.parametrize(
    ("make", "text"),
    [
        (perturb.hamza_alef, "وقت الجرد السنوي"),
        (perturb.ta_marbuta, "كم يوم"),
        (perturb.diacritics, "كم يوم لي"),
    ],
)
def test_no_variant_when_nothing_changes(make, text: str) -> None:
    assert make(text) is None


def test_variants_return_every_type_in_order() -> None:
    assert perturb.variants("المادة 215") == {
        perturb.HAMZA: None,
        perturb.TA_MARBUTA: "الماده 215",
        perturb.DIACRITICS: "الْمادة 215",
    }


@pytest.mark.parametrize("question", QUESTIONS)
def test_dev_variants_differ_but_normalize_the_same(question: str) -> None:
    for name, variant in perturb.variants(question).items():
        if variant is None:
            continue
        assert variant != question, name
        assert normalize(variant) == normalize(question), name


def test_variants_are_deterministic() -> None:
    assert [perturb.variants(q) for q in QUESTIONS] == [perturb.variants(q) for q in QUESTIONS]
