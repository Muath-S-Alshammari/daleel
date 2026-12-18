from fractions import Fraction
from pathlib import Path

import pytest

from daleel.corpus import build
from daleel.eval import golden
from daleel.text.numbers import Quantity, quantities

DATA = Path(__file__).parents[1] / "data"


def values(text: str) -> list[str]:
    return [str(q) for q in quantities(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("خلال 15 يومًا", ["15"]),
        ("خلال ١٥ يومًا", ["15"]),
        ("خلال ۱۵ يومًا", ["15"]),
        ("سبعة أيام", ["7"]),
        ("سبعة أيام على الأكثر", ["7"]),
        ("(ثلاثين) يوماً", ["30"]),
        ("خمسة عشر يومًا", ["15"]),
        ("اثنتي عشرة ساعة", ["12"]),
        ("إحدى عشرة ساعة", ["11"]),
        ("ثماني عشرة سنة", ["18"]),
        ("مائة وثمانون يومًا", ["180"]),
        ("مائة وثمانين يومًا", ["180"]),
        ("اثنتين وسبعين ساعة", ["72"]),
        ("ثمانيًا وأربعين ساعة", ["48"]),
        ("ستًّا وثلاثين ساعة", ["36"]),
        ("مائة وخمسة وعشرون", ["125"]),
        ("ثلاثمائة ريال", ["300"]),
        ("ثلاث مائة ريال", ["300"]),
        ("المائتين ريال", ["200"]),
        ("ثلاثة آلاف وخمسمائة ريال", ["3500"]),
        ("مائة ألف ريال", ["100000"]),
        ("عشرة آلاف", ["10000"]),
        ("100 ألف ريال", ["100000"]),
        ("(200,000) ريال", ["200000"]),
        ("مدة ١٫٥ ساعة", ["1.5"]),
        ("عشر سنوات", ["10"]),
        ("الأيام الخمسة", ["5"]),
        ("بخمسة أيام", ["5"]),
        ("يوم واحد", ["1"]),
    ],
)
def test_cardinals(text: str, expected: list[str]) -> None:
    assert values(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("50% من الأجر", ["50%"]),
        ("(50%) من أجره", ["50%"]),
        ("٥٠٪ من الأجر", ["50%"]),
        ("خمسين في المائة من الأجر", ["50%"]),
        ("خمسين بالمائة", ["50%"]),
        ("50 يومًا", ["50"]),
    ],
)
def test_percentages(text: str, expected: list[str]) -> None:
    assert values(text) == expected


def test_percent_and_plain_values_differ() -> None:
    assert Quantity(Fraction(50), percent=True) != Quantity(Fraction(50))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("خمسة وسبعة", ["5", "7"]),
        ("ثلاثين يومًا وخمسة أيام", ["30", "5"]),
        ("بين 13- 15 سنة", ["13", "15"]),
        ("خمسة (5) أيام", ["5", "5"]),
    ],
)
def test_separate_numbers_stay_separate(text: str, expected: list[str]) -> None:
    assert values(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "وفقاً للمادة [المادة 16].",
        "كما ورد في [16] و[المادة 79 مكرر] و[٢٥]",
        "وفقاً للمادة 16 من النظام",
        "المادة (الثالثة والسبعين) من هذا النظام",
        "المادة الحادية عشرة",
        "المادة (التاسعة والعشرين بعد المائتين) منه",
        "المادتين الثامنة والتسعين والأولى بعد المائة",
        "الفقرة (1) من المادة (الثلاثين)",
        "الفقرتين الفرعيتين (أ) و(ب) من الفقرة (1)",
        "في اليوم الحادي والعشرين",
        "الأسبوع الأول من تشغيله",
        "أحد العمال",
        "يوم الأحد",
    ],
)
def test_references_ordinals_and_labels_are_not_quantities(text: str) -> None:
    assert values(text) == []


def test_reference_stops_at_punctuation() -> None:
    assert values("وفقاً للمادة 16، خلال سبعة أيام") == ["7"]


def test_list_markers_are_not_quantities() -> None:
    text = "في الحالات الآتية:\n1 - استرداد القروض بما لا يزيد على 10% من أجره.\n٢- الغرامات"
    assert values(text) == ["10%"]
    assert values("3 - تنفيذ الآتي:\n3 /1- تسجيل طالبي العمل.\n3 /2 - الحصول على") == []


def test_every_in_force_article_parses() -> None:
    corpus, _ = golden.load_corpus(build.Paths(DATA))
    found = {
        a["article_id"]: quantities(a["text"]) for a in corpus.values() if a["status"] == "in_force"
    }
    assert Quantity(Fraction(180)) in found["art-068"]
    assert Quantity(Fraction(50), percent=True) in found["art-097"]
    assert Quantity(Fraction(72)) in found["art-179"]
    assert Quantity(Fraction(12)) in found["art-163"]
    assert Quantity(Fraction(30)) in found["art-072"]
