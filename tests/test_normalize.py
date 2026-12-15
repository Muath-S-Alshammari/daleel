import pytest

from daleel.text.normalize import analyze, normalize, strip_prefix, tokenize


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("العَامِلُ", "العامل"),
        ("مُدَّةٌ", "مده"),
        ("العـــامل", "العامل"),
        ("أجر إجازة آخر ٱلعمل", "اجر اجازه اخر العمل"),
        ("على مستوى", "علي مستوي"),
        ("المادة ١٢٠ و۷۵", "الماده 120 و75"),
        ("ﻻ يجوز", "لا يجوز"),
        ("هٰذا", "هذا"),
        ("العا‌مل‏", "العامل"),
        ("  عقد\n\tالعمل  ", "عقد العمل"),
        ("آخر", "اخر"),
        ("Saudi LABOR", "saudi labor"),
    ],
)
def test_normalize(text: str, expected: str) -> None:
    assert normalize(text) == expected


def test_normalize_keeps_other_hamza_carriers() -> None:
    assert normalize("مسؤول هيئة") == "مسؤول هيئه"


def test_tokenize_splits_on_non_letters_and_digits() -> None:
    assert tokenize("م/134، (مائة) يوما-عملا_x 2024") == [
        "م",
        "134",
        "مائة",
        "يوما",
        "عملا",
        "x",
        "2024",
    ]


def test_tokenize_empty() -> None:
    assert tokenize("") == []
    assert tokenize(" ،.؟ ") == []


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("العامل", "عامل"),
        ("للعامل", "عامل"),
        ("والعامل", "عامل"),
        ("بالاجر", "اجر"),
        ("فالعقد", "عقد"),
        ("كالعامل", "عامل"),
        ("وراتبي", "راتبي"),
        ("بعقد", "عقد"),
        ("السن", "سن"),
        ("الف", "الف"),
        ("الي", "الي"),
        ("وضع", "وضع"),
        ("بين", "بين"),
        ("لكل", "لكل"),
        ("وقت", "وقت"),
        ("والد", "الد"),
        ("و", "و"),
        ("ال", "ال"),
        ("120", "120"),
    ],
)
def test_strip_prefix(token: str, expected: str) -> None:
    assert strip_prefix(token) == expected


def test_strip_prefix_strips_once() -> None:
    assert strip_prefix("وبالعمل") == "بالعمل"


def test_analyze_applies_prefix_stripping_only_when_asked() -> None:
    text = "للعامِلِ الحقُّ في الإجازة"
    assert analyze(text) == ["للعامل", "الحق", "في", "الاجازه"]
    assert analyze(text, strip_prefixes=True) == ["عامل", "حق", "في", "اجازه"]
