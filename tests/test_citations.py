from pathlib import Path

import pytest

from daleel.corpus import build
from daleel.eval import golden
from daleel.generation.citations import is_refusal, label_index, parse_citations
from daleel.generation.prompt import REFUSAL, citation

DATA = Path(__file__).parents[1] / "data"
EASTERN = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def article(aid: str, number: int, bis: bool = False) -> dict:
    return {"article_id": aid, "number": number, "bis": bis}


INDEX = label_index(
    [
        article("art-011", 11),
        article("art-011-bis", 11, bis=True),
        article("art-053", 53),
        article("art-054", 54),
        article("art-079-bis", 79, bis=True),
    ]
)


def cited(text: str) -> list[str]:
    return parse_citations(text, INDEX).article_ids


def test_every_in_force_article_label_round_trips() -> None:
    corpus, _ = golden.load_corpus(build.Paths(DATA))
    index = label_index(corpus.values())
    in_force = [a for a in corpus.values() if a["status"] == "in_force"]
    assert len(in_force) == 211
    assert sum(a["bis"] for a in in_force) == 4
    for a in in_force:
        label = citation(a)
        assert cited_with(index, f"الجواب {label}.") == [a["article_id"]], label
        assert cited_with(index, label.translate(EASTERN)) == [a["article_id"]], label


def cited_with(index: dict[str, str], text: str) -> list[str]:
    return parse_citations(text, index).article_ids


def test_duplicate_labels_are_an_error() -> None:
    with pytest.raises(ValueError, match="art-053"):
        label_index([article("art-053", 53), article("art-053b", 53)])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("المدة مائة وثمانون يوماً [المادة 53].", ["art-053"]),
        ("المدة ١٨٠ يوماً [المادة ٥٣].", ["art-053"]),
        ("حسب المادة [المادة 53].", ["art-053"]),
        ("[المادة 79 مكرر]", ["art-079-bis"]),
        ("[المادة 79مكرر]", ["art-079-bis"]),
        ("[المادة 79 (مكرر)]", ["art-079-bis"]),
        ("[المادة ٧٩ مكرر]", ["art-079-bis"]),
        ("[ المادة  53 ]", ["art-053"]),
        ("[المادة ‏53]", ["art-053"]),
        ("[المادة 11] و[المادة 11 مكرر]", ["art-011", "art-011-bis"]),
        ("[المادة 54] ثم [المادة 53] ثم [المادة 54]", ["art-054", "art-053"]),
        ("وفقاً للمادة [53].", ["art-053"]),
        ("كما جاء في [53]", ["art-053"]),
        ("[٥٣]", ["art-053"]),
        ("[79 مكرر]", ["art-079-bis"]),
        ("[79 (مكرر)]", ["art-079-bis"]),
        ("[53] و[المادة 53]", ["art-053"]),
        ("المادة 53 تنص على ذلك", []),
        (REFUSAL, []),
    ],
)
def test_parse_citations(text: str, expected: list[str]) -> None:
    assert cited(text) == expected


def test_every_in_force_article_bare_number_round_trips() -> None:
    corpus, _ = golden.load_corpus(build.Paths(DATA))
    index = label_index(corpus.values())
    for a in (a for a in corpus.values() if a["status"] == "in_force"):
        bare = citation(a).replace("المادة ", "")
        assert cited_with(index, f"وفقاً للمادة {bare}.") == [a["article_id"]], bare


def test_labels_not_in_the_corpus_are_unknown() -> None:
    result = parse_citations("[المادة 999] [المادة 53 مكرر] [المادة 53] [998]", INDEX)
    assert result.article_ids == ["art-053"]
    assert result.unknown == ["المادة 999", "المادة 53 مكرر", "المادة 998"]
    assert result.unparsed == []


def test_bracketed_text_that_is_not_a_label_is_unparsed() -> None:
    text = "[المادة 53، 54] و[المادة الثالثة والخمسون] و[ملاحظة] و[229 أ] و[7/3] و[٥٣ ب]"
    result = parse_citations(text, INDEX)
    assert result.article_ids == []
    assert result.unparsed == [
        "[المادة 53، 54]",
        "[المادة الثالثة والخمسون]",
        "[229 أ]",
        "[7/3]",
        "[53 ب]",
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (REFUSAL, True),
        (f"\n  {REFUSAL}  \n", True),
        (REFUSAL.replace(" ", "\n  "), True),
        (REFUSAL + ".", True),
        (REFUSAL + " [المادة 53]", True),
        (f"المحكمة تقدر الأجر، و{REFUSAL}.", True),
        ("لم أجد نصاً صريحاً", False),
        ("لم أجد نصًا صريحًا في نظام العمل يجيب عن هذا السؤال", False),
        ("", False),
    ],
)
def test_refusal_is_the_sentence_anywhere_after_whitespace_normalization(
    text: str, expected: bool
) -> None:
    assert is_refusal(text) is expected
