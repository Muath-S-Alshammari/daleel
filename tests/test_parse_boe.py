import copy
from pathlib import Path

import pytest

from daleel.corpus import fetch, parse_boe
from daleel.corpus.parse_boe import ParseError

FIXTURE = Path(__file__).parent / "fixtures" / "boe_sample.html"
REAL_PAGE = Path(__file__).parents[1] / "data" / "raw" / "boe_labor_law.html"


@pytest.fixture(scope="module")
def records() -> list[dict]:
    return parse_boe.parse_html(FIXTURE.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("الأولى", 1),
        ("الثانية", 2),
        ("العاشرة", 10),
        ("الحادية عشرة", 11),
        ("الثانية عشرة", 12),
        ("العشرون", 20),
        ("الحادية والعشرون", 21),
        ("الثانية والستون", 62),
        ("التاسعة والسبعين", 79),
        ("المائة", 100),
        ("الأولى بعد المائة", 101),
        ("العاشرة بعد المائة", 110),
        ("الحادية عشرة بعد المائة", 111),
        ("التسعون بعد المائة", 190),
        ("المئتان", 200),
        ("الأولى بعد المائتين", 201),
        ("التاسعة والعشرين بعد المائتين", 229),
        ("الأربعون بعد المائتين", 240),
        ("الخامسة والأربعون بعد المائتين", 245),
    ],
)
def test_ordinal_to_int(phrase: str, expected: int) -> None:
    assert parse_boe.ordinal_to_int(phrase) == expected


@pytest.mark.parametrize(
    "phrase",
    [
        "",
        "الحادية",
        "الأولى عشرة",
        "الأولى والعشرون",
        "العشرون والثانية",
        "الحادي عشر",
        "بعد المائة",
        "الثالثة بعد الألف",
        "المادة الأولى",
    ],
)
def test_ordinal_to_int_rejects_unknown(phrase: str) -> None:
    with pytest.raises(ParseError, match="cannot convert ordinal"):
        parse_boe.ordinal_to_int(phrase)


@pytest.mark.parametrize(
    ("heading", "expected"),
    [
        ("المادة الأولى :", (1, False, None)),
        ("المادة الثانية والستون:", (62, False, None)),
        ("( التاسعة والسبعين مكرر )", (79, True, None)),
        ("( التاسعة والعشرين بعد المائتين مكرر )", (229, True, None)),
        (
            "(المادة الحادية والثلاثون بعد المائتين حالياً) (المادة الأربعون بعد المائتين سابقاً) :",
            (240, False, 231),
        ),
    ],
)
def test_parse_heading(heading: str, expected: tuple) -> None:
    assert parse_boe.parse_heading(heading) == expected


def test_fixture_ids_and_kinds(records: list[dict]) -> None:
    assert [(r["article_id"], r["kind"]) for r in records] == [
        ("art-001", "original"),
        ("art-002", "original"),
        ("art-002-bis", "added"),
        ("art-003", "original"),
        ("art-002-added", "added"),
    ]


def test_normal_article_text_and_headings(records: list[dict]) -> None:
    first = records[0]
    assert first["number"] == 1
    assert first["bis"] is False
    assert first["heading"] == "المادة الأولى :"
    assert first["part"] == "الباب الأول: التعريفات والأحكام العامة"
    assert "chapter" not in first
    assert first["original_text"] == "يسمى هذا النظام نظام العمل."
    assert first["amendment_notes"] == []


def test_text_keeps_breaks_and_letters_exactly(records: list[dict]) -> None:
    assert records[1]["original_text"] == (
        "الوزارة: وزارة العمل.\nالعامل: كل شخص طبيعي يعمل مدةً مُحدَّدةً.\nالأجر: الأجر الفعلي."
    )


def test_part_is_carried_to_following_articles(records: list[dict]) -> None:
    assert records[1]["part"] == "الباب الأول: التعريفات والأحكام العامة"


def test_notes_in_page_order_with_decrees(records: list[dict]) -> None:
    notes = records[1]["amendment_notes"]
    assert [(n["decree"], n["decree_date_hijri"]) for n in notes] == [
        ("م/46", "1436-06-05"),
        ("م/44", "1446-02-08"),
    ]
    assert notes[0]["text"].startswith("- تم تعديل هذه المادة")
    assert notes[0]["text"].endswith('"نص جديد يتضمن إلغاء القيد".')


def test_bis_article(records: list[dict]) -> None:
    bis = records[2]
    assert (bis["number"], bis["bis"], bis["kind"]) == (2, True, "added")
    assert bis["original_text"].startswith("- اُضيفت هذه المادة")


def test_renumbered_article_uses_former_number(records: list[dict]) -> None:
    renumbered = records[3]
    assert (renumbered["number"], renumbered["renumbered_to"]) == (3, 1)
    assert renumbered["part"] == "الباب الثاني: تنظيم عمليات التوظيف"
    note = renumbered["amendment_notes"][0]
    assert (note["decree"], note["decree_date_hijri"]) == ("م/24", "1434-05-12")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('تم تعديل هذه المادة لتكون بالنص الآتي: "نص يتضمن إلغاء"', "full_replacement"),
        ("تم إلغاء الباب الرابع عشر بموجب المرسوم الملكي", "repeal"),
        ("تم الغاء هذه المادة بموجب المرسوم الملكي", "repeal"),
        ('وتم إضافة تعريفين إلى هذه المادة وتكون بالنص الآتي: "..."', "addition"),
        ("تم تعديل هذه المادة ونقلها لتكون (الحادية والثلاثين بعد المائتين)", "other"),
    ],
)
def test_note_type(text: str, expected: str) -> None:
    assert parse_boe.note_type(text) == expected


def test_extract_decrees_finds_every_decree() -> None:
    text = (
        "عُدلت الفقرة (4) بموجب المرسوم الملكي رقم (م / 46 ) وتاريخ 5 / 6 / 1436هـ، كما جرى "
        "تعديل آخر بموجب بالمرسوم الملكي رقم (م / 134) وتاريخ 27 / 11 / 1440هـ"
    )
    assert parse_boe.extract_decrees(text) == [("م/46", "1436-06-05"), ("م/134", "1440-11-27")]
    assert parse_boe.extract_decree(text) == ("م/46", "1436-06-05")


def test_structure_passes_on_fixture(records: list[dict]) -> None:
    parse_boe.check_structure(records, expected_count=3)


def test_structure_rejects_missing_article(records: list[dict]) -> None:
    with pytest.raises(ParseError, match=r"missing \[4\]"):
        parse_boe.check_structure(records, expected_count=4)


def test_structure_rejects_duplicate_id(records: list[dict]) -> None:
    with pytest.raises(ParseError, match="duplicate article_id"):
        parse_boe.check_structure([*records, records[0]], expected_count=3)


def test_structure_rejects_non_increasing(records: list[dict]) -> None:
    swapped = [records[3], records[1], records[2], records[0], records[4]]
    with pytest.raises(ParseError, match="not increasing"):
        parse_boe.check_structure(swapped, expected_count=3)


def test_structure_rejects_empty_text(records: list[dict]) -> None:
    broken = copy.deepcopy(records)
    broken[0]["original_text"] = ""
    with pytest.raises(ParseError, match="empty original_text"):
        parse_boe.check_structure(broken, expected_count=3)


def test_structure_rejects_misplaced_bis(records: list[dict]) -> None:
    moved = [records[0], records[1], records[3], records[2], records[4]]
    with pytest.raises(ParseError, match="does not follow its base article"):
        parse_boe.check_structure(moved, expected_count=3)


def test_content_hash_ignores_page_chrome() -> None:
    html = FIXTURE.read_text(encoding="utf-8")
    noisy = html.replace("<body>", '<body><script>window["_csrf_"] = "abc";</script>')
    assert parse_boe.content_sha256(parse_boe.parse_html(html)) == parse_boe.content_sha256(
        parse_boe.parse_html(noisy)
    )


def test_content_hash_changes_with_notes(records: list[dict]) -> None:
    changed = copy.deepcopy(records)
    changed[0]["amendment_notes"].append({"text": "new note"})
    assert parse_boe.content_sha256(changed) != parse_boe.content_sha256(records)


def write_input(data_dir: Path, content: bytes) -> None:
    source = next(s for s in fetch.SOURCES if s.id == parse_boe.BOE_SOURCE_ID)
    (data_dir / "raw").mkdir(parents=True)
    (data_dir / "raw" / source.filename).write_bytes(content)
    entry = fetch.manifest_entry(source, content, "2026-01-01T00:00:00Z")
    fetch.write_manifest([entry], data_dir / "sources.json")


def test_input_must_match_manifest(tmp_path: Path) -> None:
    write_input(tmp_path, FIXTURE.read_bytes())
    path = parse_boe.verified_input(tmp_path)
    path.write_bytes(b"<html>tampered</html>")
    with pytest.raises(ParseError, match="sha256 mismatch"):
        parse_boe.verified_input(tmp_path)


def test_input_requires_manifest(tmp_path: Path) -> None:
    with pytest.raises(ParseError, match="manifest not found"):
        parse_boe.verified_input(tmp_path)


def test_main_writes_jsonl_and_fails_structure_on_fixture(tmp_path: Path) -> None:
    write_input(tmp_path, FIXTURE.read_bytes())
    assert parse_boe.main(["--data-dir", str(tmp_path)]) == 1
    assert not (tmp_path / "interim").exists()


@pytest.mark.skipif(not REAL_PAGE.is_file(), reason="raw BOE page not downloaded")
def test_real_page() -> None:
    records = parse_boe.parse_html(REAL_PAGE.read_text(encoding="utf-8"))
    parse_boe.check_structure(records)
    by_id = {r["article_id"]: r for r in records}
    assert by_id["art-001"]["original_text"] == "يسمى هذا النظام نظام العمل."
    assert by_id["art-079-bis"]["bis"] is True
    assert by_id["art-240"]["renumbered_to"] == 231
    assert all(n["decree"] for r in records for n in r["amendment_notes"])
