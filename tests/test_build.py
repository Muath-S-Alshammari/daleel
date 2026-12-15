import hashlib
import json
from pathlib import Path

import pytest

from daleel.corpus import build
from daleel.corpus.build import BuildError

PART = "الباب الأول: التعريفات والأحكام العامة"
BY = {
    "م/46": "بموجب المرسوم الملكي رقم ( م/ 46) وتاريخ 5 / 6 / 1436 هـ",
    "م/134": "بموجب المرسوم الملكي رقم (م/134) وتاريخ 1440/11/27هـ",
    "م/44": "بموجب المرسوم الملكي رقم (م/44) وتاريخ 1446/2/8هـ",
}
DATES = {"م/46": "1436-06-05", "م/134": "1440-11-27", "م/44": "1446-02-08", "م/1": "1435-01-22"}
NO_RENUMBERING = {"articles": [], "absorbed": []}


def note(text: str, decree: str) -> dict:
    return {"text": text, "decree": decree, "decree_date_hijri": DATES[decree]}


def replacement(decree: str, text: str) -> dict:
    return note(f'تم تعديل هذه المادة {BY[decree]} ؛ لتكون بالنص الآتي :\n"{text}".', decree)


def partial(decree: str) -> dict:
    return note(f'وعدلت الفقرة (1) من هذه المادة {BY[decree]} لتكون بالنص الآتي:\n"فقرة".', decree)


def repeal(decree: str) -> dict:
    return note(f"- أُلغيت هذه المادة وذلك {BY[decree]}.", decree)


def merge() -> dict:
    return note(
        "تم تعديل أحكام المادتين (الأولى) و(الثانية)؛ وإعادة صياغتهما بعد تعديل أحكامهما "
        f'لتكون في مادة واحدة {BY["م/46"]} ؛ بالنص الآتي :\n"المادة الأولى :\nنص مدمج".',
        "م/46",
    )


def move_to_second() -> dict:
    return note(
        f"تم تعديل هذه المادة ونقلها لتكون (الثانية) {BY['م/46']} ؛ بالنص الآتي :\n"
        '"المادة الثانية :\nنص منقول".',
        "م/46",
    )


def original(number: int, notes: list | None = None, text: str = "", part: str = PART) -> dict:
    return {
        "article_id": f"art-{number:03d}",
        "number": number,
        "bis": False,
        "kind": "original",
        "renumbered_to": None,
        "heading": "",
        "part": part,
        "original_text": text or f"نص المادة {number}",
        "amendment_notes": notes or [],
    }


def added_bis_block(number: int, text: str) -> dict:
    return {
        **original(number),
        "article_id": f"art-{number:03d}-bis",
        "bis": True,
        "kind": "added",
        "original_text": f'- اُضيفت هذه المادة {BY["م/44"]}، وتكون بالنص الآتي:\n" {text} "',
    }


def run_build(
    records: list,
    renumbering: dict | None = None,
    overrides: dict | None = None,
    corrections: list | None = None,
):
    return build.build(records, renumbering or NO_RENUMBERING, overrides or {}, corrections or [])


def by_id(result: build.Result) -> dict:
    return {r["article_id"]: r for r in result.records}


def test_whole_replacement() -> None:
    [record] = run_build([original(1, [replacement("م/46", "نص جديد")])]).records
    assert record["text"] == "نص جديد"
    assert (record["status"], record["basis"]) == ("in_force", "auto_replacement")
    assert record["amended_by"] == [{"decree": "م/46", "date_hijri": "1436-06-05"}]


def test_replacements_applied_in_date_order_not_page_order() -> None:
    notes = [replacement("م/44", "نص 1446"), replacement("م/46", "نص 1436")]
    [record] = run_build([original(1, notes)]).records
    assert record["text"] == "نص 1446"
    assert [d["decree"] for d in record["amended_by"]] == ["م/46", "م/44"]


def test_partial_edit_needs_review_and_keeps_last_automatic_text() -> None:
    result = run_build([original(1, [replacement("م/46", "نص 1436"), partial("م/44")])])
    [record] = result.records
    assert (record["status"], record["text"], record["basis"]) == (
        "needs_review",
        "نص 1436",
        "auto_replacement",
    )
    [review] = result.reviews
    assert review.original_text == "نص المادة 1"
    assert review.reasons == ["1446-02-08 م/44: partial edit (mentions فقرة)"]


def test_later_whole_replacement_supersedes_partial_edit() -> None:
    result = run_build([original(1, [partial("م/134"), replacement("م/44", "نص كامل")])])
    assert result.records[0]["status"] == "in_force"
    assert result.reviews == []


def test_override_applied() -> None:
    override = {"text": "  نص بعد المراجعة  ", "decrees": ["م/44"], "reviewer_note": "checked"}
    [record] = run_build([original(1, [partial("م/44")])], overrides={"art-001": override}).records
    assert (record["status"], record["text"], record["basis"]) == (
        "in_force",
        "نص بعد المراجعة",
        "manual_override",
    )


def test_override_must_cover_every_pending_decree() -> None:
    override = {"text": "نص", "decrees": ["م/44"], "reviewer_note": "x"}
    with pytest.raises(BuildError, match=r"does not cover decrees \['م/134'\]"):
        run_build(
            [original(1, [partial("م/134"), partial("م/44")])], overrides={"art-001": override}
        )


def test_override_for_article_without_review_fails() -> None:
    override = {"text": "نص", "decrees": ["م/46"], "reviewer_note": "x"}
    with pytest.raises(BuildError, match="needs no review"):
        run_build([original(1, [replacement("م/46", "نص")])], overrides={"art-001": override})


def test_repeal_of_article() -> None:
    [record] = run_build([original(1, [replacement("م/46", "نص"), repeal("م/44")])]).records
    assert (record["status"], record["text"]) == ("repealed", "")


@pytest.mark.parametrize(
    ("part", "status"),
    [
        ("الباب الرابع عشر: هيئات تسوية الخلافات العمالية", "repealed"),
        ("الباب الرابع: التدريب والتأهيل", "needs_review"),
    ],
)
def test_repeal_of_part_must_name_the_articles_part(part: str, status: str) -> None:
    text = "تم إلغاء الباب الرابع عشر بموجب المرسوم الملكي ( م/1 ) وتاريخ 22 / 1 / 1435 هـ"
    [record] = run_build([original(1, [note(text, "م/1")], part=part)]).records
    assert record["status"] == status


def test_repeal_with_replacement_text_needs_review() -> None:
    text = f'تم إلغاء نص هذه المادة {BY["م/46"]} ؛ وإحلال النص الآتي محله:\n"نص بديل".'
    [record] = run_build([original(1, [note(text, "م/46")])]).records
    assert record["status"] == "needs_review"


def test_added_article_from_its_own_block() -> None:
    entry = {"current_id": "art-001-bis", "original_id": "added", "decree": "م/44"}
    renumbering = {"articles": [{**entry, "source": "art-001-bis"}], "absorbed": []}
    result = run_build([original(1), added_bis_block(1, "نص مضاف")], renumbering)
    assert [r["article_id"] for r in result.records] == ["art-001", "art-001-bis"]
    added = by_id(result)["art-001-bis"]
    assert (added["text"], added["basis"], added["original_id"]) == ("نص مضاف", "added", None)
    assert added["amended_by"] == [{"decree": "م/44", "date_hijri": "1446-02-08"}]


def test_added_article_from_note_on_another_article() -> None:
    text = f'تم إضافة مادة تحمل الرقم (الأولى مكرر) {BY["م/46"]} ؛ بالنص الآتي :\n"نص مضاف".'
    host = original(1, [note(text, "م/46")])
    entry = {"current_id": "art-001-bis", "original_id": "added", "decree": "م/46"}
    renumbering = {"articles": [{**entry, "source": "art-001"}], "absorbed": []}
    records = by_id(run_build([host], renumbering))
    assert records["art-001"]["basis"] == "original"
    assert records["art-001"]["amended_by"] == []
    assert records["art-001-bis"]["text"] == "نص مضاف"


def test_addition_note_missing_from_renumbering_fails() -> None:
    text = f'تم إضافة مادة تحمل الرقم (الأولى مكرر) {BY["م/46"]} ؛ بالنص الآتي :\n"نص مضاف".'
    with pytest.raises(BuildError, match="adding art-001-bis is not in renumbering.json"):
        run_build([original(1, [note(text, "م/46")])])


def renumbering_fixture() -> tuple[list, dict]:
    records = [original(1, [merge()]), original(2, [merge()]), original(3, [move_to_second()])]
    renumbering = {
        "articles": [{"current_id": "art-002", "original_id": "art-003", "decree": "م/46"}],
        "absorbed": [{"original_id": "art-002", "into": ["art-001"], "decree": "م/46"}],
    }
    return records, renumbering


def test_renumbering() -> None:
    records, renumbering = renumbering_fixture()
    result = run_build(records, renumbering)
    assert [r["article_id"] for r in result.records] == ["art-001", "art-002"]
    moved = by_id(result)["art-002"]
    assert (moved["number"], moved["original_id"], moved["text"]) == (2, "art-003", "نص منقول")
    assert moved["basis"] == "auto_replacement"
    assert result.absorbed == ["art-002"]
    [review] = result.reviews
    assert (review.article_id, review.merged_from) == ("art-001", ["art-002"])
    assert review.reasons == ["1436-06-05 م/46: merges several articles"]


def test_move_note_without_mapping_needs_review() -> None:
    [record] = run_build([original(3, [move_to_second()])]).records
    assert (record["article_id"], record["status"]) == ("art-003", "needs_review")


def test_mapping_without_move_note_fails() -> None:
    renumbering = {
        "articles": [{"current_id": "art-002", "original_id": "art-003", "decree": "م/46"}],
        "absorbed": [],
    }
    with pytest.raises(BuildError, match="no note moves it"):
        run_build([original(1), original(3)], renumbering)


def test_duplicate_article_id_fails() -> None:
    records, renumbering = renumbering_fixture()
    with pytest.raises(BuildError, match="duplicate article_id: art-002"):
        run_build(records, {**renumbering, "absorbed": []})


@pytest.mark.parametrize(
    ("renumbering", "missing"),
    [
        (
            {
                "articles": [{"current_id": "art-002", "original_id": "art-009", "decree": "م/46"}],
                "absorbed": [],
            },
            "art-009",
        ),
        (
            {
                "articles": [
                    {
                        "current_id": "art-001-bis",
                        "original_id": "added",
                        "decree": "م/44",
                        "source": "art-001-bis",
                    }
                ],
                "absorbed": [],
            },
            "art-001-bis",
        ),
        (
            {
                "articles": [{"current_id": "art-002", "original_id": "art-003", "decree": "م/46"}],
                "absorbed": [{"original_id": "art-002", "into": ["art-009"], "decree": "م/46"}],
            },
            "art-009",
        ),
    ],
)
def test_renumbering_entry_pointing_to_missing_record_fails(
    renumbering: dict, missing: str
) -> None:
    records, _ = renumbering_fixture()
    with pytest.raises(BuildError, match=f"points to missing record '{missing}'"):
        run_build(records, renumbering)


def corpus_record(status: str, text: str) -> dict:
    return {"article_id": "art-001", "status": status, "basis": "original", "text": text}


@pytest.mark.parametrize("status", ["in_force", "needs_review"])
def test_empty_text_fails(status: str) -> None:
    assert build.check_corpus([corpus_record(status, " ")]) == [
        f"art-001: {status} with empty text"
    ]


def test_repealed_may_have_empty_text() -> None:
    assert build.check_corpus([corpus_record("repealed", "")]) == []


def test_empty_text_fails_the_build() -> None:
    with pytest.raises(BuildError, match="in_force with empty text"):
        run_build([original(1, text=" ")])


def test_empty_quoted_replacement_is_not_applied() -> None:
    [record] = run_build([original(1, [replacement("م/46", " ")])]).records
    assert (record["status"], record["text"]) == ("needs_review", "نص المادة 1")


@pytest.mark.parametrize("phrase", ["تم تعديل", "اُضيفت هذه المادة", "لتكون بالنص الآتي"])
def test_amendment_phrase_in_text_fails(phrase: str) -> None:
    [problem] = build.check_corpus([corpus_record("in_force", f"نص {phrase} نص")])
    assert "amendment-note phrases" in problem


def test_amendment_phrase_in_override_fails_the_build() -> None:
    override = {"text": "تم تعديل هذه المادة", "decrees": ["م/44"], "reviewer_note": "x"}
    with pytest.raises(BuildError, match="amendment-note phrases"):
        run_build([original(1, [partial("م/44")])], overrides={"art-001": override})


def correction(find: str, replace: str, article_id: str = "art-001", **fields: str) -> dict:
    return {
        "article_id": article_id,
        "find": find,
        "replace": replace,
        "category": "spelling",
        "source": "hrsd-labor-law-consolidated",
        "note": "x",
    } | fields


def test_correction_applies_exactly_once() -> None:
    records = [original(1, text="المدير المسؤول عن العمل")]
    [record] = run_build(records, corrections=[correction("المسؤول", "المسئول")]).records
    assert record["text"] == "المدير المسئول عن العمل"
    assert record["basis"] == "original"
    assert record["reference_corrections"] == [
        {"category": "spelling", "source": "hrsd-labor-law-consolidated"}
    ]


def test_uncorrected_record_has_empty_corrections() -> None:
    [record] = run_build([original(1)]).records
    assert record["reference_corrections"] == []


@pytest.mark.parametrize(("text", "count"), [("نص آخر", 0), ("العمل ثم العمل", 2)])
def test_correction_find_must_match_once(text: str, count: int) -> None:
    with pytest.raises(BuildError, match=f"find matches {count} times, expected 1"):
        run_build([original(1, text=text)], corrections=[correction("العمل", "الشغل")])


def test_corrections_apply_after_overrides() -> None:
    override = {"text": "نص بعد المراجعة", "decrees": ["م/44"], "reviewer_note": "x"}
    records = [original(1, [partial("م/44")], text="نص قبل المراجعة")]
    overrides = {"art-001": override}
    [record] = run_build(
        records, overrides=overrides, corrections=[correction("بعد", "عقب")]
    ).records
    assert (record["text"], record["basis"]) == ("نص عقب المراجعة", "manual_override")
    with pytest.raises(BuildError, match="find matches 0 times"):
        run_build(records, overrides=overrides, corrections=[correction("قبل", "عقب")])


def test_corrections_apply_in_order() -> None:
    fixes = [correction("نص المادة", "نص البند"), correction("البند 1", "البند الأول")]
    [record] = run_build([original(1)], corrections=fixes).records
    assert record["text"] == "نص البند الأول"
    assert len(record["reference_corrections"]) == 2


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"category": "editorial"}, "category must be one of"),
        ({"source": "https://example.com/law"}, "source must be one of"),
        ({"article_id": "art-009"}, "unknown article art-009"),
        ({"note": None}, "all fields must be strings"),
    ],
)
def test_invalid_correction_fails(fields: dict, message: str) -> None:
    with pytest.raises(BuildError, match=message):
        run_build([original(1)], corrections=[correction("نص", "متن", **fields)])


def test_gazette_source_accepted() -> None:
    source = "https://www.uqn.gov.sa/details?p=1"
    fix = correction("نص", "متن", category="decree_text", source=source)
    [record] = run_build([original(1)], corrections=[fix]).records
    assert record["reference_corrections"] == [{"category": "decree_text", "source": source}]


def test_correction_on_repealed_article_fails() -> None:
    with pytest.raises(BuildError, match="find matches 0 times"):
        run_build([original(1, [repeal("م/44")])], corrections=[correction("نص", "متن")])


COMMITTED = build.Paths(Path(__file__).parents[1] / "data")


def test_committed_corpus_matches_its_meta() -> None:
    meta = json.loads(COMMITTED.meta.read_text(encoding="utf-8"))
    corpus = COMMITTED.corpus.read_bytes()
    assert meta["labor_law_sha256"] == hashlib.sha256(corpus).hexdigest()
    assert meta["records"] == len(corpus.decode("utf-8").splitlines())


def test_committed_corpus_has_no_article_needing_review() -> None:
    lines = COMMITTED.corpus.read_text(encoding="utf-8").splitlines()
    pending = [r["article_id"] for r in map(json.loads, lines) if r["status"] == "needs_review"]
    assert pending == []


@pytest.mark.skipif(not COMMITTED.interim.is_file(), reason="parsed BOE articles not built")
def test_committed_corpus_is_reproducible() -> None:
    records = build.load_records(COMMITTED.interim)
    result = build.build(
        records,
        json.loads(COMMITTED.renumbering.read_text(encoding="utf-8")),
        json.loads(COMMITTED.overrides.read_text(encoding="utf-8")),
        json.loads(COMMITTED.corrections.read_text(encoding="utf-8")),
    )
    assert build.corpus_bytes(result.records) == COMMITTED.corpus.read_bytes()


def write_amendments(
    data_dir: Path, renumbering: dict, overrides: dict, corrections: list | None = None
) -> build.Paths:
    paths = build.Paths(data_dir)
    paths.renumbering.parent.mkdir(parents=True)
    paths.renumbering.write_text(json.dumps(renumbering, ensure_ascii=False), encoding="utf-8")
    paths.overrides.write_text(json.dumps(overrides), encoding="utf-8")
    paths.corrections.write_text(json.dumps(corrections or [], ensure_ascii=False), "utf-8")
    return paths


def test_strict_fails_while_any_article_needs_review(tmp_path: Path) -> None:
    paths = write_amendments(tmp_path, NO_RENUMBERING, {})
    records = [original(1, [partial("م/44")])]
    assert build.run(paths, records, strict=True) == 1
    assert not paths.corpus.exists()
    queue = paths.review_queue.read_text(encoding="utf-8")
    assert "## art-001" in queue
    assert "نص المادة 1" in queue
    assert "partial edit (mentions فقرة)" in queue


def test_default_build_writes_corpus_and_meta(tmp_path: Path) -> None:
    paths = write_amendments(tmp_path, NO_RENUMBERING, {})
    records = [original(1, [partial("م/44")]), original(2, [replacement("م/46", "نص")])]
    assert build.run(paths, records, strict=False) == 0
    corpus = paths.corpus.read_bytes()
    meta = json.loads(paths.meta.read_text(encoding="utf-8"))
    assert meta["labor_law_sha256"] == hashlib.sha256(corpus).hexdigest()
    assert meta["by_status"] == {"in_force": 1, "repealed": 0, "needs_review": 1}
    assert meta["by_basis"]["auto_replacement"] == 1
    assert meta["needs_review"] == ["art-001"]
    lines = corpus.decode("utf-8").splitlines()
    assert [json.loads(line)["article_id"] for line in lines] == ["art-001", "art-002"]
    assert build.run(paths, records, strict=True) == 1


def test_meta_counts_reference_corrections(tmp_path: Path) -> None:
    fixes = [
        correction("نص المادة", "متن المادة"),
        correction("المادة 2", "المادة الثانية", "art-002"),
    ]
    paths = write_amendments(tmp_path, NO_RENUMBERING, {}, fixes)
    assert build.run(paths, [original(1), original(2)], strict=True) == 0
    meta = json.loads(paths.meta.read_text(encoding="utf-8"))
    assert meta["reference_corrections"] == {
        "applied": 2,
        "articles": 2,
        "by_category": {
            "meaning_typo": 0,
            "missing_words": 0,
            "term_substitution": 0,
            "spelling": 2,
            "decree_text": 0,
        },
        "by_source": {"hrsd-labor-law-consolidated": 2},
    }
    assert (
        meta["reference_corrections_sha256"]
        == hashlib.sha256(paths.corrections.read_bytes()).hexdigest()
    )


def test_bad_correction_blocks_the_build(tmp_path: Path) -> None:
    paths = write_amendments(tmp_path, NO_RENUMBERING, {}, [correction("غائب", "x")])
    assert build.run(paths, [original(1)], strict=False) == 1
    assert not paths.corpus.exists()
