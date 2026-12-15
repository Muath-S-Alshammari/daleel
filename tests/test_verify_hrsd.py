import pytest

from daleel.corpus import verify_hrsd as v


def damage(text: str) -> str:
    """Reproduce the PDF text layer: each word letter-reversed, lam-alef pairs kept in order."""
    return " ".join(v.pdf_reverse(word) for word in text.split())


ARTICLE_1 = "يسمى هذا النظام نظام العمل."
ARTICLE_2 = "على صاحب العمل أن يلتزم بأحكام هذا النظام ولا يجوز الاتفاق على خلافها."
ARTICLE_2_CHANGED = "على صاحب العمل أن يلتزم بأحكام هذا النظام وتحدد اللائحة المعايير الخاصة بذلك."


def test_normalize_folds_presentation_forms_tatweel_and_diacritics():
    assert v.normalize("ﻋﺪﻟﺖ") == "عدلت"
    assert v.normalize("ﷲ") == "الله"
    assert v.normalize("مُدّة العمـــل") == "مدةالعمل"
    assert v.normalize("أإآ ى") == "اااي"
    assert v.normalize("(م/١٢) 3%") == "م123"


def test_pdf_reverse_keeps_lam_alef_order():
    assert v.pdf_reverse("الأولى") == "ىلولأا"
    assert v.pdf_reverse("الثلاثون") == "نوثلاثلا"


def test_parse_reversed_heading():
    heading = v.parse_pdf_heading("ةداملا ةيداحلا ةرشع رركم: 6 ")
    assert heading == v.Heading(11, True, "reversed", "")
    assert heading.article_id == "art-011-bis"


def test_parse_reversed_heading_with_text_on_the_same_line():
    heading = v.parse_pdf_heading(" ةداملا ةسداسلا نوعستلاو دعب ةئاملا: 66 صتخي وشتفم لمعلا")
    assert heading == v.Heading(196, False, "reversed", "صتخي وشتفم لمعلا")


def test_parse_forward_heading():
    heading = v.parse_pdf_heading("المادة الثلاثون بعد المائتين :")
    assert heading == v.Heading(230, False, "forward", "")


def test_parse_heading_with_tatweel_and_presentation_forms():
    assert v.parse_pdf_heading("ةداملا ةـــيناثلا:") == v.Heading(2, False, "reversed", "")
    assert v.parse_pdf_heading("ﺍﻟﻤﺎﺩﺓ ﺍﻟﺨﺎﻣﺴﺔ:") == v.Heading(5, False, "forward", "")


@pytest.mark.parametrize(
    "line",
    [
        "؛ةداملا لمتشت ىلع قوقحلا تابجاولاو",
        "يف ةداملا ) ةعساتلا نيرشعلاو دعب نيتئاملا ( نم اذه ماظنلا .",
        "ىمسي اذه ماظنلا ماظن لمعلا .",
    ],
)
def test_parse_heading_rejects_body_lines(line):
    assert v.parse_pdf_heading(line) is None


def test_is_footnote():
    assert v.is_footnote("22- عدلت هذه المادة بناءً على المرسوم الملكي رقم )م/44( خيراتب")
    assert v.is_footnote(" تيغلأ موسرملاب يكلملا مقر) م/1( خيراتو 22/1/1435ـه .")
    assert v.is_footnote(" 33-ﻋﺪﻟﺖ ﺑﺎﳌﺮﺳﻮم اﳌﻠكى:1 رﻗﻢ )م/46( ﺦﻳرﺎﺗو")
    assert not v.is_footnote("لحي اذه ماظنلا لحم ماظن لمعلا رداصلا موسرملاب يذ مقرلا ) م/21(")


def test_is_repealed_in_pdf():
    assert v.is_repealed_in_pdf(")ةاغــــلم ( ")
    assert v.is_repealed_in_pdf("(ملغاة)")
    assert not v.is_repealed_in_pdf("تعد ملغاة كل عقود العمل التي لا تحدد مدتها")


def test_cosine_identical():
    assert v.char_cosine(ARTICLE_2, ARTICLE_2) == pytest.approx(1.0)
    assert v.length_ratio(ARTICLE_2, ARTICLE_2) == 1.0


def test_cosine_ignores_reversed_words_and_word_order():
    reversed_words = damage(ARTICLE_2)
    assert reversed_words != ARTICLE_2
    assert v.char_cosine(reversed_words, ARTICLE_2) == pytest.approx(1.0)
    assert v.char_delta(reversed_words, ARTICLE_2) == 0
    shuffled = " ".join(reversed(ARTICLE_2.split()))
    assert v.char_cosine(shuffled, ARTICLE_2) == pytest.approx(1.0)


def test_cosine_detects_a_changed_sentence():
    cosine = v.char_cosine(damage(ARTICLE_2_CHANGED), ARTICLE_2)
    ratio = v.length_ratio(damage(ARTICLE_2_CHANGED), ARTICLE_2)
    assert 0.8 < cosine < 0.999
    assert v.is_flagged(cosine, ratio)
    assert not v.is_flagged(v.char_cosine(damage(ARTICLE_2), ARTICLE_2), 1.0)


def test_cosine_of_empty_text_is_zero():
    assert v.char_cosine("", ARTICLE_1) == 0.0


def test_split_articles_drops_footnotes_titles_and_page_numbers():
    pages = [
        "\n".join(["0", "تايوتحملا", damage("الباب الأول") + " 1"]),
        "\n".join(
            [
                " 2 ",
                "لصفلا لولأا",
                "تافيرعتلا",
                damage("المادة الأولى") + ":",
                damage(ARTICLE_1),
                damage("المادة الثانية") + ": 1",
                damage(ARTICLE_2),
                "1- عدلت هذه المادة بناءً على المرسوم الملكي رقم )م/44(",
            ]
        ),
        "\n".join(
            [
                "02 بابلا يناثلا",
                "ميظنت تايلمع فيظوتلا",
            ]
        ),
        "\n".join(
            [
                " 3 ",
                "أولاً: واجبات أصحاب العمل",
                damage("المادة الثالثة") + ":",
                ")ةاغلم(",
            ]
        ),
    ]
    articles = v.split_articles(pages)
    assert [a.article_id for a in articles] == ["art-001", "art-002", "art-003"]
    assert [a.page for a in articles] == [2, 2, 4]
    assert articles[0].text == damage(ARTICLE_1)
    assert articles[1].text == damage(ARTICLE_2)
    assert v.is_repealed_in_pdf(articles[2].text)


def record(article_id: str, number: int, status: str, text: str) -> dict:
    return {
        "article_id": article_id,
        "number": number,
        "bis": False,
        "status": status,
        "text": text,
    }


PAGES = [
    "\n".join(
        [
            damage("المادة الأولى") + ":",
            damage(ARTICLE_1),
            damage("المادة الثانية") + ":",
            damage(ARTICLE_2_CHANGED),
            damage("المادة الثالثة") + ":",
            ")ةاغلم(",
            damage("المادة الرابعة") + ":",
            ")ةاغلم(",
        ]
    )
]
RECORDS = [
    record("art-001", 1, "in_force", ARTICLE_1),
    record("art-002", 2, "in_force", ARTICLE_2),
    record("art-003", 3, "repealed", ""),
    record("art-005", 5, "in_force", ARTICLE_1),
]
REVIEW = {"articles": {"art-002": {"cause": "text_difference", "note": "sentence replaced"}}}


def test_report_structure():
    report = v.make_report(PAGES, RECORDS, REVIEW, {"reference_pdf_sha256": "x"})
    assert set(report) == {
        "sources",
        "threshold",
        "summary",
        "distribution",
        "structure",
        "status_mismatches",
        "pdf_unmatched",
        "corpus_unmatched",
        "flagged",
        "articles",
    }
    assert report["sources"] == {"reference_pdf_sha256": "x"}
    summary = report["summary"]
    assert summary["pdf_articles"] == 4
    assert summary["matched"] == 3
    assert summary["scored"] == 2
    assert summary["identical"] == 1
    assert summary["flagged"] == 1
    assert summary["flagged_by_cause"]["text_difference"] == 1
    assert summary["stale_reviews"] == []
    assert report["pdf_unmatched"] == [
        {"article_id": "art-004", "pdf_page": 1, "pdf_status": "repealed"}
    ]
    assert report["corpus_unmatched"] == ["art-005"]
    assert report["status_mismatches"] == []
    assert [f["article_id"] for f in report["flagged"]] == ["art-002"]
    assert report["flagged"][0]["cause"] == "text_difference"
    rows = {r["article_id"]: r for r in report["articles"]}
    assert rows["art-001"]["cosine"] == 1.0 and rows["art-001"]["flagged"] is False
    assert rows["art-003"]["pdf_status"] == "repealed" and "cosine" not in rows["art-003"]
    assert report["distribution"]["cosine"]["max"] == 1.0


def test_report_marks_unreviewed_and_stale_and_status_mismatch():
    records = [*RECORDS[:2], record("art-003", 3, "in_force", ARTICLE_1)]
    review = {"articles": {"art-001": {"cause": "alignment", "note": ""}}}
    report = v.make_report(PAGES, records, review, {})
    assert report["flagged"][0]["cause"] == v.UNREVIEWED
    assert report["summary"]["stale_reviews"] == ["art-001"]
    assert report["status_mismatches"] == [
        {"article_id": "art-003", "corpus_status": "in_force", "pdf_status": "repealed"}
    ]


@pytest.mark.parametrize(
    "review",
    [
        {},
        {"articles": {"art-001": {"cause": "typo", "note": ""}}},
        {"articles": {"art-001": {"cause": "alignment"}}},
    ],
)
def test_check_review_rejects_bad_entries(review):
    with pytest.raises(v.VerifyError):
        v.check_review(review)
