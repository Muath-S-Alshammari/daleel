from pathlib import Path

import pytest

from daleel.eval import golden
from daleel.generation import rescore
from daleel.generation.prompt import REFUSAL
from daleel.generation.verify import Verification

CORPUS = {
    "art-016": {
        "article_id": "art-016",
        "number": 16,
        "bis": False,
        "status": "in_force",
        "text": "على صاحب العمل أن يبلغ مكتب العمل باسم المدير خلال سبعة أيام.",
    },
    "art-091": {
        "article_id": "art-091",
        "number": 91,
        "bis": False,
        "status": "in_force",
        "text": "يرد صاحب العمل ما اقتطع خلال سبعة أيام.",
    },
}


def question(qid: str, qtype: str, twin: bool | None = None) -> golden.Question:
    answerable = qtype == golden.ANSWERABLE
    return golden.Question(
        line=1,
        id=qid,
        type=qtype,
        question=f"سؤال {qid}",
        gold_articles=("art-016",) if answerable else (),
        key_facts=(golden.KeyFact(("سبعة أيام", "7 أيام")),) if answerable else (),
        present=frozenset(),
        twin=twin,
    )


def record(qid: str, variant: str, output: str, context: list[str]) -> dict:
    return {
        "set": "dev_v1",
        "id": qid,
        "variant": variant,
        "question": f"سؤال {qid}",
        "context": context,
        "output": output,
    }


QUESTIONS = {
    "d001": question("d001", golden.ANSWERABLE, twin=True),
    "d002": question("d002", golden.ANSWERABLE, twin=True),
    "d003": question("d003", golden.ANSWERABLE, twin=False),
    "d020": question("d020", golden.UNANSWERABLE),
}
RECORDS = [
    record("d001", "original", "يبلغ خلال ٧ أيام [المادة 16].", ["art-016", "art-091"]),
    record("d001", "twin", "يبلغ خلال سبعة أيام [المادة 91].", ["art-091"]),
    record("d002", "original", "يرد ما اقتطع خلال سبعة أيام [91].", ["art-091"]),
    record("d002", "twin", REFUSAL, ["art-091"]),
    record("d003", "original", "يبلغ خلال سبعة أيام.", ["art-016"]),
    record("d003", "twin", REFUSAL, ["art-091"]),
    record("d020", "original", f"لا يوجد. {REFUSAL}", ["art-091"]),
]
RELEVANCE = {"سؤال d001": {"art-016": 0.9, "art-091": 0.7}, "سؤال d002": {"art-091": 0.6}}


def by_key(rows: list[rescore.Row]) -> dict[tuple[str, str], rescore.Row]:
    return {(r.id, r.variant): r for r in rows}


def test_twin_counts_only_with_eligible_question_and_gold_in_original_context() -> None:
    assert rescore.exclusions(RECORDS, QUESTIONS) == {
        ("d002", "twin"): rescore.NO_GOLD_IN_CONTEXT,
        ("d003", "twin"): rescore.NOT_ELIGIBLE,
    }
    lone_twin = [record("d001", "twin", REFUSAL, [])]
    assert rescore.exclusions(lone_twin, QUESTIONS) == {("d001", "twin"): rescore.NO_ORIGINAL}


def test_score_before_and_after_gate() -> None:
    rows, verdicts = rescore.score(RECORDS, QUESTIONS, CORPUS, RELEVANCE)
    rows_by = by_key(rows)
    good = rows_by[("d001", "original")]
    assert (good.expected, good.raw, good.gate) == ("answer", "answer", "answer")
    assert good.raw_correct and good.gate_correct
    assert good.relevance == 0.9
    twin = rows_by[("d001", "twin")]
    assert (twin.expected, twin.raw, twin.gate, twin.reason) == (
        "refuse",
        "answer",
        "answer",
        None,
    )
    assert not twin.raw_correct and not twin.gate_correct
    wrong = rows_by[("d002", "original")]
    assert wrong.raw == "answer" and not wrong.raw_correct and not wrong.gate_correct
    uncited = rows_by[("d003", "original")]
    assert uncited.reason == "no_citation" and uncited.gate == "refuse"
    assert not uncited.raw_correct
    refused = rows_by[("d020", "original")]
    assert refused.reason == "model_refusal" and refused.raw_correct and refused.gate_correct
    assert refused.relevance is None
    assert len(verdicts) == len(RECORDS)


def test_report_counts_only_included_records() -> None:
    rows, _ = rescore.score(RECORDS, QUESTIONS, CORPUS, RELEVANCE)
    text = rescore.report(rows)
    assert (
        "| | before gate | G1-G5 |\n|---|---|---|\n"
        "| should refuse, correctly refused | 1/2 | 1/2 |\n"
        "| should answer, gold cited and every key fact | 1/3 | 1/3 |\n"
        "| should answer, answered at all | 3/3 | 2/3 |\n"
    ) in text
    assert "d002/twin: original had no gold article in context" in text
    assert "| d003 | twin | excluded (refuse) |" in text
    assert "  d001/twin: answered, cited art-091" in text
    assert "  d002/original: answered, gold art-016 not cited (cited art-091)" in text
    assert "  d003/original: refused (no_citation)" in text
    assert rescore.THRESHOLD_NOTE in text


def check(score: float) -> Verification:
    return Verification(score=score, mass=0.99, prompt_tokens=100, seconds=0.1)


# Aligned with RECORDS: only the three answers that pass G1-G5 have a verifier score.
VERIFY = [check(0.9), check(0.2), check(0.5), None, None, None, None]


def test_g6_refuses_low_verify_scores_after_g1_to_g5() -> None:
    rows, verdicts = rescore.score(RECORDS, QUESTIONS, CORPUS, RELEVANCE, VERIFY)
    rows_by = by_key(rows)
    kept = rows_by[("d001", "original")]
    assert (kept.g5, kept.gate, kept.reason, kept.verify) == ("answer", "answer", None, 0.9)
    assert kept.gate_correct
    twin = rows_by[("d001", "twin")]
    assert (twin.g5, twin.g5_correct) == ("answer", False)
    assert (twin.gate, twin.gate_correct, twin.reason) == ("refuse", True, "low_verify")
    wrong = rows_by[("d002", "original")]
    assert (wrong.gate, wrong.reason, wrong.failure) == (
        "refuse",
        "low_verify",
        "refused (low_verify)",
    )
    uncited = rows_by[("d003", "original")]
    assert (uncited.g5, uncited.reason, uncited.verify) == ("refuse", "no_citation", None)
    assert verdicts[1].final == REFUSAL


def test_g6_is_off_without_verify_scores() -> None:
    rows, _ = rescore.score(RECORDS, QUESTIONS, CORPUS, RELEVANCE)
    assert all(r.g5 == r.gate and r.g5_correct == r.gate_correct for r in rows)
    assert all(r.verify is None for r in rows)
    text = rescore.report(rows)
    assert "G1-G6" not in text and "verify score" not in text


def test_report_shows_three_stages_and_verify_scores_when_g6_ran() -> None:
    rows, _ = rescore.score(RECORDS, QUESTIONS, CORPUS, RELEVANCE, VERIFY)
    text = rescore.report(rows)
    assert (
        "| | before gate | G1-G5 | G1-G6 |\n|---|---|---|---|\n"
        "| should refuse, correctly refused | 1/2 | 1/2 | 2/2 |\n"
        "| should answer, gold cited and every key fact | 1/3 | 1/3 | 1/3 |\n"
        "| should answer, answered at all | 3/3 | 2/3 | 1/3 |\n"
    ) in text
    assert "  low_verify: 2 (should answer 1, should refuse 1)" in text
    assert "  d002/original: refused (low_verify)" in text
    assert "d001/twin: answered" not in text
    section = text.split("verify score (G6 refuses under 0.8), sorted:\n")[1]
    assert section.startswith(
        "should answer, passed G1-G5 (2):\n  0.900  d001/original (pass, correct)\n"
        "  0.500  d002/original (fail low_verify)\n"
        "should refuse, passed G1-G5 (1):\n  0.200  d001/twin (fail low_verify)\n"
    )
    table = {tuple(line.split(" | ")[:2]): line for line in text.splitlines() if line[:3] == "| d"}
    assert table[("| d001", "twin")].endswith("| low_verify | 0.750 | 0.700 | 0.200 |")
    assert table[("| d003", "original")].endswith("| - |")


def test_verify_timing() -> None:
    checks = [None, Verification(0.9, 0.8, 1200, 0.25), Verification(0.1, 0.5, 800, 0.15)]
    assert rescore.verify_timing(checks) == (
        "verify seconds per record over 2: mean 0.200, median 0.200, min 0.150, max 0.250; "
        "prompt tokens mean 1000, max 1200"
    )
    assert rescore.verify_timing([None]) == "verify: no record passed G1-G5"


def facts(*variants: tuple[str, ...]) -> golden.Question:
    return golden.Question(
        line=1,
        id="d001",
        type=golden.ANSWERABLE,
        question="س",
        gold_articles=("art-016",),
        key_facts=tuple(golden.KeyFact(v) for v in variants),
        present=frozenset(),
    )


@pytest.mark.parametrize(
    ("answer", "variants"),
    [
        ("يجري الفحص مرة كل سنة على الأقل", ("مرة كل سنة",)),
        ("يجري الفحص مرةً كلَّ سنةٍ", ("مرة كل سنة",)),
        ("يرفع الأمر إلى الوزير", ("إلى الوزير",)),
        ("يرفع الامر الى الوزير", ("إلى الوزير",)),
        ("خلال ٧ أيام", ("7 أيام",)),
        ("خلال 7 ايام", ("٧ أيام",)),
        ("على اثنتين وسبعين ساعة", ("72",)),
        ("على ٧٢ ساعة", ("72",)),
        ("نصف الأجر، أي خمسين في المائة", ("50%",)),
        ("50 ٪ من الأجر", ("٥٠٪",)),
    ],
)
def test_key_fact_matches_after_normalization_and_numbers(answer: str, variants: tuple) -> None:
    assert rescore.key_facts_found(answer, facts(variants))


def test_multiple_key_fact_groups_are_all_required() -> None:
    assert rescore.key_facts_found("مائة وثمانين يوما وثلاثين ساعة", facts(("180",), ("30",)))
    assert not rescore.key_facts_found("مائة وثمانين يوما", facts(("180",), ("30",)))


@pytest.mark.parametrize(
    ("answer", "variants"),
    [
        ("كل سنتين", ("مرة كل سنة",)),
        ("خلال سبعة أيام", ("72",)),
        ("خمسين يوما", ("50%",)),
        ("المادة 72 تنص على ذلك", ("72",)),
        ("خلال سبع ساعات", ("سبعة أيام", "7 أيام")),
        ("[المادة 30]", ("30",)),
        ("خلال 300 يوم", ("30",)),
    ],
)
def test_key_fact_misses(answer: str, variants: tuple) -> None:
    assert not rescore.key_facts_found(answer, facts(variants))


def test_only_a_bare_number_is_numeric() -> None:
    assert rescore.is_numeric("72") and rescore.is_numeric("٥٠٪") and rescore.is_numeric("50%")
    assert not rescore.is_numeric("7 أيام") and not rescore.is_numeric("ثلاثين")


def test_perturbed_question_is_expected_to_be_answered() -> None:
    q = QUESTIONS["d001"]
    assert rescore.expected({"variant": "perturbed_diacritics"}, q) == rescore.ANSWER
    assert rescore.expected({"variant": "twin"}, q) == rescore.REFUSE
    assert rescore.expected({"variant": "original"}, QUESTIONS["d020"]) == rescore.REFUSE


def test_gated_path() -> None:
    assert rescore.gated_path(Path("runs/a.jsonl")) == Path("runs/a.gated.jsonl")


def test_golden_records_are_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = Path(__file__).parents[1] / "data"
    path = tmp_path / "golden.jsonl"
    path.write_text('{"set": "golden_v1", "id": "q001"}\n', encoding="utf-8")
    assert rescore.run(path, data, tmp_path, None) == 1
    assert "only dev_v1 records" in capsys.readouterr().err
