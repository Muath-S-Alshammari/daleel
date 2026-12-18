from pathlib import Path

import pytest

from daleel.eval import golden
from daleel.generation import rescore
from daleel.generation.prompt import REFUSAL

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
    assert "should refuse, correctly refused: before gate 1/2, after gate 1/2" in text
    assert "before gate 1/3, after gate 1/3" in text
    assert "d002/twin: original had no gold article in context" in text
    assert "| d003 | twin | excluded (refuse) |" in text
    assert "  d001/twin: answered, cited art-091" in text
    assert "  d002/original: answered, gold art-016 not cited (cited art-091)" in text
    assert "  d003/original: refused (no_citation)" in text
    assert rescore.THRESHOLD_NOTE in text


def test_gated_path() -> None:
    assert rescore.gated_path(Path("runs/a.jsonl")) == Path("runs/a.gated.jsonl")


def test_golden_records_are_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = Path(__file__).parents[1] / "data"
    path = tmp_path / "golden.jsonl"
    path.write_text('{"set": "golden_v1", "id": "q001"}\n', encoding="utf-8")
    assert rescore.run(path, data, tmp_path, None) == 1
    assert "only dev_v1 records" in capsys.readouterr().err
