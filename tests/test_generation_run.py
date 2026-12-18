from pathlib import Path

import pytest

from daleel.eval import golden, retrieval
from daleel.generation import run
from daleel.retrieval.chunks import Hit

DATA = Path(__file__).parents[1] / "data"


def question(qid: str, qtype: str, gold: tuple[str, ...] = (), twin: bool | None = None):
    return golden.Question(
        line=1,
        id=qid,
        type=qtype,
        question=qid,
        gold_articles=gold,
        key_facts=(),
        present=frozenset(),
        twin=twin,
    )


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["d001"], golden.DEV),
        (["--set", "dev", "d001"], golden.DEV),
        (["--set", "golden", "q001"], golden.GOLDEN),
    ],
)
def test_set_defaults_to_dev(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], expected: golden.QuestionSet
) -> None:
    calls = []
    monkeypatch.setattr(run, "run", lambda *args: calls.append(args) or 0)
    assert run.main(argv) == 0
    assert calls[0][5] == expected
    assert calls[0][6] is False


def test_twins_flag_and_no_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(run, "run", lambda *args: calls.append(args) or 0)
    assert run.main(["--twins"]) == 0
    assert calls[0][2] == []
    assert calls[0][6] is True


def test_unknown_set_is_rejected() -> None:
    with pytest.raises(SystemExit):
        run.main(["--set", "test", "q001"])


def test_golden_ids_are_unknown_in_dev(capsys: pytest.CaptureFixture[str]) -> None:
    assert run.run(DATA, DATA / "unused", ["q001"], "", [], golden.DEV) == 1
    assert "unknown question ids ['q001'] in dev_v1" in capsys.readouterr().err


def test_expand_adds_twin_after_each_eligible_answerable() -> None:
    questions = [
        question("d001", golden.ANSWERABLE, ("art-016", "art-002"), twin=True),
        question("d002", golden.ANSWERABLE, ("art-025",), twin=False),
        question("d003", golden.UNANSWERABLE),
    ]
    jobs = run.expand(questions, ["art-099"], twins=True)
    assert [(j.question.id, j.variant, j.exclude) for j in jobs] == [
        ("d001", run.ORIGINAL, ("art-099",)),
        ("d001", run.TWIN, ("art-002", "art-016", "art-099")),
        ("d002", run.ORIGINAL, ("art-099",)),
        ("d003", run.ORIGINAL, ("art-099",)),
    ]


def test_expand_without_twins_is_originals_only() -> None:
    questions = [question("d001", golden.ANSWERABLE, ("art-016",), twin=True)]
    assert [j.variant for j in run.expand(questions, [], twins=False)] == [run.ORIGINAL]


def test_dev_twins_are_27_originals_and_18_twins() -> None:
    records = retrieval.load_inputs(DATA, golden.DEV).records
    jobs = run.expand(records, [], twins=True)
    assert sum(j.variant == run.ORIGINAL for j in jobs) == 27
    twins = [j for j in jobs if j.variant == run.TWIN]
    assert len(twins) == 18
    assert "d017" not in {j.question.id for j in twins}
    assert all(set(j.question.gold_articles) == set(j.exclude) for j in twins)


def test_top_k_drops_excluded_and_keeps_rank_order() -> None:
    ranking = [Hit("art-001", 0.9), Hit("art-002", 0.8), Hit("art-003", 0.7), Hit("art-004", 0.6)]
    assert [h.article_id for h in run.top_k(ranking, {"art-002"}, 2)] == ["art-001", "art-003"]
