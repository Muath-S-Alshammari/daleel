from pathlib import Path

import pytest

from daleel.eval import retrieval
from daleel.eval.golden import Question

DATA = Path(__file__).parents[1] / "data"

RANKS = [1, 2, 4, 7, 11, None]


def test_load_inputs_scores_only_answerable_questions() -> None:
    inputs = retrieval.load_inputs(DATA)
    assert len(inputs.records) == 97
    assert len(inputs.questions) == 77
    assert all(q.type == "answerable" for q in inputs.questions)
    assert inputs.questions == [q for q in inputs.records if q.type == "answerable"]


def question(qid: str, text: str, gold: str, amended: bool) -> Question:
    return Question(
        line=1,
        id=qid,
        type="answerable",
        question=text,
        gold_articles=(gold,),
        key_facts=(),
        present=frozenset(),
        amended=amended,
    )


def test_first_gold_rank() -> None:
    assert retrieval.first_gold_rank(["a", "b", "c"], {"c", "b"}) == 2
    assert retrieval.first_gold_rank(["a", "b"], {"z"}) is None
    assert retrieval.first_gold_rank([], {"a"}) is None


@pytest.mark.parametrize(("k", "hits"), [(1, 1), (3, 2), (5, 3), (10, 4), (11, 5)])
def test_recall_at(k: int, hits: int) -> None:
    assert retrieval.recall_at(RANKS, k) == hits


def test_mrr_at() -> None:
    expected = (1 + 1 / 2 + 1 / 4 + 1 / 7) / 6
    assert retrieval.mrr_at(RANKS, 10) == pytest.approx(expected)
    assert retrieval.mrr_at(RANKS, 1) == pytest.approx(1 / 6)
    assert retrieval.mrr_at([], 10) == 0.0


@pytest.mark.parametrize(
    ("hits", "n", "lo", "hi"),
    [
        (5, 10, 0.236593, 0.763407),
        (0, 10, 0.0, 0.277533),
        (10, 10, 0.722467, 1.0),
        (62, 77, 0.703149, 0.878236),
    ],
)
def test_wilson(hits: int, n: int, lo: float, hi: float) -> None:
    assert retrieval.wilson(hits, n) == pytest.approx((lo, hi), abs=1e-6)


def test_wilson_empty() -> None:
    assert retrieval.wilson(0, 0) == (0.0, 1.0)


def test_summarize() -> None:
    summary = retrieval.summarize(RANKS)
    assert summary["n"] == 6
    assert summary["recall@3"]["hits"] == 2
    assert summary["recall@3"]["value"] == pytest.approx(2 / 6, abs=1e-6)
    assert summary["recall@10"]["ci95"] == pytest.approx(list(retrieval.wilson(4, 6)), abs=1e-6)
    assert summary["mrr@10"] == pytest.approx(retrieval.mrr_at(RANKS, 10), abs=1e-6)


def test_evaluate_on_tiny_corpus() -> None:
    corpus = {
        "art-001": {"article_id": "art-001", "status": "in_force", "text": "مدة التجربة للعامل"},
        "art-002": {"article_id": "art-002", "status": "in_force", "text": "الإجازة السنوية"},
        "art-003": {"article_id": "art-003", "status": "repealed", "text": "الإجازة السنوية"},
    }
    questions = [
        question("q001", "كم مدة التجربة؟", "art-001", amended=True),
        question("q002", "كم الإجازة السنوية؟", "art-002", amended=False),
        question("q003", "هل يجوز الفصل؟", "art-001", amended=False),
    ]
    report = retrieval.evaluate(questions, corpus)
    assert report["indexed_articles"] == 2
    plain = report["metrics"]["bm25-plain"]
    assert plain["overall"]["recall@1"]["hits"] == 2
    assert plain["amended"]["n"] == 1
    assert plain["not_amended"]["recall@10"]["hits"] == 1
    assert report["missed_at_10"]["bm25-plain"] == ["q003"]
    assert report["questions"][0]["bm25-plain"] == {"rank": 1, "top10": ["art-001"]}


def test_run_is_deterministic(tmp_path: Path) -> None:
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    assert retrieval.run(DATA, first) == 0
    assert retrieval.run(DATA, second) == 0
    assert first.read_bytes() == second.read_bytes()
