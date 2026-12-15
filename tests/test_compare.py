from pathlib import Path

import pytest

from daleel.eval import compare
from daleel.eval.golden import Question
from daleel.retrieval.encoders import MODELS_BY_NAME
from daleel.retrieval.fusion import rrf


def pairs(a_only: int, b_only: int, both: int = 0, neither: int = 0) -> tuple[list, list]:
    a = [True] * a_only + [False] * b_only + [True] * both + [False] * neither
    b = [False] * a_only + [True] * b_only + [True] * both + [False] * neither
    return a, b


@pytest.mark.parametrize(
    ("a_only", "b_only", "p"),
    [
        (6, 0, 2 / 2**6),
        (0, 6, 2 / 2**6),
        (10, 2, 2 * (1 + 12 + 66) / 2**12),
        (2, 1, 1.0),
        (0, 0, 1.0),
        (16, 0, 2 / 2**16),
    ],
)
def test_mcnemar_exact(a_only: int, b_only: int, p: float) -> None:
    a, b = pairs(a_only, b_only, both=5, neither=3)
    result = compare.mcnemar_exact(a, b)
    assert (result["a_only"], result["b_only"]) == (a_only, b_only)
    assert result["p_value"] == pytest.approx(p, abs=1e-6)


def test_mcnemar_requires_paired_lengths() -> None:
    with pytest.raises(ValueError):
        compare.mcnemar_exact([True], [True, False])


def metric(r5: int, mrr: float, r10: int) -> dict:
    return {"overall": {"recall@5": {"hits": r5}, "mrr@10": mrr, "recall@10": {"hits": r10}}}


def test_best_orders_by_recall5_then_mrr_then_recall10_then_position() -> None:
    metrics = {
        "a": metric(5, 0.5, 9),
        "b": metric(6, 0.1, 6),
        "c": metric(6, 0.4, 6),
        "d": metric(6, 0.4, 7),
        "e": metric(6, 0.4, 7),
    }
    assert compare.best(metrics, ["a", "b"]) == "b"
    assert compare.best(metrics, ["b", "c"]) == "c"
    assert compare.best(metrics, ["c", "d"]) == "d"
    assert compare.best(metrics, ["e", "d"]) == "e"


def question(qid: str, gold: str, amended: bool = False) -> Question:
    return Question(
        line=1,
        id=qid,
        type="answerable",
        question=qid,
        gold_articles=(gold,),
        key_facts=(),
        present=frozenset(),
        amended=amended,
    )


QUESTIONS = [question("q1", "a1"), question("q2", "a2", amended=True)]
RANKINGS = {
    "bm25-plain": {"q1": ["a9", "a1"], "q2": ["a9"]},
    "bm25-prefix": {"q1": ["a1"], "q2": ["a8", "a9"]},
    "bm25-prefix-chunked": {"q1": ["a1"], "q2": ["a2"]},
    "dense-x": {"q1": ["a7", "a1"], "q2": ["a2", "a1"]},
    "dense-y": {"q1": ["a1", "a7"], "q2": ["a2", "a7"]},
}
BM25_NAMES = ["bm25-plain", "bm25-prefix", "bm25-prefix-chunked"]
DENSE_NAMES = ["dense-x", "dense-y"]


def test_assemble_adds_hybrid_and_compares_best_new_with_reference() -> None:
    report = compare.assemble(QUESTIONS, RANKINGS, BM25_NAMES, DENSE_NAMES, selected="hybrid")
    selection = report["selection"]
    assert selection["best_bm25"] == "bm25-prefix-chunked"
    assert selection["best_dense"] == "dense-y"
    assert selection["hybrid"] == {"rrf_k": 60, "fuses": ["bm25-prefix-chunked", "dense-y"]}
    expected = [h.article_id for h in rrf([["a2"], ["a2", "a7"]])]
    hybrid = next(q["hybrid"] for q in report["questions"] if q["id"] == "q2")
    assert hybrid == {"rank": 1, "top10": expected}
    assert selection["best_new"] == "bm25-prefix-chunked"
    assert report["mcnemar"]["a"] == "bm25-prefix-chunked"
    assert report["mcnemar"]["b"] == "bm25-prefix"
    assert (report["mcnemar"]["a_only"], report["mcnemar"]["b_only"]) == (1, 0)
    assert list(report["metrics"])[-1] == "hybrid"


def test_assemble_records_selection_and_keeps_top10_only_for_selected_and_reference() -> None:
    report = compare.assemble(QUESTIONS, RANKINGS, BM25_NAMES, DENSE_NAMES, selected="dense-x")
    assert report["selected"] == {
        "config": "dense-x",
        "top_k": 5,
        "reason": compare.SELECTED_REASON,
    }
    assert report["limitations"] == list(compare.LIMITATIONS)
    q1 = next(q for q in report["questions"] if q["id"] == "q1")
    assert q1["dense-x"] == {"rank": 2, "top10": ["a7", "a1"]}
    assert q1["bm25-prefix"] == {"rank": 1, "top10": ["a1"]}
    for name in ["bm25-plain", "bm25-prefix-chunked", "dense-y", "hybrid"]:
        assert set(q1[name]) == {"rank"}
    assert q1["bm25-plain"]["rank"] == 2


def test_assemble_rejects_unknown_selected_config() -> None:
    with pytest.raises(ValueError, match="dense-z"):
        compare.assemble(QUESTIONS, RANKINGS, BM25_NAMES, DENSE_NAMES, selected="dense-z")


def test_default_selection_is_chunked_me5_top5() -> None:
    assert compare.SELECTED == "me5-large-instruct-chunked"
    assert compare.GENERATION_K == 5


def test_cache_path_keys_model_revision_chunking_and_corpus() -> None:
    spec = MODELS_BY_NAME["bge-m3"]
    sha = "0123456789abcdef" * 4
    path = compare.cache_path(Path("c"), spec, None, sha)
    assert path == Path("c") / "bge-m3-5617a9f61b02-articles-0123456789abcdef.npz"
    assert compare.cache_path(Path("c"), spec, 128, sha).name.endswith(
        "-chunks128-0123456789abcdef.npz"
    )


def test_model_prompts_follow_model_cards() -> None:
    task = "Given a web search query, retrieve relevant passages that answer the query"
    assert MODELS_BY_NAME["bge-m3"].query_prompt == ""
    assert MODELS_BY_NAME["qwen3-emb-0.6b"].query_prompt == f"Instruct: {task}\nQuery:"
    assert MODELS_BY_NAME["me5-large-instruct"].query_prompt == f"Instruct: {task}\nQuery: "
