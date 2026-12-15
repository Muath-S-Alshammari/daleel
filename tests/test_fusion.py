import pytest
from fake_encoder import ARTICLES, FakeEncoder

from daleel.retrieval.bm25 import BM25Index, Config
from daleel.retrieval.dense import DenseIndex
from daleel.retrieval.fusion import HybridRetriever, rrf


def test_rrf_scores_and_order() -> None:
    hits = rrf([["a", "b", "c"], ["b", "c", "d"]], k=60)
    expected = {
        "a": 1 / 61,
        "b": 1 / 62 + 1 / 61,
        "c": 1 / 63 + 1 / 62,
        "d": 1 / 63,
    }
    assert [h.article_id for h in hits] == ["b", "c", "a", "d"]
    for hit in hits:
        assert hit.score == pytest.approx(expected[hit.article_id])


def test_rrf_default_k_is_60() -> None:
    assert rrf([["a"]])[0].score == pytest.approx(1 / 61)


def test_rrf_ties_break_by_best_rank_then_id() -> None:
    hits = rrf([["x", "a", "m"], ["b", "y", "n"]], k=60)
    assert [h.article_id for h in hits[:4]] == ["b", "x", "a", "y"]
    assert hits[0].score == hits[1].score


def test_rrf_empty() -> None:
    assert rrf([]) == []
    assert rrf([[], []]) == []


def test_hybrid_fuses_full_component_rankings() -> None:
    bm25 = BM25Index(ARTICLES, Config("t", strip_prefixes=False))
    dense = DenseIndex(ARTICLES, FakeEncoder())
    query = "salary leave"
    hybrid = HybridRetriever([bm25, dense])
    expected = rrf([[h.article_id for h in r.search(query)] for r in (bm25, dense)])
    assert hybrid.search(query) == expected
    assert hybrid.search(query, k=1) == expected[:1]


def test_hybrid_with_excluded_components_never_returns_excluded() -> None:
    exclude = {"art-001"}
    bm25 = BM25Index(ARTICLES, Config("t", strip_prefixes=False), exclude=exclude)
    dense = DenseIndex(ARTICLES, FakeEncoder(), exclude=exclude)
    hits = HybridRetriever([bm25, dense]).search("salary notice")
    assert hits
    assert "art-001" not in {h.article_id for h in hits}
