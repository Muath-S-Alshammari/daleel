import math

import pytest

from daleel.retrieval.bm25 import CONFIGS, BM25Index, Config

PLAIN, PREFIX = CONFIGS


def article(aid: str, text: str, status: str = "in_force") -> dict:
    return {"article_id": aid, "status": status, "text": text}


ARTICLES = [
    article("art-001", "يسمى هذا النظام نظام العمل."),
    article("art-002", "مدة التجربة لا تزيد على مائة وثمانين يوما."),
    article("art-003", "تستحق العاملة إجازة وضع بأجر كامل لمدة اثني عشر أسبوعا."),
    article("art-004", "إجازة الوضع للعاملة ملغاة.", status="repealed"),
    article("art-005", "يستحق العامل إجازة سنوية لا تقل عن واحد وعشرين يوما."),
]


def ids(hits) -> list[str]:
    return [h.article_id for h in hits]


def test_exact_match_article_ranks_first() -> None:
    index = BM25Index(ARTICLES, PLAIN)
    hits = index.search("مدة التجربة مائة وثمانين يوما")
    assert hits[0].article_id == "art-002"
    assert hits[0].score > hits[1].score


def test_normalization_applies_to_queries() -> None:
    index = BM25Index(ARTICLES, PLAIN)
    assert index.search("مُدَّةُ التَّجْرِبَةِ")[0].article_id == "art-002"


def test_prefix_config_matches_across_clitics() -> None:
    query = "التجربه للعامل"
    assert "art-005" not in ids(BM25Index(ARTICLES, PLAIN).search(query))
    assert "art-005" in ids(BM25Index(ARTICLES, PREFIX).search(query))


def test_repealed_articles_are_never_indexed() -> None:
    index = BM25Index(ARTICLES, PLAIN)
    assert len(index) == 4
    assert "art-004" not in index.article_ids
    assert "art-004" not in ids(index.search("إجازة الوضع للعاملة ملغاة"))
    assert "ملغاه" not in index.idf


def test_exclude_removes_article_from_index_and_statistics() -> None:
    full = BM25Index(ARTICLES, PLAIN)
    ablated = BM25Index(ARTICLES, PLAIN, exclude={"art-002"})
    assert len(ablated) == 3
    assert "art-002" not in ids(ablated.search("مدة التجربة مائة وثمانين"))
    assert "التجربه" not in ablated.idf
    assert full.idf["يوما"] != ablated.idf["يوما"]


def test_exclude_unknown_id_is_an_error() -> None:
    with pytest.raises(ValueError, match="art-999"):
        BM25Index(ARTICLES, PLAIN, exclude={"art-999"})


def test_no_match_returns_empty() -> None:
    index = BM25Index(ARTICLES, PLAIN)
    assert index.search("كمبيوتر") == []
    assert index.search("") == []


def test_k_limits_results_and_ties_break_by_corpus_order() -> None:
    twins = [article("art-010", "اجر العامل"), article("art-011", "اجر العامل")]
    index = BM25Index(twins + ARTICLES, PLAIN)
    hits = index.search("اجر", k=2)
    assert ids(hits) == ["art-010", "art-011"]
    assert hits[0].score == hits[1].score


def test_repeated_query_terms_count_once() -> None:
    index = BM25Index(ARTICLES, PLAIN)
    assert index.scores("التجربة") == index.scores("التجربة التجربة")


LONG = article("art-020", "عقد العمل المكتوب\nالاجر الشهري\nمكافاه نهايه الخدمه")
CHUNKED = Config("chunked", strip_prefixes=False, chunk_tokens=3)


def test_chunked_index_scores_chunks_and_returns_articles() -> None:
    index = BM25Index([*ARTICLES, LONG], CHUNKED)
    assert len(index) == 5
    assert len(index.chunks.texts) == 7
    hits = index.search("الاجر مكافاه")
    assert [h.article_id for h in hits] == ["art-020"]
    chunk_scores = index.scores("الاجر مكافاه")
    assert hits[0].score == max(chunk_scores.values())


def test_chunked_exclude_removes_every_chunk_of_the_article() -> None:
    index = BM25Index([*ARTICLES, LONG], CHUNKED, exclude={"art-020"})
    assert "art-020" not in index.article_ids
    assert len(index.chunks.texts) == 4
    assert index.search("الاجر مكافاه") == []


def test_unchunked_configs_match_one_chunk_per_article() -> None:
    index = BM25Index(ARTICLES, PLAIN)
    assert index.chunks.chunk_article == list(range(len(index)))


def test_bm25_score_formula() -> None:
    docs = [article("a", "اجر اجر عقد"), article("b", "عقد")]
    config = Config("t", strip_prefixes=False, k1=1.2, b=0.75)
    index = BM25Index(docs, config)
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    norm = 1.2 * (1 - 0.75 + 0.75 * 3 / 2)
    assert index.scores("اجر")[0] == pytest.approx(idf * 2 * 2.2 / (2 + norm))
