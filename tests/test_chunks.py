import pytest

from daleel.retrieval.chunks import (
    Chunks,
    chunk_articles,
    rank_articles,
    select_articles,
    split_article,
)


def article(aid: str, text: str, status: str = "in_force") -> dict:
    return {"article_id": aid, "status": status, "text": text}


def words(n: int, word: str = "w") -> str:
    return " ".join(f"{word}{i}" for i in range(n))


def test_short_article_is_one_unchanged_chunk() -> None:
    text = "a b c\nd e"
    assert split_article(text, 5) == [text]
    assert split_article(text, None) == [text]


def test_long_article_packs_consecutive_lines_up_to_threshold() -> None:
    lines = [words(3, "a"), words(3, "b"), words(3, "c"), words(3, "d")]
    chunks = split_article("\n".join(lines), 7)
    assert chunks == [f"{lines[0]}\n{lines[1]}", f"{lines[2]}\n{lines[3]}"]


def test_line_longer_than_threshold_is_its_own_chunk() -> None:
    long_line, short1, short2 = words(10, "a"), words(2, "b"), words(2, "c")
    chunks = split_article(f"{short1}\n{long_line}\n{short1}\n{short2}", 5)
    assert chunks == [short1, long_line, f"{short1}\n{short2}"]


def test_blank_lines_and_padding_are_dropped() -> None:
    chunks = split_article(f"  {words(4, 'a')}  \n\n{words(4, 'b')}\n", 5)
    assert chunks == [words(4, "a"), words(4, "b")]


def test_chunk_articles_maps_each_chunk_to_its_article() -> None:
    docs = [article("art-001", "x y"), article("art-002", f"{words(4, 'a')}\n{words(4, 'b')}")]
    chunks = chunk_articles(docs, 5)
    assert chunks.article_ids == ["art-001", "art-002"]
    assert chunks.texts == ["x y", words(4, "a"), words(4, "b")]
    assert chunks.chunk_article == [0, 1, 1]


def test_article_score_is_max_over_its_chunks() -> None:
    chunks = Chunks(["art-001", "art-002"], ["a", "b", "c"], [0, 0, 1])
    hits = rank_articles({0: 0.2, 1: 0.9, 2: 0.5}, chunks)
    assert [(h.article_id, h.score) for h in hits] == [("art-001", 0.9), ("art-002", 0.5)]


def test_rank_ties_break_by_corpus_order() -> None:
    chunks = Chunks(["art-001", "art-002", "art-003"], ["a", "b", "c"], [0, 1, 2])
    hits = rank_articles({2: 0.5, 1: 0.5, 0: 0.1}, chunks)
    assert [h.article_id for h in hits] == ["art-002", "art-003", "art-001"]


def test_subset_remaps_articles() -> None:
    chunks = Chunks(["a1", "a2", "a3"], ["x", "y", "z", "w"], [0, 1, 1, 2])
    kept = chunks.subset([0, 3])
    assert kept == Chunks(["a1", "a3"], ["x", "w"], [0, 1])


def test_select_articles_drops_repealed_and_excluded() -> None:
    docs = [article("a1", "x"), article("a2", "y", status="repealed"), article("a3", "z")]
    assert [a["article_id"] for a in select_articles(docs, {"a3"})] == ["a1"]


def test_select_articles_rejects_unknown_exclude() -> None:
    with pytest.raises(ValueError, match="a9"):
        select_articles([article("a1", "x")], {"a9"})
