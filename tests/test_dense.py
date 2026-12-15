import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from fake_encoder import ARTICLES, FakeEncoder, article

from daleel.retrieval.dense import DenseIndex, normalize_rows


def ids(hits) -> list[str]:
    return [h.article_id for h in hits]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_ranks_by_cosine_and_skips_repealed() -> None:
    index = DenseIndex(ARTICLES, FakeEncoder())
    assert len(index) == 3
    hits = index.search("salary")
    assert ids(hits) == ["art-001", "art-003", "art-002"]
    assert hits[0].score == pytest.approx(cosine([1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 1, 0]))
    assert "art-004" not in ids(index.search("fine"))


def test_chunked_article_score_is_max_over_chunks() -> None:
    whole = DenseIndex(ARTICLES, FakeEncoder())
    chunked = DenseIndex(ARTICLES, FakeEncoder(), chunk_tokens=2)
    assert len(chunked.chunks.texts) == 5
    query = "probation"
    assert dict((h.article_id, h.score) for h in chunked.search(query))["art-002"] == (
        pytest.approx(1.0)
    )
    unchunked = dict((h.article_id, h.score) for h in whole.search(query))["art-002"]
    assert unchunked == pytest.approx(cosine([0, 0, 0, 1, 0, 0], [0, 1, 1, 2, 0, 1]))


def test_exclude_drops_article_and_leaves_other_scores_unchanged() -> None:
    full = DenseIndex(ARTICLES, FakeEncoder(), chunk_tokens=2)
    ablated = DenseIndex(ARTICLES, FakeEncoder(), chunk_tokens=2, exclude={"art-002"})
    assert ablated.article_ids == ["art-001", "art-003"]
    assert len(ablated.chunks.texts) == 2
    query = "annual leave salary"
    assert "art-002" not in ids(ablated.search(query))
    full_scores = {h.article_id: h.score for h in full.search(query)}
    for hit in ablated.search(query):
        assert hit.score == pytest.approx(full_scores[hit.article_id])


def test_exclude_unknown_id_is_an_error() -> None:
    with pytest.raises(ValueError, match="art-999"):
        DenseIndex(ARTICLES, FakeEncoder(), exclude={"art-999"})


def test_cache_is_reused_across_exclude_sets(tmp_path: Path) -> None:
    cache = tmp_path / "vectors.npz"
    encoder = FakeEncoder()
    first = DenseIndex(ARTICLES, encoder, cache=cache)
    second = DenseIndex(ARTICLES, encoder, exclude={"art-001"}, cache=cache)
    assert encoder.document_calls == 1
    assert (first.from_cache, second.from_cache) == (False, True)
    assert np.array_equal(second.vectors, first.vectors[1:])


def test_cache_is_ignored_when_texts_or_model_change(tmp_path: Path) -> None:
    cache = tmp_path / "vectors.npz"
    DenseIndex(ARTICLES, FakeEncoder(), cache=cache)
    changed = [*ARTICLES[:2], article("art-003", "leave notice")]
    assert DenseIndex(changed, FakeEncoder(), cache=cache).from_cache is False
    assert DenseIndex(changed, FakeEncoder("fake-v2"), cache=cache).from_cache is False
    assert DenseIndex(changed, FakeEncoder("fake-v2"), cache=cache).from_cache is True


def test_normalize_rows_leaves_zero_rows() -> None:
    out = normalize_rows(np.array([[3, 4], [0, 0]]))
    np.testing.assert_allclose(out, [[0.6, 0.8], [0.0, 0.0]], rtol=1e-6)


def test_core_modules_do_not_import_torch() -> None:
    code = (
        "import sys; import daleel.retrieval.dense, daleel.retrieval.encoders, "
        "daleel.retrieval.fusion, daleel.eval.compare; print('torch' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False"
