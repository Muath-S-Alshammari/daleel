import hashlib
import json
from pathlib import Path

import pytest

from daleel.corpus import build
from daleel.eval import golden
from daleel.eval.golden import GoldenError

DATA = Path(__file__).parents[1] / "data"
COMMITTED = golden.Paths(DATA)

CORPUS = {
    "art-001": {
        "article_id": "art-001",
        "status": "in_force",
        "text": "مدة التجربة لا تزيد على (مائة وثمانين) يوماً.",
        "part": "الباب الأول",
        "basis": "original",
        "amended_by": [],
        "reference_corrections": [],
    },
    "art-002": {
        "article_id": "art-002",
        "status": "in_force",
        "text": "تستحق العاملة إجازة وضع مدتها اثني عشر أسبوعاً.",
        "part": "الباب الأول",
        "basis": "auto_replacement",
        "amended_by": [{"decree": "م/44", "date_hijri": "1446-02-08"}],
        "reference_corrections": [],
    },
    "art-003": {
        "article_id": "art-003",
        "status": "repealed",
        "text": "",
        "part": "الباب الأول",
        "basis": "original",
        "amended_by": [],
        "reference_corrections": [],
    },
}


def answerable(i: int, **fields) -> dict:
    return {
        "id": f"q{i:03d}",
        "type": "answerable",
        "question": f"سؤال {i}",
        "gold_articles": ["art-001"],
        "key_facts": [{"any_of": ["مائة وثمانين", "180"]}],
        "amended": False,
        "twin": True,
        "topic": "probation",
    } | fields


def unanswerable(i: int, **fields) -> dict:
    return {
        "id": f"q{i:03d}",
        "type": "unanswerable",
        "question": f"سؤال {i}",
        "gold_articles": [],
        "key_facts": [],
        "reason": "near_miss",
        "note": "x",
    } | fields


def parse(rows: list[dict]) -> list[golden.Question]:
    return [golden.parse_line(i, json.dumps(r, ensure_ascii=False)) for i, r in enumerate(rows, 1)]


def check(rows: list[dict]) -> list[str]:
    return golden.problems(parse(rows), CORPUS)


def test_good_fixture_passes() -> None:
    amended = answerable(2, gold_articles=["art-002"], amended=True, key_facts=[])
    golden.validate(parse([answerable(1), amended, unanswerable(3)]), CORPUS)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([answerable(1), answerable(1, question="آخر")], "duplicate id q001"),
        ([answerable(1), answerable(3, question="آخر")], "id q003 is out of sequence"),
        ([answerable(1), answerable(2, question=" سؤال  1")], "q002: duplicate question"),
        ([answerable(1, extra="x")], r"q001: unknown fields \['extra'\]"),
        ([unanswerable(1, topic="leave")], r"q001: unknown fields \['topic'\]"),
        ([answerable(1, gold_articles=[], key_facts=[])], "q001: answerable with no gold"),
        ([answerable(1, gold_articles=["art-099"])], "art-099 is not in the corpus"),
        ([answerable(1, gold_articles=["art-003"])], "art-003 is repealed, not in_force"),
        ([answerable(1, key_facts=[{"any_of": ["مائتين"]}])], r"key_facts\[0\].*no variant"),
        ([answerable(1, amended=True)], "q001: amended is true, but the gold articles say false"),
        (
            [answerable(1, gold_articles=["art-002"], key_facts=[])],
            "amended is false, but the gold articles say true",
        ),
        ([unanswerable(1, twin=False)], "q001: twin is only for answerable"),
        ([unanswerable(1, reason="vague")], "reason 'vague' must be one of"),
        ([answerable(1, type="maybe")], "type must be"),
        ([unanswerable(1, gold_articles=["art-001"])], "unanswerable must have empty gold"),
        ([{k: v for k, v in answerable(1).items() if k != "twin"}], r"missing fields \['twin'\]"),
    ],
)
def test_rule_fails(rows: list[dict], message: str) -> None:
    with pytest.raises(GoldenError, match=message):
        golden.validate(parse(rows), CORPUS)


@pytest.mark.parametrize("basis_field", ["reference_corrections", "basis"])
def test_amended_counts_corrections_and_basis(basis_field: str) -> None:
    value = [{"category": "spelling"}] if basis_field == "reference_corrections" else "added"
    corpus = {"art-001": CORPUS["art-001"] | {basis_field: value}}
    assert golden.problems(parse([answerable(1, amended=True)]), corpus) == []


def test_key_fact_must_appear_in_one_article() -> None:
    rows = [answerable(1, gold_articles=["art-001", "art-002"], amended=True)]
    rows[0]["key_facts"] = [{"any_of": ["ثمانين) يوماً. تستحق"]}]
    assert "no variant verbatim" in check(rows)[0]


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("not json", "invalid JSON"),
        ('{"id": "q001"}', "missing fields"),
        (json.dumps(answerable(1, twin="yes")), "twin must be bool"),
        (json.dumps(answerable(1, key_facts=[{"any_of": []}])), "non-empty list"),
        (json.dumps(answerable(1, key_facts=[{"one_of": ["x"]}])), "only 'any_of'"),
    ],
)
def test_malformed_line_fails(line: str, message: str) -> None:
    with pytest.raises(GoldenError, match=f"line 1\\b.*{message}"):
        golden.parse_line(1, line)


def test_crlf_rejected(tmp_path: Path) -> None:
    path = tmp_path / "g.jsonl"
    path.write_bytes(json.dumps(answerable(1)).encode() + b"\r\n")
    with pytest.raises(GoldenError, match="LF"):
        golden.load_golden(path)


def test_counts() -> None:
    rows = [answerable(1), answerable(2, twin=False), unanswerable(3), unanswerable(4)]
    rows[3]["reason"] = "repealed"
    c = golden.counts(parse(rows))
    assert (c["total"], c["answerable"], c["unanswerable"], c["amended"], c["twin"]) == (
        4,
        2,
        2,
        0,
        1,
    )
    assert c["unanswerable_by_reason"]["near_miss"] == 1
    assert c["unanswerable_by_reason"]["repealed"] == 1


def write_fixture(data_dir: Path, rows: list[dict]) -> golden.Paths:
    paths = golden.Paths(data_dir, "golden_test")
    corpus = build.Paths(data_dir)
    paths.golden.parent.mkdir(parents=True)
    corpus.corpus.parent.mkdir(parents=True)
    lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    paths.golden.write_bytes(lines.encode("utf-8"))
    corpus_lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in CORPUS.values())
    corpus.corpus.write_bytes(corpus_lines.encode("utf-8"))
    digest = hashlib.sha256(corpus.corpus.read_bytes()).hexdigest()
    corpus.meta.write_text(json.dumps({"labor_law_sha256": digest}), encoding="utf-8")
    return paths


def test_freeze_then_check_then_refuse_change(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path, [answerable(1), unanswerable(2)])
    assert golden.run(tmp_path, freeze=False, review=False, name="golden_test") == 1
    assert golden.run(tmp_path, freeze=True, review=True, name="golden_test") == 0
    meta = json.loads(paths.meta.read_text(encoding="utf-8"))
    assert meta["golden_sha256"] == hashlib.sha256(paths.golden.read_bytes()).hexdigest()
    review = paths.review.read_text(encoding="utf-8")
    assert "### q001" in review and "مائة وثمانين" in review and "near_miss" in review
    assert golden.run(tmp_path, freeze=False, review=False, name="golden_test") == 0

    paths.golden.write_bytes(paths.golden.read_bytes() + b"\n")
    assert golden.run(tmp_path, freeze=True, review=False, name="golden_test") == 1
    assert json.loads(paths.meta.read_text(encoding="utf-8")) == meta


def test_invalid_golden_is_not_frozen(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path, [answerable(1, gold_articles=["art-003"])])
    assert golden.run(tmp_path, freeze=True, review=False, name="golden_test") == 1
    assert not paths.meta.exists()


def test_committed_golden_matches_meta() -> None:
    meta = json.loads(COMMITTED.meta.read_text(encoding="utf-8"))
    data = COMMITTED.golden.read_bytes()
    assert b"\r" not in data
    assert meta["golden_sha256"] == hashlib.sha256(data).hexdigest()
    assert meta["lines"] == len(data.decode("utf-8").splitlines())


def test_committed_golden_validates_against_committed_corpus() -> None:
    records = golden.load_golden(COMMITTED.golden)
    corpus, corpus_sha = golden.load_corpus(build.Paths(DATA))
    golden.validate(records, corpus)
    meta = json.loads(COMMITTED.meta.read_text(encoding="utf-8"))
    assert meta["labor_law_sha256"] == corpus_sha
    assert meta["counts"] == golden.counts(records)
