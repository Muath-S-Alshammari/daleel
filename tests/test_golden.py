import hashlib
import json
from pathlib import Path

import pytest

from daleel.corpus import build
from daleel.eval import golden
from daleel.eval.golden import GoldenError

DATA = Path(__file__).parents[1] / "data"
SETS = [golden.GOLDEN, golden.DEV]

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


def dev(row: dict) -> dict:
    return row | {"id": "d" + row["id"][1:]}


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


def test_dev_ids_use_d_prefix() -> None:
    assert golden.problems(parse([dev(answerable(1))]), CORPUS, prefix="d") == []
    found = golden.problems(parse([answerable(1)]), CORPUS, prefix="d")
    assert found == ["line 1: id q001 is out of sequence, expected d001"]


def test_leakage_shared_gold_article() -> None:
    golden_rows = [answerable(1, question="x")]
    found = golden.leakage_problems(parse([dev(answerable(1))]), parse(golden_rows))
    assert found == ["d001: gold article art-001 is also gold in q001"]


def test_leakage_same_question_after_normalization() -> None:
    dev_rows = [dev(unanswerable(1, question="كم مدة  التجربة؟"))]
    golden_rows = [unanswerable(1, question="كم مده التجربه؟")]
    found = golden.leakage_problems(parse(dev_rows), parse(golden_rows))
    assert found == ["d001: same question as q001"]


def test_no_leakage() -> None:
    amended = answerable(1, gold_articles=["art-002"], amended=True, key_facts=[], question="ب")
    assert golden.leakage_problems(parse([dev(amended)]), parse([answerable(1)])) == []


def write_fixture(
    data_dir: Path, rows: list[dict], qset: golden.QuestionSet = golden.GOLDEN
) -> golden.Paths:
    paths = golden.Paths(data_dir, qset)
    corpus = build.Paths(data_dir)
    paths.questions.parent.mkdir(parents=True)
    lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    paths.questions.write_bytes(lines.encode("utf-8"))
    if not corpus.corpus.exists():
        corpus.corpus.parent.mkdir(parents=True)
        corpus_lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in CORPUS.values())
        corpus.corpus.write_bytes(corpus_lines.encode("utf-8"))
        digest = hashlib.sha256(corpus.corpus.read_bytes()).hexdigest()
        corpus.meta.write_text(json.dumps({"labor_law_sha256": digest}), encoding="utf-8")
    return paths


def test_freeze_then_check_then_refuse_change(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path, [answerable(1), unanswerable(2)])
    assert golden.run(tmp_path, freeze=False, review=False) == 1
    assert golden.run(tmp_path, freeze=True, review=True) == 0
    meta = json.loads(paths.meta.read_text(encoding="utf-8"))
    assert meta["golden_sha256"] == hashlib.sha256(paths.questions.read_bytes()).hexdigest()
    review = paths.review.read_text(encoding="utf-8")
    assert "### q001" in review and "مائة وثمانين" in review and "near_miss" in review
    assert golden.run(tmp_path, freeze=False, review=False) == 0

    paths.questions.write_bytes(paths.questions.read_bytes() + b"\n")
    assert golden.run(tmp_path, freeze=True, review=False) == 1
    assert json.loads(paths.meta.read_text(encoding="utf-8")) == meta


def test_invalid_golden_is_not_frozen(tmp_path: Path) -> None:
    paths = write_fixture(tmp_path, [answerable(1, gold_articles=["art-003"])])
    assert golden.run(tmp_path, freeze=True, review=False) == 1
    assert not paths.meta.exists()


def test_dev_freeze_and_leakage(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_fixture(tmp_path, [answerable(1), unanswerable(2)])
    assert golden.run(tmp_path, freeze=True, review=False) == 0
    amended = answerable(1, gold_articles=["art-002"], amended=True, key_facts=[], question="ب")
    paths = write_fixture(tmp_path, [dev(amended)], golden.DEV)
    assert golden.run(tmp_path, freeze=True, review=True, qset=golden.DEV) == 0
    meta = json.loads(paths.meta.read_text(encoding="utf-8"))
    assert meta["dev"] == "dev_v1.jsonl"
    assert meta["dev_sha256"] == hashlib.sha256(paths.questions.read_bytes()).hexdigest()
    assert "### d001" in paths.review.read_text(encoding="utf-8")

    paths.meta.unlink()
    paths.questions.write_bytes(json.dumps(dev(answerable(1, question="ب"))).encode() + b"\n")
    assert golden.run(tmp_path, freeze=True, review=False, qset=golden.DEV) == 1
    assert not paths.meta.exists()
    assert "art-001 is also gold in q001" in capsys.readouterr().err


@pytest.mark.parametrize("qset", SETS, ids=lambda s: s.folder)
def test_committed_set_matches_meta(qset: golden.QuestionSet) -> None:
    paths = golden.Paths(DATA, qset)
    meta = json.loads(paths.meta.read_text(encoding="utf-8"))
    data = paths.questions.read_bytes()
    assert b"\r" not in data
    assert meta[qset.folder] == paths.questions.name
    assert meta[f"{qset.folder}_sha256"] == hashlib.sha256(data).hexdigest()
    assert meta["lines"] == len(data.decode("utf-8").splitlines())


@pytest.mark.parametrize("qset", SETS, ids=lambda s: s.folder)
def test_committed_set_validates_against_committed_corpus(qset: golden.QuestionSet) -> None:
    records, _, _, corpus_sha = golden.load_checked(DATA, qset)
    meta = json.loads(golden.Paths(DATA, qset).meta.read_text(encoding="utf-8"))
    assert meta["labor_law_sha256"] == corpus_sha
    assert meta["counts"] == golden.counts(records)
    assert all(q.id.startswith(qset.prefix) for q in records)


def test_committed_dev_does_not_leak_golden() -> None:
    dev_records = golden.load_golden(golden.Paths(DATA, golden.DEV).questions)
    golden_records = golden.load_golden(golden.Paths(DATA, golden.GOLDEN).questions)
    dev_articles = {a for q in dev_records for a in q.gold_articles}
    golden_articles = {a for q in golden_records for a in q.gold_articles}
    assert dev_articles and not dev_articles & golden_articles
    assert golden.leakage_problems(dev_records, golden_records) == []
