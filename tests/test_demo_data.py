import dataclasses
import importlib
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from fake_encoder import ARTICLES, FakeEncoder

from daleel.eval import final
from daleel.eval.final import Outcome
from daleel.generation.rescore import ANSWER, REFUSE
from daleel.retrieval import encoders
from daleel.retrieval.dense import DenseIndex

DEMO = Path(__file__).resolve().parent.parent / "demo"
sys.path.insert(0, str(DEMO))
data = importlib.import_module("data")


@pytest.fixture(scope="module")
def results():
    return data.load_results()


def outcome(**changes) -> Outcome:
    base = {
        "id": "q001",
        "variant": "original",
        "expected": ANSWER,
        "excluded": None,
        "amended": False,
        "answered": True,
        "correct": True,
        "gold_cited": True,
        "key_facts": True,
        "reason": None,
        "cited": ["art-001"],
        "support": 0.9,
        "verify": 0.95,
    }
    return Outcome(**{**base, **changes})


def count(records, record_set=None, outcome=None, reason=None) -> int:
    return len(data.filter_records(records, record_set, outcome, reason))


def test_loads_every_generator_of_the_config(results):
    assert results.names == [g["name"] for g in results.config["generators"]]
    assert results.default in results.names
    for name in results.names:
        assert len(results.records[name]) == results.reports[name]["records_run"]


def test_recomputed_outcomes_equal_the_report(results):
    for name in results.names:
        found = [dataclasses.asdict(r.outcome) for r in results.records[name]]
        assert found == results.reports[name]["records"]


def test_recomputed_metrics_equal_the_report(results):
    types = results.config["perturbation_types"]
    for name in results.names:
        report = results.reports[name]
        found = [r.outcome for r in results.records[name]]
        metrics = {
            s: final.set_metrics(want, group)
            for s, (want, group) in final.record_sets(found, types).items()
        }
        assert metrics == report["metrics"]
        assert final.gate_reasons(found) == report["gate_reasons"]


def test_outcome_counts_equal_the_report(results):
    for name in results.names:
        records = results.records[name]
        m = results.reports[name]["metrics"]
        answerable = data.filter_records(records, data.ANSWERABLE_SET)
        assert len(answerable) == m["answerable"]["correct"]["n"]
        assert count(answerable, outcome=data.CORRECT) == m["answerable"]["correct"]["hits"]
        answered = count(answerable, outcome=data.CORRECT) + count(
            answerable, outcome=data.WRONG_ANSWER
        )
        assert answered == m["answerable"]["answered"]["hits"]
        assert answered + count(answerable, outcome=data.MISSED) == len(answerable)
        for record_set, metric_set in (
            (data.UNANSWERABLE_SET, "unanswerable"),
            (data.TWIN_SET, "twins"),
        ):
            group = data.filter_records(records, record_set)
            refused = m[metric_set]["correctly_refused"]
            assert count(group, outcome=data.REFUSED) == refused["hits"]
            assert len(group) - count(group, outcome=data.EXCLUDED) == refused["n"]
        should_refuse = count(records, data.UNANSWERABLE_SET, data.REFUSED) + count(
            records, data.TWIN_SET, data.REFUSED
        )
        assert should_refuse == m["should_refuse"]["correctly_refused"]["hits"]
        perturbed = data.filter_records(records, data.PERTURBATION_SET)
        assert len(perturbed) == m["perturbations"]["correct"]["n"]
        assert count(perturbed, outcome=data.CORRECT) == m["perturbations"]["correct"]["hits"]


def test_gate_reason_counts_equal_the_report(results):
    for name in results.names:
        reasons = results.reports[name]["gate_reasons"]
        assert list(reasons) == list(data.REASONS)
        for reason in data.REASONS:
            group = data.filter_records(results.records[name], reason=reason)
            for want in (ANSWER, REFUSE):
                found = sum(r.outcome.expected == want for r in group)
                assert found == reasons[reason][want]


def test_filters_combine(results):
    records = results.records[results.default]
    assert data.filter_records(records) == records
    found = data.filter_records(records, data.TWIN_SET, data.ANSWERED, data.PASSED)
    assert found
    assert all(
        r.record_set == data.TWIN_SET and r.kind == data.ANSWERED and r.reason == data.PASSED
        for r in found
    )
    assert data.filter_records(records, data.UNANSWERABLE_SET, data.CORRECT) == []
    assert sum(count(records, outcome=o) for o in data.OUTCOMES) == len(records)
    assert sum(count(records, s) for s in data.RECORD_SETS) == len(records)


def test_headline_numbers_are_the_report_numbers(results):
    rows = data.headline(results)
    assert [(s, m) for s, m, _ in rows] == list(data.HEADLINE)
    for s, m, by_model in rows:
        for name in results.names:
            assert by_model[name] == results.reports[name]["metrics"][s][m]


def test_comparison_is_shared_by_every_report(results):
    test = data.comparison(results)
    assert test == results.reports[results.names[0]]["comparison"]
    other = {**results.reports[results.names[1]], "comparison": {**test, "p_value": 1.0}}
    changed = dataclasses.replace(results, reports={**results.reports, results.names[1]: other})
    with pytest.raises(ValueError, match="disagree"):
        data.comparison(changed)


def test_stored_checks_keep_the_verify_score():
    checks = data.stored_checks({"records": [{"verify": None}, {"verify": 0.42}]})
    assert checks[0] is None
    assert checks[1].score == 0.42


def test_score_records_rejects_a_length_mismatch():
    with pytest.raises(ValueError, match="1 raw records, 0 in report"):
        data.score_records("x", [{}], {"records": []}, {}, {})


@pytest.mark.parametrize(
    ("changes", "record_set", "kind"),
    [
        ({}, data.ANSWERABLE_SET, data.CORRECT),
        ({"correct": False}, data.ANSWERABLE_SET, data.WRONG_ANSWER),
        ({"correct": False, "answered": False}, data.ANSWERABLE_SET, data.MISSED),
        ({"variant": "perturbed_diacritics"}, data.PERTURBATION_SET, data.CORRECT),
        ({"expected": REFUSE, "answered": False}, data.UNANSWERABLE_SET, data.REFUSED),
        ({"variant": "twin", "expected": REFUSE}, data.TWIN_SET, data.ANSWERED),
        ({"variant": "twin", "expected": REFUSE, "excluded": "x"}, data.TWIN_SET, data.EXCLUDED),
    ],
)
def test_record_set_and_outcome_kind(changes, record_set, kind):
    o = outcome(**changes)
    assert data.record_set(o) == record_set
    assert data.outcome_kind(o) == kind


def test_search_returns_articles_best_first():
    corpus = {a["article_id"]: a for a in ARTICLES}
    index = DenseIndex(ARTICLES, FakeEncoder())
    hits = data.search(index, corpus, "annual leave", k=2)
    assert [a["article_id"] for a, _ in hits] == ["art-002", "art-003"]
    assert hits[0][1] >= hits[1][1]
    assert all(a["status"] == "in_force" for a, _ in data.search(index, corpus, "fine"))


def test_load_index_runs_on_cpu_in_fp32_and_caches(monkeypatch, tmp_path):
    calls = []

    def fake(spec, **kwargs):
        calls.append((spec.name, kwargs))
        return FakeEncoder()

    monkeypatch.setattr(encoders, "SentenceTransformerEncoder", fake)
    corpus = {a["article_id"]: a for a in ARTICLES}
    first = data.load_index(corpus, "0" * 64, root=tmp_path, cache_dir=Path("cache"))
    second = data.load_index(corpus, "0" * 64, root=tmp_path, cache_dir=Path("cache"))
    assert calls == [("me5-large-instruct", {"device": "cpu", "precision": "fp32"})] * 2
    assert (first.from_cache, second.from_cache) == (False, True)
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 1


def test_shipped_vectors_are_used_only_when_they_match(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(encoders, "SentenceTransformerEncoder", lambda spec, **kw: FakeEncoder())
    corpus = {a["article_id"]: a for a in ARTICLES}
    data.load_index(corpus, "0" * 64, root=tmp_path)
    shipped = data.vectors_path("0" * 64, tmp_path / data.VECTORS_DIR)
    shipped.parent.mkdir(parents=True)
    data.vectors_path("0" * 64, tmp_path / data.CACHE_DIR).rename(shipped)
    assert data.load_index(corpus, "0" * 64, root=tmp_path).from_cache
    assert caplog.text == ""
    changed = {**corpus, "art-001": {**corpus["art-001"], "text": "fine"}}
    assert not data.load_index(changed, "0" * 64, root=tmp_path).from_cache
    assert "do not match" in caplog.text


def test_searcher_never_encodes_on_the_calling_thread():
    corpus = {a["article_id"]: a for a in ARTICLES}
    encoder = FakeEncoder()
    threads = []
    encode = encoder.encode_queries

    def recorded(texts):
        threads.append(threading.current_thread())
        return encode(texts)

    encoder.encode_queries = recorded
    find = data.searcher(DenseIndex(ARTICLES, encoder), corpus)
    assert [a["article_id"] for a, _ in find("annual leave")][0] == "art-002"
    find("fine")
    assert len(set(threads)) == 1
    assert threading.current_thread() not in threads


def test_examples_are_dev_questions():
    lines = data.read_lines(data.ROOT / "data" / "dev" / "dev_v1.jsonl")
    questions = {r["id"]: r for r in lines}
    assert data.example_questions() == [questions[i]["question"] for i in data.EXAMPLE_IDS]
    assert 4 <= len(data.EXAMPLE_IDS) <= 5
    assert "d022" not in data.EXAMPLE_IDS
    assert any(questions[i]["type"] == "unanswerable" for i in data.EXAMPLE_IDS)


def test_live_config_check(results):
    assert data.config_problems(results) == []
    gate = {**results.config["gate"], "min_verify": 0.5}
    changed = dataclasses.replace(results, config={**results.config, "gate": gate})
    [problem] = data.config_problems(changed)
    assert problem.startswith("gate.min_verify")


def test_data_imports_neither_gradio_nor_torch():
    code = (
        f"import sys; sys.path.insert(0, {str(DEMO)!r}); import data; "
        "assert 'gradio' not in sys.modules and 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
