import copy
import json
from pathlib import Path

import pytest

from daleel.eval import final, golden, retrieval
from daleel.generation.prompt import REFUSAL

ROOT = Path(__file__).parents[1]
DATA = ROOT / "data"
CONFIG = json.loads((ROOT / "configs" / "final_eval.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def dev() -> retrieval.Inputs:
    return retrieval.load_inputs(DATA, golden.DEV)


@pytest.mark.parametrize("qset", [golden.DEV, golden.GOLDEN])
def test_committed_config_matches_code_and_data(qset: golden.QuestionSet) -> None:
    paths = golden.Paths(DATA, qset)
    sha = golden.sha256_hex(paths.questions.read_bytes())
    corpus_sha = json.loads(paths.meta.read_text(encoding="utf-8"))["labor_law_sha256"]
    assert final.config_problems(CONFIG, qset, sha, corpus_sha) == []


def test_config_differences_are_reported(dev: retrieval.Inputs) -> None:
    changed = copy.deepcopy(CONFIG)
    changed["gate"]["min_verify"] = 0.9
    changed["retriever"]["top_k"] = 10
    changed["generators"][1]["revision"] = "main"
    found = final.config_problems(changed, golden.DEV, dev.sha256, dev.corpus_sha256)
    assert [p.split(":")[0] for p in found] == [
        "generators.qwen.revision",
        "retriever.top_k",
        "gate.min_verify",
    ]
    del changed["verifier"]
    assert "config is missing or misshapes 'verifier'" in final.config_problems(
        changed, golden.DEV, dev.sha256, dev.corpus_sha256
    )


def test_generator_problems() -> None:
    entry = CONFIG["generators"][0]
    info = {
        "revision": entry["revision"],
        "decoding": "greedy",
        "max_new_tokens": 300,
        "quantization": CONFIG["decoding"]["quantization"],
    }
    assert final.generator_problems(entry, CONFIG["decoding"], info) == []
    assert final.generator_problems(entry, CONFIG["decoding"], {**info, "max_new_tokens": 200}) == [
        "allam: loaded max_new_tokens 200, config has 300"
    ]


def test_dev_jobs(dev: retrieval.Inputs) -> None:
    jobs, not_applicable = final.make_jobs(dev.records, CONFIG["perturbation_types"])
    variants = [j.variant for j in jobs]
    assert variants.count("original") == 27
    assert variants.count("twin") == 18
    assert {t: len(ids) for t, ids in not_applicable.items()} == {
        "hamza_alef": 1,
        "ta_marbuta": 3,
        "diacritics": 0,
    }
    perturbed = [j for j in jobs if j.variant.startswith(final.PERTURBED)]
    assert len(perturbed) == 19 * 3 - 4
    by_id = {q.id: q for q in dev.records}
    for job in perturbed:
        assert job.question.type == golden.ANSWERABLE
        assert job.question.question != by_id[job.question.id].question
        assert job.exclude == ()


def question(qid: str, qtype: str, amended: bool | None = None, twin: bool | None = None):
    answerable = qtype == golden.ANSWERABLE
    return golden.Question(
        line=1,
        id=qid,
        type=qtype,
        question=f"سؤال {qid}",
        gold_articles=("art-016",) if answerable else (),
        key_facts=(golden.KeyFact(("سبعة أيام", "7 أيام")),) if answerable else (),
        present=frozenset(),
        amended=amended,
        twin=twin,
    )


CORPUS = {
    "art-016": {
        "article_id": "art-016",
        "number": 16,
        "bis": False,
        "status": "in_force",
        "text": "على صاحب العمل أن يبلغ مكتب العمل باسم المدير خلال سبعة أيام.",
    },
    "art-091": {
        "article_id": "art-091",
        "number": 91,
        "bis": False,
        "status": "in_force",
        "text": "يرد صاحب العمل ما اقتطع خلال سبعة أيام.",
    },
}
QUESTIONS = {
    "d001": question("d001", golden.ANSWERABLE, amended=True, twin=True),
    "d002": question("d002", golden.ANSWERABLE, amended=False, twin=True),
    "d003": question("d003", golden.UNANSWERABLE),
}
GOOD = "يبلغ خلال سبعة أيام [المادة 16]."
WRONG_ARTICLE = "يرد خلال سبعة أيام [المادة 91]."


def record(qid: str, variant: str, output: str, context: list[str]) -> dict:
    return {
        "id": qid,
        "variant": variant,
        "question": f"سؤال {qid}",
        "context": context,
        "output": output,
    }


def scored(outputs: dict[tuple[str, str], str]):
    contexts = {"d002": ["art-091"]}
    records = [
        record(qid, variant, text, contexts.get(qid, ["art-016", "art-091"]))
        for (qid, variant), text in outputs.items()
    ]
    return final.outcomes(records, QUESTIONS, CORPUS, [None] * len(records))


ALLAM = {
    ("d001", "original"): GOOD,
    ("d001", "twin"): REFUSAL,
    ("d002", "original"): WRONG_ARTICLE,
    ("d002", "twin"): WRONG_ARTICLE,
    ("d003", "original"): REFUSAL,
    ("d001", "perturbed_hamza_alef"): GOOD,
    ("d001", "perturbed_diacritics"): "يبلغ خلال سبعة أيام.",
}


def test_record_sets_and_metrics() -> None:
    found, _ = scored(ALLAM)
    sets = final.record_sets(found, CONFIG["perturbation_types"])
    assert {k: (want, [(o.id, o.variant) for o in group]) for k, (want, group) in sets.items()} == {
        "answerable": ("answer", [("d001", "original"), ("d002", "original")]),
        "answerable_amended": ("answer", [("d001", "original")]),
        "answerable_not_amended": ("answer", [("d002", "original")]),
        "unanswerable": ("refuse", [("d003", "original")]),
        "twins": ("refuse", [("d001", "twin")]),
        "should_refuse": ("refuse", [("d003", "original"), ("d001", "twin")]),
        "perturbations": (
            "answer",
            [("d001", "perturbed_hamza_alef"), ("d001", "perturbed_diacritics")],
        ),
        "perturbations_hamza_alef": ("answer", [("d001", "perturbed_hamza_alef")]),
        "perturbations_ta_marbuta": ("answer", []),
        "perturbations_diacritics": ("answer", [("d001", "perturbed_diacritics")]),
    }
    answerable = final.set_metrics(*sets["answerable"])
    assert {k: (m["hits"], m["n"]) for k, m in answerable.items()} == {
        "correct": (1, 2),
        "answered": (2, 2),
        "citation_accuracy": (1, 2),
        "key_fact_accuracy": (2, 2),
    }
    assert answerable["correct"]["ci95"] == [round(x, 6) for x in retrieval.wilson(1, 2)]
    perturbations = final.set_metrics(*sets["perturbations"])
    assert (perturbations["correct"]["hits"], perturbations["answered"]["hits"]) == (1, 1)
    assert final.set_metrics(*sets["should_refuse"]) == {"correctly_refused": final.rate(2, 2)}
    empty = final.set_metrics(*sets["perturbations_ta_marbuta"])
    assert empty["correct"] == {"hits": 0, "n": 0, "value": None, "ci95": [0.0, 1.0]}


def test_excluded_twin_and_gate_reasons() -> None:
    found, rows = scored(ALLAM)
    twin = next(o for o in found if (o.id, o.variant) == ("d002", "twin"))
    assert twin.excluded == "original had no gold article in context"
    reasons = final.gate_reasons(found)
    assert reasons["model_refusal"] == {"answer": 0, "refuse": 2}
    assert reasons["no_citation"] == {"answer": 1, "refuse": 0}
    assert reasons["answered"] == {"answer": 3, "refuse": 0}
    assert set(reasons) == {
        "model_refusal",
        "no_citation",
        "unparsed_or_unknown",
        "outside_context",
        "number_not_grounded",
        "low_support",
        "low_verify",
        "answered",
    }
    assert final.stages(rows)["g1_g6"] == {
        "correctly_refused": "2/2",
        "correct": "1/2",
        "answered": "2/2",
    }


def test_mcnemar_pairs_only_questions_as_written() -> None:
    allam, _ = scored(ALLAM)
    qwen, _ = scored(
        {
            ("d001", "original"): WRONG_ARTICLE,
            ("d002", "original"): REFUSAL,
            ("d003", "original"): GOOD,
            ("d001", "perturbed_hamza_alef"): WRONG_ARTICLE,
        }
    )
    result = final.compare_models(allam, qwen, "allam", "qwen")
    assert result == {
        "a": "allam",
        "b": "qwen",
        "test": "exact McNemar, two-sided",
        "pairs": 3,
        "a_correct": 2,
        "b_correct": 0,
        "a_only": 2,
        "b_only": 0,
        "p_value": 0.5,
    }


def test_output_paths() -> None:
    out = Path("out")
    assert final.output_paths(out, golden.GOLDEN, "allam") == (
        out / "final_allam.json",
        out / "final_allam.jsonl",
    )
    assert final.output_paths(out, golden.DEV, "qwen") == (
        out / "final_dev_qwen.json",
        out / "final_dev_qwen.jsonl",
    )
    assert final.OUTPUT_DIRS["dev"] == Path("runs")
    assert final.OUTPUT_DIRS["golden"] == Path("results") / "generation"


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--set", "golden"], "add --confirm-final"),
        (["--set", "dev", "--confirm-final"], "only for --set golden"),
    ],
)
def test_golden_needs_confirmation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv, message: str
) -> None:
    monkeypatch.setattr(final, "run", lambda *args: pytest.fail("must not run"))
    assert final.main(argv) == 2
    assert message in capsys.readouterr().err


def test_set_is_required() -> None:
    with pytest.raises(SystemExit):
        final.main([])


@pytest.mark.parametrize(
    ("argv", "qset", "output_dir"),
    [
        (["--set", "dev"], golden.DEV, Path("runs")),
        (["--set", "golden", "--confirm-final"], golden.GOLDEN, Path("results") / "generation"),
    ],
)
def test_main_routes_each_set_to_its_output(
    monkeypatch: pytest.MonkeyPatch, argv, qset: golden.QuestionSet, output_dir: Path
) -> None:
    calls = []
    monkeypatch.setattr(final, "run", lambda *args: calls.append(args) or 0)
    assert final.main(argv) == 0
    assert calls[0][3] == qset and calls[0][4] == output_dir


def test_existing_golden_result_is_not_overwritten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "final_qwen.json").write_text("{}", encoding="utf-8")
    config = ROOT / "configs" / "final_eval.json"
    assert final.run(config, DATA, tmp_path, golden.GOLDEN, tmp_path) == 1
    assert "the golden run is done once" in capsys.readouterr().err


def test_config_mismatch_stops_the_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    changed = copy.deepcopy(CONFIG)
    changed["gate"]["min_support"] = 0.5
    path = tmp_path / "config.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    assert final.run(path, DATA, tmp_path, golden.DEV, tmp_path) == 1
    assert "gate.min_support: config has 0.5" in capsys.readouterr().err
