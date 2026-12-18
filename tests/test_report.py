import json
from pathlib import Path

import pytest

from daleel import report
from daleel.eval import golden
from daleel.generation import llm, verify

ROOT = Path(__file__).parents[1]


def test_readme_matches_committed_results():
    text = (ROOT / report.README).read_text(encoding="utf-8")
    expected = report.fill(text, report.render(report.load(ROOT)))
    assert text == expected, "README.md is out of date: run uv run python -m daleel.report"


def test_check_fails_when_a_generated_section_is_edited(tmp_path, capsys):
    for path in ROOT.joinpath("results").rglob("*.json*"):
        target = tmp_path / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    for path in (
        report.CONFIG,
        report.CORPUS_META,
        report.VERIFICATION,
        report.SOURCES,
        report.GOLDEN_META,
        report.GOLDEN_QUESTIONS,
        report.CORPUS,
        report.DEV_META,
        report.DEV_SUMMARY,
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes((ROOT / path).read_bytes())
    readme = (ROOT / report.README).read_text(encoding="utf-8")
    (tmp_path / report.README).write_text(readme, encoding="utf-8")
    assert report.main(["--check", "--root", str(tmp_path)]) == 0

    edited = readme.replace("58/77 0.75", "60/77 0.78", 1)
    assert edited != readme
    (tmp_path / report.README).write_text(edited, encoding="utf-8")
    assert report.main(["--check", "--root", str(tmp_path)]) == 1
    assert report.main(["--root", str(tmp_path)]) == 0
    assert (tmp_path / report.README).read_text(encoding="utf-8") == readme
    capsys.readouterr()


def test_fill_replaces_only_between_markers():
    begin, end = report.BEGIN.format("x"), report.END.format("x")
    text = f"head\n{begin}\nold\n{end}\ntail\n"
    assert report.fill(text, {"x": "new\n"}) == f"head\n{begin}\nnew\n{end}\ntail\n"


@pytest.mark.parametrize(
    "text",
    [
        "no markers\n",
        f"{report.BEGIN.format('x')}\n{report.BEGIN.format('x')}\n{report.END.format('x')}\n",
        f"{report.END.format('x')}\n{report.BEGIN.format('x')}\n",
    ],
)
def test_fill_rejects_missing_repeated_or_reversed_markers(text):
    with pytest.raises(report.ReportError):
        report.fill(text, {"x": "new\n"})


FACT = "مائة وثمانين"


def question(qid):
    return golden.Question(
        line=1,
        id=qid,
        type=golden.ANSWERABLE,
        question=qid,
        gold_articles=("art-053",),
        key_facts=(golden.KeyFact(any_of=(FACT,)),),
        present=frozenset(),
    )


def record(qid, variant, output=FACT):
    return {"id": qid, "variant": variant, "output": output}


def outcome(qid, variant, expected, reason, correct, cited=("art-053",)):
    return {
        "id": qid,
        "variant": variant,
        "expected": expected,
        "answered": reason is None,
        "correct": correct,
        "reason": reason,
        "cited": list(cited),
    }


def pair(qid, variant, expected, reason, correct, output=FACT, cited=("art-053",)):
    return record(qid, variant, output), outcome(qid, variant, expected, reason, correct, cited)


# Each kind has its own ids. In each, the expected pick is listed after a higher matching id, and
# every lower id fails exactly one condition of the rule.
PAIRS = [
    # answered: q11 was not correct.
    pair("q13", "original", "answer", None, True),
    pair("q12", "original", "answer", None, True),
    pair("q11", "original", "answer", None, False),
    # twin: q21 was answered.
    pair("q23", "twin", "refuse", "model_refusal", True),
    pair("q22", "twin", "refuse", "model_refusal", True),
    pair("q21", "twin", "refuse", None, False),
    # catch: G4 comes before G3, G1 and G6 whatever the id, then the lower id among G4 wins; q30
    # is a model refusal and q37 a should-answer record, neither a catch.
    pair("q36", "original", "refuse", "number_not_grounded", True),
    pair("q35", "original", "refuse", "number_not_grounded", True),
    pair("q34", "original", "refuse", "outside_context", True),
    pair("q33", "original", "refuse", "no_citation", True),
    pair("q32", "original", "refuse", "low_verify", True),
    pair("q31", "original", "answer", "number_not_grounded", False, output="غير ذلك"),
    pair("q30", "original", "refuse", "model_refusal", True),
    # cost: q41 misses the key fact, q40 cites no gold article, q39 is a perturbed writing.
    pair("q43", "original", "answer", "low_verify", False),
    pair("q42", "original", "answer", "number_not_grounded", False),
    pair("q41", "original", "answer", "low_verify", False, output="غير ذلك"),
    pair("q40", "original", "answer", "low_verify", False, cited=()),
    pair("q39", "perturbed_diacritics", "answer", "low_verify", False),
]


def test_choose_takes_the_lowest_matching_question_id():
    records, outcomes = [r for r, _ in PAIRS], [o for _, o in PAIRS]
    questions = {r["id"]: question(r["id"]) for r in records}
    chosen = report.choose(records, outcomes, questions)
    assert {kind: (r["id"], r["variant"]) for kind, (r, _) in chosen.items()} == {
        "answered": ("q12", "original"),
        "twin": ("q22", "twin"),
        "catch": ("q35", "original"),
        "cost": ("q42", "original"),
    }


def test_ungrounded_numbers_rerun_must_agree_with_the_stored_reason():
    inp = report.load(ROOT)
    name = report.default_name(inp.config)
    r, o = report.choose(inp.default_records, inp.finals[name]["records"], inp.questions)["catch"]
    assert o["reason"] == "number_not_grounded"
    assert report.ungrounded_numbers(r, o, inp.articles)
    with pytest.raises(report.ReportError):
        report.ungrounded_numbers(r, {**o, "reason": "low_support"}, inp.articles)


def test_choose_fails_when_a_kind_has_no_record():
    r, o = record("q001", "original"), outcome("q001", "original", "answer", None, True)
    with pytest.raises(report.ReportError):
        report.choose([r], [o], {"q001": question("q001")})


def test_raw_correct_reproduces_the_stored_before_gate_counts():
    inp = report.load(ROOT)
    name = report.default_name(inp.config)
    outcomes = {(o["id"], o["variant"]): o for o in inp.finals[name]["records"]}
    hits = sum(
        report.raw_correct(r, o, inp.questions[r["id"]])
        for r in inp.default_records
        if r["variant"] == "original"
        and (o := outcomes[(r["id"], r["variant"])])["expected"] == "answer"
    )
    assert f"{hits}/77" == inp.finals[name]["stages"]["before_gate"]["correct"]


def test_stage_counts_use_the_stored_wilson_interval():
    stored = {"hits": 58, "n": 77, "value": 0.753247, "ci95": [0.646466, 0.835959]}
    assert report.fraction("58/77") == report.rate(stored) == "58/77 0.75 [0.65, 0.84]"


def test_snapshot_dev_copies_comparison_and_stages(tmp_path):
    config = {"generators": [{"name": "a"}, {"name": "b"}]}
    (tmp_path / report.CONFIG).parent.mkdir(parents=True)
    (tmp_path / report.CONFIG).write_text(json.dumps(config), encoding="utf-8")
    comparison = {"a": "a", "b": "b", "pairs": 2, "a_only": 0, "b_only": 1, "p_value": 1.0}
    (tmp_path / report.RUNS).mkdir()
    for name in ("a", "b"):
        run = {
            "set": "dev_v1",
            "questions_sha256": "q",
            "config_sha256": "c",
            "comparison": comparison,
            "stages": {"g1_g6": {"correct": f"{name}/1"}},
        }
        (tmp_path / report.RUNS / f"final_dev_{name}.json").write_text(
            json.dumps(run), encoding="utf-8"
        )
    out = report.snapshot_dev(tmp_path)
    assert out["comparison"] == comparison
    assert out["stages"] == {"a": {"g1_g6": {"correct": "a/1"}}, "b": {"g1_g6": {"correct": "b/1"}}}
    assert out["sources"]["a"]["path"] == "runs/final_dev_a.json"
    assert len(out["sources"]["b"]["sha256"]) == 64


def test_snapshot_dev_rejects_runs_that_disagree(tmp_path):
    config = {"generators": [{"name": "a"}, {"name": "b"}]}
    (tmp_path / report.CONFIG).parent.mkdir(parents=True)
    (tmp_path / report.CONFIG).write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / report.RUNS).mkdir()
    for name, sha in (("a", "q1"), ("b", "q2")):
        run = {
            "set": "dev_v1",
            "questions_sha256": sha,
            "config_sha256": "c",
            "comparison": {},
            "stages": {},
        }
        (tmp_path / report.RUNS / f"final_dev_{name}.json").write_text(
            json.dumps(run), encoding="utf-8"
        )
    with pytest.raises(report.ReportError):
        report.snapshot_dev(tmp_path)


def test_display_names_are_short_and_unknown_models_fail():
    assert report.short("Qwen/Qwen3.5-9B") == "Qwen"
    assert report.short("humain-ai/ALLaM-7B-Instruct-preview") == "ALLaM"
    with pytest.raises(report.ReportError):
        report.short("org/unknown-model")


def test_short_configs_keep_full_names_when_families_collide():
    assert report.short_configs("me5-large-instruct", "bm25-prefix") == ("me5", "bm25")
    assert report.short_configs("bm25-plain", "bm25-prefix") == ("bm25-plain", "bm25-prefix")


def test_default_generator_is_qwen_and_the_verifier_stays_allam():
    assert llm.DEFAULT_MODEL == "Qwen/Qwen3.5-9B"
    assert llm.DEFAULT_MODEL in llm.MODELS_BY_ID
    assert verify.MODEL_ID == "humain-ai/ALLaM-7B-Instruct-preview"
