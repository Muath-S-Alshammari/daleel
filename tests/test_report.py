import json
from pathlib import Path

import pytest

from daleel import report
from daleel.generation import llm, verify

ROOT = Path(__file__).parents[1]


def test_readme_matches_committed_results():
    text = (ROOT / report.README).read_text(encoding="utf-8")
    expected = report.fill(text, report.render(report.load(ROOT)))
    assert text == expected, "README.md is out of date: run uv run python -m daleel.report"


def test_check_fails_when_a_generated_section_is_edited(tmp_path, capsys):
    for path in ROOT.joinpath("results").rglob("*.json"):
        target = tmp_path / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    for path in (
        report.CONFIG,
        report.CORPUS_META,
        report.VERIFICATION,
        report.SOURCES,
        report.GOLDEN_META,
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


def test_default_generator_is_qwen_and_the_verifier_stays_allam():
    assert llm.DEFAULT_MODEL == "Qwen/Qwen3.5-9B"
    assert llm.DEFAULT_MODEL in llm.MODELS_BY_ID
    assert verify.MODEL_ID == "humain-ai/ALLaM-7B-Instruct-preview"
