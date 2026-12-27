import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from daleel.generation.pipeline import selected_retriever
from daleel.retrieval.chunks import chunk_articles, select_articles
from daleel.retrieval.dense import vectors_key
from daleel.retrieval.encoders import encoder_fingerprint

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
push_space = importlib.import_module("push_space")
summarize_smoke = importlib.import_module("summarize_smoke")

README = (ROOT / "space" / "README.md").read_text(encoding="utf-8")
PINS = (ROOT / "space" / "requirements.txt").read_text(encoding="utf-8")
CORPUS = (ROOT / push_space.CORPUS).read_bytes()


def write_vectors(path: Path, precision: str = "fp32", rows: int | None = None) -> Path:
    spec, chunk_tokens = selected_retriever()
    articles = [json.loads(line) for line in CORPUS.decode("utf-8").splitlines()]
    texts = chunk_articles(select_articles(articles), chunk_tokens).texts
    vectors = np.zeros((rows or len(texts), 4), dtype=np.float32)
    vectors[:, 0] = 1
    key = vectors_key(encoder_fingerprint(spec, precision), texts)
    np.savez(path, vectors=vectors, fingerprint=np.array(key))
    return path


def test_every_allowlisted_file_exists_and_is_clean():
    package = {n: (ROOT / s).read_bytes() for n, s in push_space.FILES.items()}
    assert push_space.text_problems(package) == []
    assert push_space.data_problems(package) == []


def test_the_package_has_exactly_the_modules_the_demo_imports():
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT / 'demo')!r}); import data, live; "
        "print(*(m for m in sys.modules if m.split('.')[0] == 'daleel'))"
    )
    done = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    src = ROOT / "src"
    imported = set()
    for name in done.stdout.split():
        path = src.joinpath(*name.split("."))
        path = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
        imported.add(path.relative_to(src / "daleel").as_posix())
    assert imported == set(push_space.MODULES)


def test_pins_agree_with_the_platform():
    assert push_space.pin_problems(PINS, README) == []


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("spaces==0.52.1", "spaces==0.53.0"),
        ("torch==2.13.0", "torch==2.15.0"),
        ("numpy==2.5.5", "numpy>=2"),
        ("numpy==2.5.5", "numpy==2.5.5\ngradio==6.33.0"),
    ],
)
def test_pin_conflicts_are_found(old, new):
    assert len(push_space.pin_problems(PINS.replace(old, new), README)) == 1


def test_wrong_sdk_version_is_found():
    assert push_space.pin_problems(PINS, README.replace("6.34.0", "6.33.0"))


def test_preload_matches_the_code():
    assert push_space.preload_problems(README) == []
    generator = push_space.saved.GENERATOR
    assert push_space.preload_problems(README.replace(generator.revision, "0" * 40))
    assert push_space.preload_problems(README.replace("tensor_hashes.json,", "", 1))


@pytest.mark.parametrize(
    "text",
    ["C:\\Projects\\x", "D:/data", "/home/someone/x", "hf_" + "a" * 30, "Bearer " + "x" * 20],
)
def test_local_paths_and_tokens_are_found(text):
    [problem] = push_space.text_problems({"a.py": f"ok\n{text}\n".encode()})
    assert "a.py" in problem and "near line 2" in problem


def test_plain_urls_are_allowed():
    assert push_space.text_problems({"a.md": b"https://huggingface.co/spaces/x"}) == []


def test_changed_data_is_found():
    package = {n: (ROOT / s).read_bytes() for n, s in push_space.FILES.items()}
    package["data/dev/dev_v1.jsonl"] += b"\n"
    [problem] = push_space.data_problems(package)
    assert "data/dev/dev_v1.jsonl" in problem


def test_vectors_must_match_corpus_and_encoder(tmp_path):
    good = write_vectors(tmp_path / "good.npz")
    assert push_space.vector_problems(good, CORPUS) == []
    [other_precision] = push_space.vector_problems(
        write_vectors(tmp_path / "fp16.npz", precision="fp16"), CORPUS
    )
    assert "was not made from this corpus" in other_precision
    first_only = CORPUS.splitlines(keepends=True)[0]
    assert push_space.vector_problems(good, first_only)
    [short] = push_space.vector_problems(write_vectors(tmp_path / "short.npz", rows=3), CORPUS)
    assert "3 vectors" in short


def test_stage_refuses_a_folder_with_files(tmp_path):
    push_space.stage({"a/b.txt": b"x"}, tmp_path / "new")
    assert (tmp_path / "new" / "a" / "b.txt").read_bytes() == b"x"
    with pytest.raises(ValueError, match="not empty"):
        push_space.stage({"c.txt": b"x"}, tmp_path / "new")


def test_a_dry_run_never_pushes(monkeypatch, capsys):
    monkeypatch.setattr(push_space, "read_package", lambda: {"README.md": b""})
    monkeypatch.setattr(push_space, "package_problems", lambda package: [])
    monkeypatch.setattr(push_space, "push", lambda *args: pytest.fail("pushed"))
    assert push_space.main([]) == 0
    assert "dry run" in capsys.readouterr().out


def test_push_stops_at_a_problem(monkeypatch):
    monkeypatch.setattr(push_space, "read_package", lambda: {"README.md": b""})
    monkeypatch.setattr(push_space, "package_problems", lambda package: ["bad"])
    monkeypatch.setattr(push_space, "push", lambda *args: pytest.fail("pushed"))
    assert push_space.main(["--push"]) == 1


def test_push_refuses_uncommitted_changes(monkeypatch, capsys):
    pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(push_space, "git", lambda *args: " M demo/app.py")
    assert push_space.push({}) == 1
    assert "not clean" in capsys.readouterr().out


class FakeHub:
    """The HfApi calls push makes. It has no method that changes visibility, so one would fail."""

    def __init__(self, private: bool | None) -> None:
        self.private = private  # None: the Space does not exist
        self.created: list[dict] = []
        self.commits: list[list[str]] = []

    def whoami(self):
        return {"name": push_space.OWNER}

    def space_info(self, repo_id):
        if self.private is None:
            raise LookupError(repo_id)
        return SimpleNamespace(private=self.private)

    def create_repo(self, repo_id, **options):
        self.created.append(options)
        self.private = options["private"]

    def create_commit(self, repo_id, *, repo_type, operations, commit_message):
        self.commits.append(operations)
        return SimpleNamespace(commit_url="url")

    def list_repo_files(self, repo_id, repo_type):
        return []

    def get_space_runtime(self, repo_id):
        return SimpleNamespace(requested_hardware=push_space.HARDWARE)


@pytest.fixture
def hub(monkeypatch):
    """push() against a FakeHub, without huggingface_hub, a login or the network."""

    def install(private: bool | None) -> FakeHub:
        api = FakeHub(private)
        module, errors = ModuleType("huggingface_hub"), ModuleType("huggingface_hub.errors")
        module.HfApi = lambda: api
        module.CommitOperationAdd = lambda name, data: name
        module.SpaceHardware = str
        errors.RepositoryNotFoundError = LookupError
        monkeypatch.setitem(sys.modules, "huggingface_hub", module)
        monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
        monkeypatch.setattr(push_space, "git", lambda *args: "" if "status" in args else "abc1234")
        return api

    return install


@pytest.mark.parametrize("allow_public", [False, True])
def test_a_new_space_is_always_private(hub, allow_public):
    api = hub(None)
    assert push_space.push({"a.py": b""}, allow_public) == 0
    assert [options["private"] for options in api.created] == [True]
    assert api.commits == [["a.py"]]


@pytest.mark.parametrize("allow_public", [False, True])
def test_a_private_space_is_updated_and_stays_private(hub, allow_public):
    api = hub(True)
    assert push_space.push({"a.py": b""}, allow_public) == 0
    assert (api.private, api.created, api.commits) == (True, [], [["a.py"]])


def test_a_public_space_is_refused_by_default(hub, capsys):
    api = hub(False)
    assert push_space.push({"a.py": b""}) == 1
    assert (api.private, api.created, api.commits) == (False, [], [])
    assert "--allow-public" in capsys.readouterr().out


def test_a_public_space_is_updated_with_the_flag_and_stays_public(hub):
    api = hub(False)
    assert push_space.push({"a.py": b""}, allow_public=True) == 0
    assert (api.private, api.created, api.commits) == (False, [], [["a.py"]])


@pytest.mark.parametrize(
    ("argv", "allowed"), [(["--push"], False), (["--push", "--allow-public"], True)]
)
def test_the_flag_reaches_push(monkeypatch, argv, allowed):
    calls = []
    monkeypatch.setattr(push_space, "read_package", lambda: {"README.md": b""})
    monkeypatch.setattr(push_space, "package_problems", lambda package: [])
    monkeypatch.setattr(push_space, "push", lambda package, allow: calls.append(allow) or 0)
    assert push_space.main(argv) == 0
    assert calls == [allowed]


def test_the_flag_needs_push():
    with pytest.raises(SystemExit):
        push_space.main(["--allow-public"])


def test_g6_counts_leave_out_cases_without_a_score():
    results = [
        {"g6_score": score, "comparison": {"g6_identical": identical}}
        for score, identical in ((0.9, True), (0.8, False), (None, True))
    ]
    report = {"cases": 3, "same_as_reference": {"text_identical": 3, "g6_identical": 2}}
    assert summarize_smoke.with_g6_counts(report, results) == {
        "cases": 3,
        "same_as_reference": {"text_identical": 3, "g6_identical": 1},
        "g6_cases": 2,
    }


def test_smoke_summary_is_the_six_case_run_without_texts_or_paths():
    text = (ROOT / "docs" / "zerogpu_smoke.json").read_text(encoding="utf-8")
    summary = json.loads(text)
    assert summary["summary"]["completed"] == summary["summary"]["cases"] == len(summary["cases"])
    for case in summary["cases"]:
        comparison = case["comparison"]
        assert comparison["text_identical"] and comparison["decision_identical"]
        assert comparison["citations_identical"]
        assert "output" not in case
    scored = [c for c in summary["cases"] if c["g6_score"] is not None]
    identical = sum(c["comparison"]["g6_abs_diff"] == 0 for c in scored)
    assert summary["summary"]["g6_cases"] == len(scored) == 5
    assert summary["summary"]["same_as_reference"]["g6_identical"] == identical
    for role, model in (
        ("generator", push_space.saved.GENERATOR),
        ("verifier", push_space.saved.VERIFIER),
    ):
        assert summary["models"][role]["revision"] == model.revision
    assert push_space.text_problems({"zerogpu_smoke.json": text.encode()}) == []
