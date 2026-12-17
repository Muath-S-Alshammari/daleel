from pathlib import Path

import pytest

from daleel.eval import golden
from daleel.generation import run

DATA = Path(__file__).parents[1] / "data"


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["d001"], golden.DEV),
        (["--set", "dev", "d001"], golden.DEV),
        (["--set", "golden", "q001"], golden.GOLDEN),
    ],
)
def test_set_defaults_to_dev(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], expected: golden.QuestionSet
) -> None:
    calls = []
    monkeypatch.setattr(run, "run", lambda *args: calls.append(args) or 0)
    assert run.main(argv) == 0
    assert calls[0][-1] == expected


def test_unknown_set_is_rejected() -> None:
    with pytest.raises(SystemExit):
        run.main(["--set", "test", "q001"])


def test_golden_ids_are_unknown_in_dev(capsys: pytest.CaptureFixture[str]) -> None:
    assert run.run(DATA, DATA / "unused", ["q001"], "", [], golden.DEV) == 1
    assert "unknown question ids ['q001'] in dev_v1" in capsys.readouterr().err
