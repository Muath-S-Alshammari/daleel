import importlib
import json
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_pipeline import FakeGenerator

from daleel.generation import saved
from daleel.generation.gate import MIN_VERIFY
from daleel.generation.prompt import REFUSAL
from daleel.generation.verify import Verification

DEMO = Path(__file__).resolve().parent.parent / "demo"
sys.path.insert(0, str(DEMO))
live = importlib.import_module("live")

QUESTION = "ما مدة التجربة؟"


def article(aid: str, number: int, text: str) -> dict:
    return {"article_id": aid, "number": number, "bis": False, "status": "in_force", "text": text}


CORPUS = {
    a["article_id"]: a
    for a in (
        article("art-053", 53, "مدة التجربة لا تزيد على تسعين يوماً"),
        article("art-054", 54, "لا يجوز وضع العامل تحت التجربة أكثر من مرة"),
        article("art-107", 107, "يدفع صاحب العمل أجراً إضافياً"),
    )
}
HITS = [(CORPUS["art-053"], 0.9), (CORPUS["art-054"], 0.8)]
IDS = ["art-053", "art-054"]
GOOD = "مدة التجربة لا تزيد على تسعين يوماً [المادة 53]"


class FakeVerifier:
    def __init__(self, score: float) -> None:
        self.score = score
        self.calls: list[tuple[str, list[str]]] = []

    def verify(self, question, articles) -> Verification:
        self.calls.append((question, [a["article_id"] for a in articles]))
        return Verification(self.score, 1.0, 0, 0.0)


class FakeModels:
    def __init__(self, reply: str, score: float = 0.99) -> None:
        self.generator = FakeGenerator(reply)
        self.verifier = FakeVerifier(score)


class Recorder:
    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result, self.error = result, error
        self.calls: list[tuple] = []

    def __call__(self, *args):
        self.calls.append(args)
        if self.error:
            raise self.error
        return self.result


def gpu(models):
    return lambda question, ids: live.safe_decide(question, ids, models, CORPUS)


def test_an_answer_that_passes_the_gate() -> None:
    models = FakeModels(GOOD)
    reply = live.ask(f"  {QUESTION} ", lambda q: HITS, gpu(models))
    assert (reply.status, reply.reason, reply.answer) == (live.ANSWERED, None, GOOD)
    assert reply.cited == ["art-053"]
    assert models.verifier.calls == [(QUESTION, ["art-053"])]
    assert live.as_json(reply, CORPUS) == {
        "status": "answered",
        "reason": None,
        "answer": GOOD,
        "cited_articles": [
            {"id": "art-053", "label": "المادة 53", "text": CORPUS["art-053"]["text"]}
        ],
        "retrieved": IDS,
    }


@pytest.mark.parametrize(
    ("draft", "reason"),
    [
        (REFUSAL, "model_refusal"),
        ("مدة التجربة تسعون يوماً", "no_citation"),
        ("مدة التجربة تسعون يوماً [المادة 53] [المادة 999]", "unparsed_or_unknown"),
        ("يدفع صاحب العمل أجراً إضافياً [المادة 107]", "outside_context"),
        ("مدة التجربة 75 يوماً [المادة 53]", "number_not_grounded"),
        ("كلام بعيد تماماً لا علاقة بينهما مطلقاً [المادة 53]", "low_support"),
    ],
)
def test_g1_to_g5_refuse_without_the_verifier(draft: str, reason: str) -> None:
    models = FakeModels(draft)
    reply = live.ask(QUESTION, lambda q: HITS, gpu(models))
    assert (reply.status, reply.reason, reply.answer) == (live.REFUSED, reason, REFUSAL)
    assert models.verifier.calls == []


def test_g6_refuses_and_the_draft_does_not_leave_the_gpu_call() -> None:
    decision = live.decide(QUESTION, IDS, FakeModels(GOOD, MIN_VERIFY - 0.01), CORPUS)
    assert decision == live.Decision(text=REFUSAL, cited=[], reason="low_verify")
    at_threshold = live.decide(QUESTION, IDS, FakeModels(GOOD, MIN_VERIFY), CORPUS)
    assert at_threshold.reason is None


@pytest.mark.parametrize(
    ("question", "reason"),
    [
        ("", live.EMPTY_QUESTION),
        (" \n", live.EMPTY_QUESTION),
        (None, live.EMPTY_QUESTION),
        (12, live.EMPTY_QUESTION),
        ("ا" * (live.MAX_QUESTION_CHARS + 1), live.LONG_QUESTION),
    ],
)
def test_a_bad_question_uses_neither_search_nor_gpu(question, reason: str) -> None:
    search, gpu_fn = Recorder(HITS), Recorder()
    reply = live.ask(question, search, gpu_fn)
    assert (reply.status, reply.reason) == (live.INVALID, reason)
    assert search.calls == gpu_fn.calls == []


def test_the_longest_allowed_question_is_answered() -> None:
    gpu_fn = Recorder(live.Decision(GOOD, ["art-053"], None))
    question = "ا" * live.MAX_QUESTION_CHARS
    assert live.ask(question, lambda q: HITS, gpu_fn).status == live.ANSWERED
    assert gpu_fn.calls == [(question, IDS)]


def zerogpu_error(*names: str) -> Exception:
    """An exception whose class and bases carry the names spaces.zero.errors uses."""
    base: type = Exception
    for name in reversed(names):
        base = type(name, (base,), {})
    return base("Try again in 1:00:00")


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (zerogpu_error("ZeroGPUQuotaExceeded", "ZeroGPUClientError"), live.QUOTA),
        (zerogpu_error("ZeroGPUPendingCreditsExceeded", "ZeroGPUClientError"), live.QUOTA),
        (zerogpu_error("ZeroGPUIllegalDuration", "ZeroGPUClientError"), live.QUOTA),
        (zerogpu_error("ZeroGPUQueueTimeout", "ZeroGPUClientError"), live.QUEUE_TIMEOUT),
        (zerogpu_error("ZeroGPUClientError"), live.QUEUE_TIMEOUT),
        (zerogpu_error("ZeroGPUTaskAborted", "ZeroGPUWorkerError"), live.GPU_ERROR),
        (RuntimeError("CUDA out of memory"), live.GPU_ERROR),
    ],
)
def test_a_failed_gpu_call_keeps_the_retrieved_articles(error: Exception, reason: str) -> None:
    reply = live.ask(QUESTION, lambda q: HITS, Recorder(error=error))
    assert (reply.status, reply.reason, reply.answer) == (live.ERROR, reason, None)
    assert reply.hits == HITS
    assert live.as_json(reply, CORPUS)["retrieved"] == IDS


def test_zerogpu_error_names_match_the_installed_package() -> None:
    errors = pytest.importorskip("spaces.zero.errors")
    assert all(issubclass(getattr(errors, n), Exception) for n in live.ZEROGPU_REASONS)
    inner = live.GpuError("ValueError at llm.py:1 in generate")
    task = errors.ZeroGPUTaskException("GpuError", inner, "trace")
    assert live.gpu_failure(task) == live.GPU_ERROR
    assert live.describe(task) == "ZeroGPUTaskException: ValueError at llm.py:1 in generate"


def test_without_models_the_articles_are_still_found() -> None:
    reply = live.ask(QUESTION, lambda q: HITS, None)
    assert (reply.status, reply.reason, reply.hits) == (live.UNAVAILABLE, live.NO_MODELS, HITS)


def test_errors_never_carry_question_or_answer_text(caplog) -> None:
    caplog.set_level(logging.DEBUG)
    models = FakeModels(GOOD)
    models.generator.generate = Recorder(error=ValueError(f"bad input {QUESTION} {GOOD}"))
    with pytest.raises(live.GpuError) as caught:
        live.safe_decide(QUESTION, IDS, models, CORPUS)
    assert str(caught.value).startswith("ValueError at test_live.py:")
    assert caught.value.__suppress_context__
    live.ask(QUESTION, lambda q: HITS, gpu(models))
    live.ask(QUESTION, lambda q: HITS, gpu(FakeModels(GOOD)))
    live.ask(QUESTION, lambda q: HITS, Recorder(error=RuntimeError(QUESTION)))
    live.ask(QUESTION, Recorder(error=RuntimeError(QUESTION)), None)
    assert "GPU call failed" in caplog.text and "search failed" in caplog.text
    assert QUESTION not in caplog.text
    assert "تسعين" not in caplog.text


def test_models_do_not_load_unless_asked(monkeypatch) -> None:
    monkeypatch.delenv(live.LOCAL_SWITCH, raising=False)
    monkeypatch.setattr(live, "LoadedModels", Recorder(error=AssertionError("loaded")))
    assert live.load_models(zero_gpu=False) is None


def test_a_failed_load_leaves_live_answering_off(monkeypatch) -> None:
    monkeypatch.setattr(live, "LoadedModels", Recorder(error=OSError("no such repo")))
    assert live.load_models(zero_gpu=True) is None


@pytest.mark.parametrize("zero_gpu", [True, False])
def test_the_capture_check_is_replaced_only_on_zerogpu(monkeypatch, zero_gpu: bool) -> None:
    original = Recorder(result=True)
    cuda = SimpleNamespace(is_current_stream_capturing=original)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    live.keep_driver_untouched(zero_gpu)
    assert (cuda.is_current_stream_capturing is not original) == zero_gpu
    assert cuda.is_current_stream_capturing() is not zero_gpu


@pytest.mark.parametrize("fixed", [True, False])
def test_encoding_reaches_the_driver_only_without_the_fix(monkeypatch, fixed: bool) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    # transformers swallows the error, so the calls are what shows that the driver was reached.
    driver = Recorder(error=RuntimeError("No CUDA GPUs are available"))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", driver)
    config = transformers.XLMRobertaConfig(
        vocab_size=32,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=16,
    )
    model = transformers.XLMRobertaModel(config).eval()
    assert model.config._attn_implementation == "sdpa"
    live.keep_driver_untouched(zero_gpu=fixed)
    with torch.inference_mode():
        model(
            input_ids=torch.tensor([[0, 5, 6, 2], [0, 7, 2, 1]]),
            attention_mask=torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
        )
    assert bool(driver.calls) is not fixed


def test_swapped_models_hold_one_at_a_time(monkeypatch) -> None:
    loads = []

    def load(role):
        loads.append(role)
        return role

    monkeypatch.setattr(saved, "SavedGenerator", load)
    monkeypatch.setattr(saved, "download", lambda role: None)
    monkeypatch.setattr(live, "Verifier", lambda model: model)
    monkeypatch.setattr(live, "free_gpu", lambda: None)
    models = live.SwappedModels()
    order = [models.generator, models.generator, models.verifier, models.generator]
    assert order == [saved.GENERATOR, saved.GENERATOR, saved.VERIFIER, saved.GENERATOR]
    assert loads == [saved.GENERATOR, saved.VERIFIER, saved.GENERATOR]


def test_saved_weights_must_come_from_the_evaluated_checkpoint() -> None:
    spec = saved.GENERATOR.spec
    saved.check_source({"model_id": spec.model_id, "revision": spec.revision}, spec)
    with pytest.raises(RuntimeError, match="expected"):
        saved.check_source({"model_id": spec.model_id, "revision": "0" * 40}, spec)
    saved.check_quantization({**saved.QUANTIZATION, "other": 1})
    with pytest.raises(RuntimeError, match="nf4|fp4"):
        saved.check_quantization({**saved.QUANTIZATION, "bnb_4bit_quant_type": "fp4"})


def test_saved_models_are_the_evaluated_pair() -> None:
    config = json.loads((DEMO.parent / "configs" / "final_eval.json").read_text(encoding="utf-8"))
    revisions = {g["model_id"]: g["revision"] for g in config["generators"]}
    for model in (saved.GENERATOR, saved.VERIFIER):
        assert revisions[model.spec.model_id] == model.spec.revision
    assert saved.VERIFIER.spec.model_id == config["verifier"]["model_id"]


def test_live_imports_neither_gradio_nor_torch() -> None:
    code = (
        f"import sys; sys.path.insert(0, {str(DEMO)!r}); import live; "
        "assert not {'gradio', 'torch', 'spaces'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
