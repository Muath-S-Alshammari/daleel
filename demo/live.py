"""Live answering for the demo: checks, retrieval, one GPU call and its failures. No Gradio here.

The decision is made by the code the final evaluation ran: daleel.generation.pipeline.answer,
then G1-G5 and G6 through daleel.generation.rescore and daleel.generation.gate.

Models load only on ZeroGPU, or on a local GPU with DALEEL_LIVE=1. Anywhere else, or when loading
fails, load_models returns None and the page says that live answering is unavailable.

Question and answer text is never logged. Exception messages can quote their input, so errors are
logged as a type and a code location (describe), also inside the GPU worker, whose tracebacks the
spaces package prints.
"""

import logging
import os
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from daleel.generation import rescore, saved
from daleel.generation.citations import label_index
from daleel.generation.gate import verify_gate
from daleel.generation.pipeline import Generator, answer
from daleel.generation.prompt import label
from daleel.generation.run import free_gpu
from daleel.generation.verify import Verifier

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 500
LOCAL_SWITCH = "DALEEL_LIVE"
# The two models peaked at 12.4 GiB reserved in the ZeroGPU smoke test (docs/zerogpu_smoke.json).
BOTH_MODELS_BYTES = 14 * 2**30

ANSWERED = "answered"
REFUSED = "refused"
INVALID = "invalid"
UNAVAILABLE = "unavailable"
ERROR = "error"

# Reason codes besides the gate's own (daleel.generation.gate).
EMPTY_QUESTION = "empty_question"
LONG_QUESTION = "question_too_long"
NO_MODELS = "live_unavailable"
SEARCH_FAILED = "search_failed"
QUOTA = "quota_exceeded"
QUEUE_TIMEOUT = "queue_timeout"
GPU_ERROR = "gpu_error"
FAILURES = (
    EMPTY_QUESTION,
    LONG_QUESTION,
    NO_MODELS,
    SEARCH_FAILED,
    QUOTA,
    QUEUE_TIMEOUT,
    GPU_ERROR,
)
# Exception classes of spaces.zero.errors by name, most specific first in every MRO. An illegal
# duration means the visitor's allowance is below the requested seconds. The plain client error is
# "No GPU was available".
ZEROGPU_REASONS = {
    "ZeroGPUQuotaExceeded": QUOTA,
    "ZeroGPUPendingCreditsExceeded": QUOTA,
    "ZeroGPUIllegalDuration": QUOTA,
    "ZeroGPUQueueTimeout": QUEUE_TIMEOUT,
    "ZeroGPUClientError": QUEUE_TIMEOUT,
}

Article = Mapping[str, Any]
Corpus = Mapping[str, Article]
Hits = Sequence[tuple[Article, float]]


class Models(Protocol):
    @property
    def generator(self) -> Generator: ...

    @property
    def verifier(self) -> Verifier: ...


@dataclass(frozen=True)
class Decision:
    """What leaves the GPU call. A rejected draft and its citations stay behind."""

    text: str
    cited: list[str]
    reason: str | None


@dataclass(frozen=True)
class Reply:
    status: str
    reason: str | None = None
    answer: str | None = None
    cited: list[str] = field(default_factory=list)
    hits: Hits = ()


GpuFn = Callable[[str, list[str]], Decision]


class GpuError(RuntimeError):
    """An error inside the GPU call, reduced to its description."""


def describe(exc: BaseException) -> str:
    """Type and origin of an error, without its message."""
    if isinstance(exc, GpuError):
        return str(exc)
    inner = getattr(exc, "exception", None)
    if isinstance(inner, GpuError):
        return f"{type(exc).__name__}: {inner}"
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return type(exc).__name__
    last = frames[-1]
    return f"{type(exc).__name__} at {Path(last.filename).name}:{last.lineno} in {last.name}"


def decide(question: str, article_ids: Sequence[str], models: Models, corpus: Corpus) -> Decision:
    """Generate from the articles and apply G1-G6."""
    articles = [corpus[a] for a in article_ids]
    record = {
        "question": question,
        **answer(question, articles, models.generator, label_index(corpus.values())),
    }
    [verdict] = rescore.g1_g5([record], corpus)
    if verdict.answered:
        [check] = rescore.verify_answered(models.verifier, [record], [verdict], corpus)
        verdict = verify_gate(verdict, check.score)
    return Decision(
        text=verdict.final, cited=verdict.cited if verdict.answered else [], reason=verdict.reason
    )


def safe_decide(
    question: str, article_ids: Sequence[str], models: Models, corpus: Corpus
) -> Decision:
    """decide for the GPU worker: an error leaves it without its message."""
    try:
        return decide(question, article_ids, models, corpus)
    except Exception as exc:
        raise GpuError(describe(exc)) from None


def question_problem(question: Any) -> str | None:
    if not isinstance(question, str) or not question.strip():
        return EMPTY_QUESTION
    return LONG_QUESTION if len(question) > MAX_QUESTION_CHARS else None


def gpu_failure(exc: BaseException) -> str:
    names = [c.__name__ for c in type(exc).__mro__]
    return next((ZEROGPU_REASONS[n] for n in names if n in ZEROGPU_REASONS), GPU_ERROR)


def respond(question: Any, search_fn: Callable[[str], Hits], gpu_fn: GpuFn | None) -> Reply:
    problem = question_problem(question)
    if problem:
        return Reply(INVALID, problem)
    question = question.strip()
    try:
        hits = search_fn(question)
    except Exception as exc:
        logger.error("search failed: %s", describe(exc))
        return Reply(ERROR, SEARCH_FAILED)
    if gpu_fn is None:
        return Reply(UNAVAILABLE, NO_MODELS, hits=hits)
    try:
        decision = gpu_fn(question, [a["article_id"] for a, _ in hits])
    except Exception as exc:
        reason = gpu_failure(exc)
        logger.error("GPU call failed, %s: %s", reason, describe(exc))
        return Reply(ERROR, reason, hits=hits)
    status = REFUSED if decision.reason else ANSWERED
    return Reply(status, decision.reason, decision.text, decision.cited, hits)


def ask(question: Any, search_fn: Callable[[str], Hits], gpu_fn: GpuFn | None) -> Reply:
    start = time.perf_counter()
    reply = respond(question, search_fn, gpu_fn)
    seconds = time.perf_counter() - start
    logger.info("ask: %s, reason %s, %.1fs", reply.status, reply.reason, seconds)
    return reply


def as_json(reply: Reply, corpus: Corpus) -> dict[str, Any]:
    """The response of the ask endpoint."""
    return {
        "status": reply.status,
        "reason": reply.reason,
        "answer": reply.answer,
        "cited_articles": [
            {"id": a, "label": label(corpus[a]), "text": corpus[a]["text"]} for a in reply.cited
        ],
        "retrieved": [a["article_id"] for a, _ in reply.hits],
    }


class LoadedModels:
    """Both models on the GPU, as on ZeroGPU."""

    def __init__(self) -> None:
        self.generator = saved.SavedGenerator(saved.GENERATOR)
        self.verifier = Verifier(saved.SavedGenerator(saved.VERIFIER))


class SwappedModels:
    """One model on the GPU at a time, for a local GPU that cannot hold both."""

    def __init__(self) -> None:
        saved.download(saved.VERIFIER)
        self.role: saved.SavedModel | None = None
        self.loaded: saved.SavedGenerator | None = None
        self.load(saved.GENERATOR)

    def load(self, role: saved.SavedModel) -> saved.SavedGenerator:
        if self.loaded is None or self.role != role:
            self.loaded = None
            free_gpu()
            self.loaded = saved.SavedGenerator(role)
            self.role = role
        return self.loaded

    @property
    def generator(self) -> saved.SavedGenerator:
        return self.load(saved.GENERATOR)

    @property
    def verifier(self) -> Verifier:
        return Verifier(self.load(saved.VERIFIER))


def keep_driver_untouched(zero_gpu: bool) -> None:
    """On ZeroGPU, keep the main process, which has no GPU, from initializing the CUDA driver.

    transformers calls torch.cuda.is_current_stream_capturing on every encode, also on CPU.
    ZeroGPU's emulation does not cover it, so the real driver fails to initialize and every forked
    GPU worker inherits the failure. The demo never captures CUDA graphs, so False is always right.
    """
    if not zero_gpu:
        return
    import torch

    torch.cuda.is_current_stream_capturing = lambda: False


def load_models(zero_gpu: bool) -> Models | None:
    """The live models, or None when this machine does not run them."""
    if not zero_gpu and os.environ.get(LOCAL_SWITCH) != "1":
        logger.info("live answering is off: not on ZeroGPU and %s is not 1", LOCAL_SWITCH)
        return None
    try:
        if zero_gpu:
            return LoadedModels()
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        fits = torch.cuda.get_device_properties(0).total_memory >= BOTH_MODELS_BYTES
        return LoadedModels() if fits else SwappedModels()
    except Exception:
        # No question exists yet, so the full error is safe to log.
        logger.exception("live answering is unavailable: the models did not load")
        return None
