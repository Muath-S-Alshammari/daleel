"""Data behind the Daleel demo: the final golden evaluation and article search. No Gradio here.

Outcomes are recomputed from the raw records in results/generation/final_<name>.jsonl with
daleel.eval.final, against the golden questions and corpus the results were scored on. G6 uses
the verifier scores stored in final_<name>.json, so no model runs. Headline numbers are read from
final_<name>.json as written.

Search uses the retriever of configs/final_eval.json through daleel.retrieval, on CPU in fp32.
Article vectors are computed once and cached under .cache/demo; the Space package ships that file
in data/vectors. Vectors are used only when their sha256 key, over the encoder's model, revision
and precision and every indexed text, matches; otherwise they are computed again.
"""

import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daleel.eval import final, retrieval
from daleel.eval.compare import GENERATION_K, cache_path
from daleel.eval.final import PERTURBED, Outcome
from daleel.eval.golden import DEV, GOLDEN
from daleel.generation import rescore
from daleel.generation.gate import CHECKS, LOW_VERIFY, MODEL_REFUSAL, Verdict
from daleel.generation.pipeline import build_index, retrieve, selected_retriever
from daleel.generation.rescore import ANSWER, REFUSE, Row
from daleel.generation.run import TWIN
from daleel.generation.verify import Verification
from daleel.report import default_name, golden_inputs
from daleel.retrieval.dense import DenseIndex

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
CONFIG = Path("configs") / "final_eval.json"
GENERATION = Path("results") / "generation"
CACHE_DIR = Path(".cache") / "demo"
VECTORS_DIR = Path("data") / "vectors"
PRECISION = "fp32"
# Dev questions offered as examples; in the dev run the last two were refused.
EXAMPLE_IDS = ("d003", "d008", "d001", "d020", "d025")

# Record sets of the browser.
ANSWERABLE_SET = "answerable"
UNANSWERABLE_SET = "unanswerable"
TWIN_SET = "twin"
PERTURBATION_SET = "perturbation"
RECORD_SETS = (ANSWERABLE_SET, UNANSWERABLE_SET, TWIN_SET, PERTURBATION_SET)

# Outcome after G1-G6.
CORRECT = "correct"  # should answer: answered, a gold article cited and every key fact
WRONG_ANSWER = "wrong_answer"  # should answer: answered, but not correct
MISSED = "missed"  # should answer: refused
REFUSED = "refused"  # should refuse: refused
ANSWERED = "answered"  # should refuse: answered
EXCLUDED = "excluded"  # a twin that tests nothing and is not counted
OUTCOMES = (CORRECT, WRONG_ANSWER, MISSED, REFUSED, ANSWERED, EXCLUDED)

# Gate reasons as daleel.eval.final.gate_reasons counts them; PASSED is an answer.
PASSED = "answered"
REASONS = (MODEL_REFUSAL, *CHECKS, LOW_VERIFY, PASSED)
GATE_LABELS = dict(zip((*CHECKS, LOW_VERIFY), final.GATE_LABELS, strict=True))

# (record set in final_<name>.json, metric) for the headline table, in display order.
HEADLINE = (
    ("should_refuse", "correctly_refused"),
    ("unanswerable", "correctly_refused"),
    ("twins", "correctly_refused"),
    ("answerable", "correct"),
    ("answerable", "answered"),
    ("answerable", "citation_accuracy"),
    ("answerable", "key_fact_accuracy"),
    ("perturbations", "correct"),
)


@dataclass(frozen=True)
class Record:
    model: str
    data: Mapping[str, Any]
    outcome: Outcome
    row: Row
    # G1-G5 verdict, for the details G6 does not change (outside context, ungrounded numbers).
    checks: Verdict

    @property
    def key(self) -> str:
        return f"{self.outcome.id}/{self.outcome.variant}"

    @property
    def record_set(self) -> str:
        return record_set(self.outcome)

    @property
    def kind(self) -> str:
        return outcome_kind(self.outcome)

    @property
    def reason(self) -> str:
        return self.outcome.reason or PASSED


@dataclass(frozen=True)
class Results:
    config: Mapping[str, Any]
    default: str
    reports: Mapping[str, Mapping[str, Any]]
    records: Mapping[str, list[Record]]
    corpus: Mapping[str, Mapping[str, Any]]
    corpus_sha256: str

    @property
    def names(self) -> list[str]:
        return list(self.reports)


def record_set(o: Outcome) -> str:
    if o.variant == TWIN:
        return TWIN_SET
    if o.variant.startswith(PERTURBED):
        return PERTURBATION_SET
    return ANSWERABLE_SET if o.expected == ANSWER else UNANSWERABLE_SET


def outcome_kind(o: Outcome) -> str:
    if o.excluded:
        return EXCLUDED
    if o.expected == REFUSE:
        return ANSWERED if o.answered else REFUSED
    if o.correct:
        return CORRECT
    return WRONG_ANSWER if o.answered else MISSED


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def stored_checks(report: Mapping[str, Any]) -> list[Verification | None]:
    """The G6 scores of a final run; the report keeps only the score, the one field G6 reads."""
    return [
        None if o["verify"] is None else Verification(o["verify"], math.nan, 0, math.nan)
        for o in report["records"]
    ]


def score_records(
    name: str,
    lines: Sequence[Mapping[str, Any]],
    report: Mapping[str, Any],
    questions: Mapping[str, Any],
    corpus: Mapping[str, Mapping[str, Any]],
) -> list[Record]:
    if len(lines) != len(report["records"]):
        raise ValueError(f"{name}: {len(lines)} raw records, {len(report['records'])} in report")
    found, rows = final.outcomes(lines, questions, corpus, stored_checks(report))
    verdicts = rescore.g1_g5(lines, corpus)
    return [
        Record(name, line, o, row, v)
        for line, o, row, v in zip(lines, found, rows, verdicts, strict=True)
    ]


def load_results(root: Path = ROOT) -> Results:
    config = read_json(root / CONFIG)
    names = [g["name"] for g in config["generators"]]
    reports = {n: read_json(root / GENERATION / f"final_{n}.json") for n in names}
    first = reports[names[0]]
    questions, corpus = golden_inputs(root, first)
    records = {
        n: score_records(
            n, read_lines(root / GENERATION / f"final_{n}.jsonl"), reports[n], questions, corpus
        )
        for n in names
    }
    return Results(
        config=config,
        default=default_name(config),
        reports=reports,
        records=records,
        corpus=corpus,
        corpus_sha256=first["labor_law_sha256"],
    )


def filter_records(
    records: Sequence[Record],
    record_set: str | None = None,
    outcome: str | None = None,
    reason: str | None = None,
) -> list[Record]:
    """Records matching every filter given; None matches all."""
    return [
        r
        for r in records
        if (record_set is None or r.record_set == record_set)
        and (outcome is None or r.kind == outcome)
        and (reason is None or r.reason == reason)
    ]


def headline(results: Results) -> list[tuple[str, str, dict[str, Mapping[str, Any]]]]:
    """(record set, metric, model name to the rate as final_<name>.json stores it)."""
    return [
        (s, m, {n: report["metrics"][s][m] for n, report in results.reports.items()})
        for s, m in HEADLINE
    ]


def comparison(results: Results) -> Mapping[str, Any]:
    """The McNemar test; every final_<name>.json holds the same one."""
    found = [r["comparison"] for r in results.reports.values()]
    if any(c != found[0] for c in found):
        raise ValueError("final reports disagree on the model comparison")
    return found[0]


def config_problems(results: Results) -> list[str]:
    """Where configs/final_eval.json and the code or data that answers live disagree."""
    questions_sha = results.reports[results.default]["questions_sha256"]
    return final.config_problems(results.config, GOLDEN, questions_sha, results.corpus_sha256)


def example_questions(root: Path = ROOT) -> list[str]:
    by_id = {q.id: q.question for q in retrieval.load_inputs(root / "data", DEV).records}
    return [by_id[i] for i in EXAMPLE_IDS]


def vectors_path(corpus_sha256: str, folder: Path) -> Path:
    spec, chunk_tokens = selected_retriever()
    return cache_path(folder, spec, chunk_tokens, corpus_sha256)


def load_index(
    corpus: Mapping[str, Mapping[str, Any]],
    corpus_sha256: str,
    root: Path = ROOT,
    cache_dir: Path = CACHE_DIR,
) -> DenseIndex:
    """The final retriever on CPU. Needs the embed group; downloads the encoder once."""
    from daleel.retrieval.encoders import SentenceTransformerEncoder

    spec, _ = selected_retriever()
    encoder = SentenceTransformerEncoder(spec, device="cpu", precision=PRECISION)
    shipped = vectors_path(corpus_sha256, root / VECTORS_DIR)
    cache = shipped if shipped.is_file() else vectors_path(corpus_sha256, root / cache_dir)
    index = build_index(corpus.values(), encoder, cache=cache)
    if cache == shipped and not index.from_cache:
        logger.warning("the shipped vectors do not match the corpus and encoder; computed again")
    return index


def search(
    index: DenseIndex,
    corpus: Mapping[str, Mapping[str, Any]],
    question: str,
    k: int = GENERATION_K,
) -> list[tuple[Mapping[str, Any], float]]:
    """Top k articles for a question, each with its score, best first."""
    [hits] = retrieve(index, [question], k)
    return [(corpus[h.article_id], h.score) for h in hits]


def searcher(
    index: DenseIndex, corpus: Mapping[str, Mapping[str, Any]]
) -> Callable[[str], list[tuple[Mapping[str, Any], float]]]:
    """search on one thread of its own.

    ZeroGPU forks its worker from the thread that handles the request. A thread that has run the
    encoder owns an OpenMP pool that does not survive a fork, and the worker can hang on it.
    """
    encoder_thread = ThreadPoolExecutor(1, thread_name_prefix="encoder")
    return lambda question: encoder_thread.submit(search, index, corpus, question).result()
