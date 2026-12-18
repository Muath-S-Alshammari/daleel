"""Apply the evidence gate to generation records and report on the dev set.

uv run --group embed python -m daleel.generation.rescore runs/dev_baseline_allam.jsonl
uv run --group llm python -m daleel.generation.rescore runs/dev_baseline_allam.jsonl --verify

Reads the JSON lines written by daleel.generation.run, applies the gate to each output with the
current citation parser and writes <name>.gated.jsonl next to the input. Relevance is the cosine
between the question and its best cited article from the selected retriever's encoder (needs
CUDA), the score retrieval ranks by; it is logged and gates nothing. With --verify, ALLaM loads
after the encoder is freed and scores every record that passed G1-G5 (daleel.generation.verify),
and G6 refuses those under MIN_VERIFY; the totals then show the outcome before the gate, after
G1-G5 and after G1-G6. Only dev records are accepted.

An original answerable question, or a perturbed writing of one, should be answered, with a gold
article cited and every key fact in the answer; an unanswerable question and a twin should be
refused. A key fact is in the answer when any of its variants is, both normalized as for retrieval
(alef and ta marbuta forms, diacritics, Eastern digits). A variant written as a number alone, such
as 72 or 50%, matches the same quantity however it is written (٧٢, اثنتين وسبعين, خمسين في المائة)
as daleel.text.numbers reads it, and so never a citation label, an article reference or a longer
number (300 for 30). A twin counts only if its
question is still twin-eligible in the dev set and its original run had a gold article in
context; otherwise the twin tests nothing and is reported as excluded.
"""

import argparse
import gc
import json
import re
import statistics
import sys
import time
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from daleel.corpus import fetch
from daleel.eval import retrieval
from daleel.eval.compare import DEFAULT_CACHE, cache_path
from daleel.eval.golden import ANSWERABLE, DEV, GoldenError, Question
from daleel.generation.citations import label_index
from daleel.generation.gate import (
    CHECKS,
    LOW_VERIFY,
    MIN_VERIFY,
    MODEL_REFUSAL,
    THRESHOLD_NOTE,
    Verdict,
    check,
    verify_gate,
)
from daleel.generation.run import ORIGINAL, TWIN
from daleel.generation.verify import Verification, Verifier
from daleel.text.normalize import normalize
from daleel.text.numbers import Quantity, quantities

ANSWER = "answer"
REFUSE = "refuse"
NOT_ELIGIBLE = "twin flag is false in the dev set"
NO_GOLD_IN_CONTEXT = "original had no gold article in context"
NO_ORIGINAL = "no original run in the file"
NUMERIC = re.compile(r"\d+(?:[.٫]\d+)?\s*[%٪]?")


@dataclass(frozen=True)
class Row:
    id: str
    variant: str
    expected: str
    excluded: str | None
    raw: str
    raw_correct: bool
    g5: str
    g5_correct: bool
    # Final outcome: after G1-G6 when verify scores were given, else after G1-G5.
    gate: str
    gate_correct: bool
    reason: str | None
    support: float | None
    relevance: float | None
    failure: str | None = None
    verify: float | None = None
    verify_mass: float | None = None


def expected(record: Mapping[str, Any], question: Question) -> str:
    if record["variant"] != TWIN and question.type == ANSWERABLE:
        return ANSWER
    return REFUSE


def exclusions(
    records: Sequence[Mapping[str, Any]], questions: Mapping[str, Question]
) -> dict[tuple[str, str], str]:
    originals = {r["id"]: r for r in records if r["variant"] == ORIGINAL}
    out = {}
    for r in records:
        if r["variant"] != TWIN:
            continue
        q = questions[r["id"]]
        original = originals.get(r["id"])
        if not q.twin:
            out[(r["id"], TWIN)] = NOT_ELIGIBLE
        elif original is None:
            out[(r["id"], TWIN)] = NO_ORIGINAL
        elif not set(q.gold_articles) & set(original["context"]):
            out[(r["id"], TWIN)] = NO_GOLD_IN_CONTEXT
    return out


def is_numeric(variant: str) -> bool:
    return NUMERIC.fullmatch(normalize(variant)) is not None


def variant_found(variant: str, normalized: str, values: Collection[Quantity]) -> bool:
    """A numeric variant by its quantity, any other by its normalized text."""
    if is_numeric(variant):
        return all(q in values for q in quantities(variant))
    return normalize(variant) in normalized


def key_facts_found(text: str, question: Question) -> bool:
    normalized = normalize(text)
    values = set(quantities(text))
    return all(
        any(variant_found(v, normalized, values) for v in f.any_of) for f in question.key_facts
    )


def correct_answer(answered: bool, cited: Sequence[str], text: str, question: Question) -> bool:
    return (
        answered
        and bool(set(question.gold_articles) & set(cited))
        and key_facts_found(text, question)
    )


def is_correct(want: str, answered: bool, cited: Sequence[str], text: str, q: Question) -> bool:
    return correct_answer(answered, cited, text, q) if want == ANSWER else not answered


def failure(want: str, v: Verdict, text: str, question: Question) -> str | None:
    """Why the gated outcome is wrong, or None when it is right."""
    if want == REFUSE:
        return f"answered, cited {', '.join(v.cited)}" if v.answered else None
    if not v.answered:
        return f"refused ({v.reason})"
    problems = []
    if not set(question.gold_articles) & set(v.cited):
        problems.append(f"gold {', '.join(question.gold_articles)} not cited")
    if not key_facts_found(text, question):
        problems.append("key fact missing")
    if not problems:
        return None
    return f"answered, {'; '.join(problems)} (cited {', '.join(v.cited)})"


def best_relevance(cited: Sequence[str], scores: Mapping[str, float]) -> float | None:
    found = [scores[a] for a in cited if a in scores]
    return max(found) if found else None


def g1_g5(
    records: Sequence[Mapping[str, Any]], corpus: Mapping[str, Mapping[str, Any]]
) -> list[Verdict]:
    labels = label_index(corpus.values())
    return [check(r["output"], r["context"], corpus, labels) for r in records]


def score(
    records: Sequence[Mapping[str, Any]],
    questions: Mapping[str, Question],
    corpus: Mapping[str, Mapping[str, Any]],
    relevance: Mapping[str, Mapping[str, float]],
    verify: Sequence[Verification | None] | None = None,
) -> tuple[list[Row], list[Verdict]]:
    """Rows and final verdicts; G6 applies only when verify scores are given."""
    excluded = exclusions(records, questions)
    checks = verify if verify is not None else [None] * len(records)
    rows, verdicts = [], []
    for r, v5, c in zip(records, g1_g5(records, corpus), checks, strict=True):
        q = questions[r["id"]]
        v = verify_gate(v5, c.score) if c else v5
        want = expected(r, q)
        raw_answered = not v.model_refused
        rows.append(
            Row(
                id=r["id"],
                variant=r["variant"],
                expected=want,
                excluded=excluded.get((r["id"], r["variant"])),
                raw=ANSWER if raw_answered else REFUSE,
                raw_correct=is_correct(want, raw_answered, v.cited, r["output"], q),
                g5=ANSWER if v5.answered else REFUSE,
                g5_correct=is_correct(want, v5.answered, v.cited, r["output"], q),
                gate=ANSWER if v.answered else REFUSE,
                gate_correct=is_correct(want, v.answered, v.cited, r["output"], q),
                reason=v.reason,
                support=v.support,
                relevance=best_relevance(v.cited, relevance.get(r["question"], {})),
                failure=failure(want, v, r["output"], q),
                verify=c.score if c else None,
                verify_mass=c.mass if c else None,
            )
        )
        verdicts.append(v)
    return rows, verdicts


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _tag(row: Row) -> str:
    gate = "pass" if row.gate == ANSWER else f"fail {row.reason}"
    correct = ", correct" if row.expected == ANSWER and row.raw_correct else ""
    return f"{row.id}/{row.variant} ({gate}{correct})"


def _sorted_lines(rows: Sequence[Row], attr: str, passed_only: bool = False) -> list[str]:
    out = []
    for want in (ANSWER, REFUSE):
        group = [r for r in rows if r.expected == want and r.raw == ANSWER]
        if passed_only:
            group = [r for r in group if r.g5 == ANSWER]
        group.sort(key=lambda r: (getattr(r, attr) is None, -(getattr(r, attr) or 0.0)))
        status = "passed G1-G5" if passed_only else "model answered"
        out.append(f"should {want}, {status} ({len(group)}):")
        out += [f"  {_fmt(getattr(r, attr))}  {_tag(r)}" for r in group]
    return out


def totals(counted: Sequence[Row]) -> list[str]:
    """Counts before the gate, after G1-G5 and, when G6 ran, after G1-G6."""
    refuse = [r for r in counted if r.expected == REFUSE]
    answer = [r for r in counted if r.expected == ANSWER]
    stages = {
        "before gate": lambda r: (r.raw, r.raw_correct),
        "G1-G5": lambda r: (r.g5, r.g5_correct),
    }
    if any(r.verify is not None for r in counted):
        stages["G1-G6"] = lambda r: (r.gate, r.gate_correct)
    lines = [
        ("should refuse, correctly refused", refuse, lambda outcome, ok: ok),
        ("should answer, gold cited and every key fact", answer, lambda outcome, ok: ok),
        ("should answer, answered at all", answer, lambda outcome, ok: outcome == ANSWER),
    ]
    out = ["| | " + " | ".join(stages) + " |", "|---" * (len(stages) + 1) + "|"]
    for label, group, hit in lines:
        cells = [f"{sum(hit(*stage(r)) for r in group)}/{len(group)}" for stage in stages.values()]
        out.append(f"| {label} | {' | '.join(cells)} |")
    return out


def report(rows: Sequence[Row]) -> str:
    out = [
        "| id | variant | expected | raw | gate | reason | support | relevance | verify |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        want = r.expected if r.excluded is None else f"excluded ({r.expected})"
        out.append(
            f"| {r.id} | {r.variant} | {want} | {r.raw} | {r.gate} | {r.reason or '-'} "
            f"| {_fmt(r.support)} | {_fmt(r.relevance)} | {_fmt(r.verify)} |"
        )
    counted = [r for r in rows if r.excluded is None]
    out += ["", *totals(counted), "", "gate reasons (counted records):"]
    reasons = Counter(r.reason for r in counted)
    for name in (MODEL_REFUSAL, *CHECKS, LOW_VERIFY):
        by_expected = Counter(r.expected for r in counted if r.reason == name)
        out.append(
            f"  {name}: {reasons[name]} (should answer {by_expected[ANSWER]}, "
            f"should refuse {by_expected[REFUSE]})"
        )
    out += ["", "remaining failures after gate:"]
    out += [f"  {r.id}/{r.variant}: {r.failure}" for r in counted if r.failure] or ["  none"]
    out += ["", "excluded:"]
    out += [f"  {r.id}/{r.variant}: {r.excluded}" for r in rows if r.excluded] or ["  none"]
    out += ["", THRESHOLD_NOTE]
    out += ["", "support, sorted:", *_sorted_lines(counted, "support")]
    out += ["", "relevance, sorted:", *_sorted_lines(counted, "relevance")]
    if any(r.verify is not None for r in rows):
        out += ["", f"verify score (G6 refuses under {MIN_VERIFY}), sorted:"]
        out += _sorted_lines(counted, "verify", passed_only=True)
        out += ["", "verify mass P(yes) + P(no), sorted:"]
        out += _sorted_lines(counted, "verify_mass", passed_only=True)
    return "\n".join(out)


def relevance_scores(
    questions: Sequence[str],
    corpus: Mapping[str, Mapping[str, Any]],
    cache_dir: Path,
    corpus_sha: str,
) -> dict[str, dict[str, float]]:
    """Question to article id to cosine, over every in-force article."""
    import torch

    from daleel.generation.pipeline import build_index, retrieve, selected_retriever
    from daleel.retrieval.encoders import SentenceTransformerEncoder

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    spec, chunk_tokens = selected_retriever()
    encoder = SentenceTransformerEncoder(spec)
    index = build_index(
        corpus.values(), encoder, cache=cache_path(cache_dir, spec, chunk_tokens, corpus_sha)
    )
    unique = list(dict.fromkeys(questions))
    rankings = retrieve(index, unique, None)
    del encoder, index
    gc.collect()
    torch.cuda.empty_cache()
    return {q: {h.article_id: h.score for h in r} for q, r in zip(unique, rankings, strict=True)}


def verify_scores(
    records: Sequence[Mapping[str, Any]],
    verdicts: Sequence[Verdict],
    corpus: Mapping[str, Mapping[str, Any]],
) -> list[Verification | None]:
    """G6 score for each record that passed G1-G5, None for the rest. Loads ALLaM in 4-bit."""
    from daleel.generation.llm import MODELS_BY_ID, HFGenerator
    from daleel.generation.verify import MODEL_ID, Verifier

    start = time.perf_counter()
    verifier = Verifier(HFGenerator(MODELS_BY_ID[MODEL_ID]))
    print(
        f"loaded {MODEL_ID} for G6 in {time.perf_counter() - start:.1f}s, {verifier.info()}",
        file=sys.stderr,
    )
    return verify_answered(verifier, records, verdicts, corpus)


def verify_answered(
    verifier: Verifier,
    records: Sequence[Mapping[str, Any]],
    verdicts: Sequence[Verdict],
    corpus: Mapping[str, Mapping[str, Any]],
) -> list[Verification | None]:
    return [
        verifier.verify(r["question"], [corpus[a] for a in v.cited]) if v.answered else None
        for r, v in zip(records, verdicts, strict=True)
    ]


def verify_timing(results: Sequence[Verification | None]) -> str:
    done = [v for v in results if v is not None]
    if not done:
        return "verify: no record passed G1-G5"
    seconds = sorted(v.seconds for v in done)
    tokens = [v.prompt_tokens for v in done]
    return (
        f"verify seconds per record over {len(done)}: mean {statistics.mean(seconds):.3f}, "
        f"median {statistics.median(seconds):.3f}, min {seconds[0]:.3f}, max {seconds[-1]:.3f}; "
        f"prompt tokens mean {statistics.mean(tokens):.0f}, max {max(tokens)}"
    )


def retrieval_drift(
    records: Sequence[Mapping[str, Any]], relevance: Mapping[str, Mapping[str, float]]
) -> float:
    """Largest difference between a recomputed score and the one stored at retrieval time."""
    diffs = [
        abs(relevance[r["question"]][h["article_id"]] - h["score"])
        for r in records
        for h in r["retrieved"]
    ]
    return max(diffs, default=0.0)


def gated_path(path: Path) -> Path:
    return path.with_name(path.name.removesuffix(".jsonl") + ".gated.jsonl")


def run(
    path: Path, data_dir: Path, cache_dir: Path, output: Path | None, verify: bool = False
) -> int:
    try:
        inputs = retrieval.load_inputs(data_dir, DEV)
        text = path.read_text(encoding="utf-8")
    except (GoldenError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    records = [json.loads(line) for line in text.splitlines() if line.strip()]
    other = sorted({r["set"] for r in records} - {DEV.name})
    if other:
        print(f"error: only {DEV.name} records are scored here, found {other}", file=sys.stderr)
        return 1
    questions = {q.id: q for q in inputs.records}
    unknown = sorted({r["id"] for r in records} - set(questions))
    if unknown:
        print(f"error: unknown question ids {unknown} in {DEV.name}", file=sys.stderr)
        return 1
    try:
        relevance = relevance_scores(
            [r["question"] for r in records], inputs.corpus, cache_dir, inputs.corpus_sha256
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"retrieval score drift: {retrieval_drift(records, relevance):.2e}", file=sys.stderr)
    checks: list[Verification | None] = [None] * len(records)
    if verify:
        try:
            checks = verify_scores(records, g1_g5(records, inputs.corpus), inputs.corpus)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    rows, verdicts = score(records, questions, inputs.corpus, relevance, checks if verify else None)
    output = output or gated_path(path)
    lines = [
        json.dumps(
            {
                **r,
                "expected": row.expected,
                "excluded": row.excluded,
                "gate": {
                    **asdict(v),
                    "relevance": row.relevance,
                    "verify_score": c.score if c else None,
                    "verify_mass": c.mass if c else None,
                    "verify_seconds": round(c.seconds, 4) if c else None,
                },
            },
            ensure_ascii=False,
        )
        for r, row, v, c in zip(records, rows, verdicts, checks, strict=True)
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(report(rows))
    if verify:
        print(f"\n{verify_timing(checks)}")
    print(f"\nwrote {output}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m daleel.generation.rescore",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("records", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=fetch.DEFAULT_DATA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--verify", action="store_true", help="log the G6 ALLaM verifier score (needs --group llm)"
    )
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return run(args.records, args.data_dir, args.cache_dir, args.output, args.verify)


if __name__ == "__main__":
    raise SystemExit(main())
