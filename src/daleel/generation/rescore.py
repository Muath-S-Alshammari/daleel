"""Apply the evidence gate to generation records and report on the dev set.

uv run --group embed python -m daleel.generation.rescore runs/dev_baseline_allam.jsonl

Reads the JSON lines written by daleel.generation.run, applies the gate to each output with the
current citation parser and writes <name>.gated.jsonl next to the input. Relevance is the cosine
between the question and its best cited article from the selected retriever's encoder (needs
CUDA), the score retrieval ranks by; it is logged and gates nothing. Only dev records are
accepted.

An original answerable question should be answered, with a gold article cited and every key fact
in the answer; an unanswerable question and a twin should be refused. A twin counts only if its
question is still twin-eligible in the dev set and its original run had a gold article in
context; otherwise the twin tests nothing and is reported as excluded.
"""

import argparse
import gc
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from daleel.corpus import fetch
from daleel.eval import retrieval
from daleel.eval.compare import DEFAULT_CACHE, cache_path
from daleel.eval.golden import ANSWERABLE, DEV, GoldenError, Question
from daleel.generation.citations import DIGITS, label_index
from daleel.generation.gate import CHECKS, MODEL_REFUSAL, THRESHOLD_NOTE, Verdict, check
from daleel.generation.run import ORIGINAL, TWIN

ANSWER = "answer"
REFUSE = "refuse"
NOT_ELIGIBLE = "twin flag is false in the dev set"
NO_GOLD_IN_CONTEXT = "original had no gold article in context"
NO_ORIGINAL = "no original run in the file"


@dataclass(frozen=True)
class Row:
    id: str
    variant: str
    expected: str
    excluded: str | None
    raw: str
    raw_correct: bool
    gate: str
    gate_correct: bool
    reason: str | None
    support: float | None
    relevance: float | None
    failure: str | None = None


def expected(record: Mapping[str, Any], question: Question) -> str:
    if record["variant"] == ORIGINAL and question.type == ANSWERABLE:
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


def key_facts_found(text: str, question: Question) -> bool:
    text = text.translate(DIGITS)
    return all(any(v.translate(DIGITS) in text for v in f.any_of) for f in question.key_facts)


def correct_answer(answered: bool, cited: Sequence[str], text: str, question: Question) -> bool:
    return (
        answered
        and bool(set(question.gold_articles) & set(cited))
        and key_facts_found(text, question)
    )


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


def score(
    records: Sequence[Mapping[str, Any]],
    questions: Mapping[str, Question],
    corpus: Mapping[str, Mapping[str, Any]],
    relevance: Mapping[str, Mapping[str, float]],
) -> tuple[list[Row], list[Verdict]]:
    labels = label_index(corpus.values())
    excluded = exclusions(records, questions)
    rows, verdicts = [], []
    for r in records:
        q = questions[r["id"]]
        v = check(r["output"], r["context"], corpus, labels)
        want = expected(r, q)
        raw_answered = not v.model_refused
        if want == ANSWER:
            raw_ok = correct_answer(raw_answered, v.cited, r["output"], q)
            gate_ok = correct_answer(v.answered, v.cited, r["output"], q)
        else:
            raw_ok, gate_ok = not raw_answered, not v.answered
        rows.append(
            Row(
                id=r["id"],
                variant=r["variant"],
                expected=want,
                excluded=excluded.get((r["id"], r["variant"])),
                raw=ANSWER if raw_answered else REFUSE,
                raw_correct=raw_ok,
                gate=ANSWER if v.answered else REFUSE,
                gate_correct=gate_ok,
                reason=v.reason,
                support=v.support,
                relevance=best_relevance(v.cited, relevance.get(r["question"], {})),
                failure=failure(want, v, r["output"], q),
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


def _sorted_lines(rows: Sequence[Row], attr: str) -> list[str]:
    out = []
    for want in (ANSWER, REFUSE):
        group = [r for r in rows if r.expected == want and r.raw == ANSWER]
        group.sort(key=lambda r: (getattr(r, attr) is None, -(getattr(r, attr) or 0.0)))
        out.append(f"should {want}, model answered ({len(group)}):")
        out += [f"  {_fmt(getattr(r, attr))}  {_tag(r)}" for r in group]
    return out


def report(rows: Sequence[Row]) -> str:
    out = [
        "| id | variant | expected | raw | gate | reason | support | relevance |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        want = r.expected if r.excluded is None else f"excluded ({r.expected})"
        out.append(
            f"| {r.id} | {r.variant} | {want} | {r.raw} | {r.gate} | {r.reason or '-'} "
            f"| {_fmt(r.support)} | {_fmt(r.relevance)} |"
        )
    counted = [r for r in rows if r.excluded is None]
    refuse = [r for r in counted if r.expected == REFUSE]
    answer = [r for r in counted if r.expected == ANSWER]
    out += [
        "",
        f"should refuse, correctly refused: before gate {sum(r.raw_correct for r in refuse)}"
        f"/{len(refuse)}, after gate {sum(r.gate_correct for r in refuse)}/{len(refuse)}",
        "should answer, answered with a gold citation and every key fact: before gate "
        f"{sum(r.raw_correct for r in answer)}/{len(answer)}, after gate "
        f"{sum(r.gate_correct for r in answer)}/{len(answer)}",
        f"should answer, answered at all: before gate {sum(r.raw == ANSWER for r in answer)}"
        f"/{len(answer)}, after gate {sum(r.gate == ANSWER for r in answer)}/{len(answer)}",
        "",
        "gate reasons (counted records):",
    ]
    reasons = Counter(r.reason for r in counted)
    for name in (MODEL_REFUSAL, *CHECKS):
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


def run(path: Path, data_dir: Path, cache_dir: Path, output: Path | None) -> int:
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
    rows, verdicts = score(records, questions, inputs.corpus, relevance)
    output = output or gated_path(path)
    lines = [
        json.dumps(
            {
                **r,
                "expected": row.expected,
                "excluded": row.excluded,
                "gate": {**asdict(v), "relevance": row.relevance},
            },
            ensure_ascii=False,
        )
        for r, row, v in zip(records, rows, verdicts, strict=True)
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(report(rows))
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
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return run(args.records, args.data_dir, args.cache_dir, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
