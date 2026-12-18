"""Run retrieval and generation for dev or golden questions and print one JSON line per run.

uv run --group llm python -m daleel.generation.run d001 d020   needs CUDA; writes nothing except
                                                               the embedding cache
uv run --group llm python -m daleel.generation.run --twins     every dev question, plus twins
uv run --group llm python -m daleel.generation.run --set golden q001

With no ids every question in the set is run. The default set is dev, where prompt and
evidence-gate decisions are tuned. The golden set is run once at the end and only when named
with --set golden.

Questions are retrieved first and the encoder is freed before the language model loads, so only
one model is on the GPU at a time. --exclude removes articles from the index for every question.
--twins follows each twin-eligible answerable question with a second run that also excludes its
gold articles, so the expected outcome is a refusal. An article's score depends only on its own
chunks, so dropping articles from a full ranking equals indexing without them.
"""

import argparse
import gc
import json
import sys
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daleel.corpus import fetch
from daleel.eval import retrieval
from daleel.eval.compare import DEFAULT_CACHE, GENERATION_K, SELECTED, cache_path
from daleel.eval.golden import ANSWERABLE, DEV, SETS, GoldenError, Question, QuestionSet
from daleel.generation.citations import label_index
from daleel.generation.llm import DEFAULT_MODEL, MODELS_BY_ID
from daleel.generation.pipeline import (
    Article,
    Generator,
    answer,
    build_index,
    retrieve,
    selected_retriever,
)
from daleel.retrieval.chunks import Hit

ORIGINAL = "original"
TWIN = "twin"


@dataclass(frozen=True)
class Job:
    question: Question
    variant: str
    exclude: tuple[str, ...]


def expand(questions: Sequence[Question], exclude: Collection[str], twins: bool) -> list[Job]:
    """One original run per question; with twins, each eligible one is followed by its twin."""
    jobs = []
    for q in questions:
        jobs.append(Job(q, ORIGINAL, tuple(sorted(set(exclude)))))
        if twins and q.type == ANSWERABLE and q.twin:
            jobs.append(Job(q, TWIN, tuple(sorted({*exclude, *q.gold_articles}))))
    return jobs


def top_k(ranking: Sequence[Hit], exclude: Collection[str], k: int) -> list[Hit]:
    return [h for h in ranking if h.article_id not in exclude][:k]


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def free_gpu() -> None:
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def retrieve_jobs(
    corpus: Mapping[str, Article],
    corpus_sha: str,
    cache_dir: Path,
    jobs: Sequence[Job],
    exclude: Collection[str] = (),
) -> list[list[Hit]]:
    """Top-k hits for every job with the selected retriever; frees the encoder before returning.

    Raises ValueError when the index cannot be built.
    """
    from daleel.retrieval.encoders import SentenceTransformerEncoder

    spec, chunk_tokens = selected_retriever()
    encoder = SentenceTransformerEncoder(spec)
    cache = cache_path(cache_dir, spec, chunk_tokens, corpus_sha)
    index = build_index(corpus.values(), encoder, exclude=set(exclude), cache=cache)
    rankings = retrieve(index, [job.question.question for job in jobs], None)
    del encoder, index
    free_gpu()
    return [top_k(r, job.exclude, GENERATION_K) for job, r in zip(jobs, rankings, strict=True)]


def make_record(
    qset: QuestionSet,
    job: Job,
    hits: Sequence[Hit],
    corpus: Mapping[str, Article],
    generator: Generator,
    info: Mapping[str, Any],
    labels: Mapping[str, str],
) -> dict[str, Any]:
    q = job.question
    return {
        "set": qset.name,
        "id": q.id,
        "variant": job.variant,
        "type": q.type,
        "question": q.question,
        "gold_articles": list(q.gold_articles),
        "model": info["model_id"],
        "revision": info["revision"],
        "retriever": SELECTED,
        "exclude": list(job.exclude),
        "retrieved": [{"article_id": h.article_id, "score": round(h.score, 6)} for h in hits],
        **answer(q.question, [corpus[h.article_id] for h in hits], generator, labels),
    }


def run(
    data_dir: Path,
    cache_dir: Path,
    question_ids: Sequence[str],
    model_id: str,
    exclude: Sequence[str],
    qset: QuestionSet = DEV,
    twins: bool = False,
) -> int:
    try:
        inputs = retrieval.load_inputs(data_dir, qset)
    except (GoldenError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    by_id = {q.id: q for q in inputs.records}
    unknown = [qid for qid in question_ids if qid not in by_id]
    if unknown:
        print(f"error: unknown question ids {unknown} in {qset.name}", file=sys.stderr)
        return 1
    questions = [by_id[qid] for qid in question_ids] if question_ids else list(inputs.records)
    jobs = expand(questions, exclude, twins)
    corpus = inputs.corpus

    import torch

    if not torch.cuda.is_available():
        print("error: CUDA is not available", file=sys.stderr)
        return 1

    from daleel.generation.llm import HFGenerator

    try:
        hits = retrieve_jobs(corpus, inputs.corpus_sha256, cache_dir, jobs, exclude)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    log(
        f"retrieved {len(jobs)} runs with {SELECTED}, top {GENERATION_K}, "
        f"excluding {sorted(exclude)}" + (" and twin gold articles" if twins else "")
    )

    start = time.perf_counter()
    generator = HFGenerator(MODELS_BY_ID[model_id])
    info = generator.info()
    log(f"loaded {model_id}@{info['revision']} in {time.perf_counter() - start:.1f}s")
    labels = label_index(corpus.values())
    for job, q_hits in zip(jobs, hits, strict=True):
        record = make_record(qset, job, q_hits, corpus, generator, info, labels)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m daleel.generation.run",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("question_ids", nargs="*", metavar="ID")
    parser.add_argument("--set", choices=list(SETS), default=DEV.folder, dest="qset")
    parser.add_argument("--model", choices=list(MODELS_BY_ID), default=DEFAULT_MODEL)
    parser.add_argument("--exclude", nargs="*", default=[], metavar="ARTICLE_ID")
    parser.add_argument("--twins", action="store_true", help="add a gold-excluded twin run")
    parser.add_argument("--data-dir", type=Path, default=fetch.DEFAULT_DATA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return run(
        args.data_dir,
        args.cache_dir,
        args.question_ids,
        args.model,
        args.exclude,
        SETS[args.qset],
        args.twins,
    )


if __name__ == "__main__":
    raise SystemExit(main())
