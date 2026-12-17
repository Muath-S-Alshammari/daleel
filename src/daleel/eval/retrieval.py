"""Evaluate BM25 retrieval on the answerable golden questions.

python -m daleel.eval.retrieval   write results/retrieval/bm25.json and print a summary table
"""

import argparse
import json
import math
import platform
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import daleel
from daleel.corpus import build, fetch
from daleel.eval import golden
from daleel.eval.golden import GoldenError, Question
from daleel.retrieval.bm25 import CONFIGS, BM25Index, Config

KS = (1, 3, 5, 10)
MAX_K = max(KS)
Z95 = 1.959963984540054
DEFAULT_OUTPUT = Path("results") / "retrieval" / "bm25.json"
SUBSETS = ("overall", "amended", "not_amended")


def first_gold_rank(ranking: Sequence[str], gold: Collection[str]) -> int | None:
    return next((i for i, aid in enumerate(ranking, 1) if aid in gold), None)


def recall_at(ranks: Sequence[int | None], k: int) -> int:
    return sum(1 for r in ranks if r is not None and r <= k)


def mrr_at(ranks: Sequence[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 / r for r in ranks if r is not None and r <= k) / len(ranks)


def wilson(hits: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = hits / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def summarize(ranks: Sequence[int | None]) -> dict[str, Any]:
    n = len(ranks)
    out: dict[str, Any] = {"n": n}
    for k in KS:
        hits = recall_at(ranks, k)
        lo, hi = wilson(hits, n)
        out[f"recall@{k}"] = {
            "hits": hits,
            "value": round(hits / n, 6) if n else 0.0,
            "ci95": [round(lo, 6), round(hi, 6)],
        }
    out[f"mrr@{MAX_K}"] = round(mrr_at(ranks, MAX_K), 6)
    return out


def subset(questions: Sequence[Question], name: str) -> list[Question]:
    if name == "amended":
        return [q for q in questions if q.amended]
    if name == "not_amended":
        return [q for q in questions if not q.amended]
    return list(questions)


Rankings = Mapping[str, Mapping[str, Sequence[str]]]


def score_rankings(questions: Sequence[Question], rankings: Rankings) -> dict[str, Any]:
    """Metrics, misses and per-question ranks for full rankings by retriever, then question id."""
    per_question: dict[str, dict[str, Any]] = {
        q.id: {"id": q.id, "amended": q.amended, "gold_articles": list(q.gold_articles)}
        for q in questions
    }
    metrics: dict[str, Any] = {}
    missed: dict[str, list[str]] = {}
    for config, by_question in rankings.items():
        ranks: dict[str, int | None] = {}
        for q in questions:
            ranking = list(by_question[q.id])
            ranks[q.id] = first_gold_rank(ranking, q.gold_articles)
            per_question[q.id][config] = {"rank": ranks[q.id], "top10": ranking[:MAX_K]}
        metrics[config] = {
            name: summarize([ranks[q.id] for q in subset(questions, name)]) for name in SUBSETS
        }
        missed[config] = [q.id for q in questions if ranks[q.id] is None or ranks[q.id] > MAX_K]
    return {
        "metrics": metrics,
        f"missed_at_{MAX_K}": missed,
        "questions": list(per_question.values()),
    }


def bm25_rankings(
    questions: Sequence[Question], articles: Sequence[Mapping[str, Any]], config: Config
) -> tuple[dict[str, list[str]], int]:
    index = BM25Index(articles, config)
    rankings = {q.id: [h.article_id for h in index.search(q.question)] for q in questions}
    return rankings, len(index)


def evaluate(
    questions: Sequence[Question],
    corpus: Mapping[str, Mapping[str, Any]],
    configs: Sequence[Config] = CONFIGS,
) -> dict[str, Any]:
    articles = list(corpus.values())
    rankings: dict[str, dict[str, list[str]]] = {}
    indexed = 0
    for config in configs:
        rankings[config.name], indexed = bm25_rankings(questions, articles, config)
    return {
        "indexed_articles": indexed,
        "configs": [
            {"name": c.name, "strip_prefixes": c.strip_prefixes, "k1": c.k1, "b": c.b}
            for c in configs
        ],
        **score_rankings(questions, rankings),
    }


def _fmt_recall(m: Mapping[str, Any]) -> str:
    lo, hi = m["ci95"]
    return f"{m['value']:.3f} [{lo:.2f},{hi:.2f}]"


def table(report: Mapping[str, Any]) -> str:
    header = ["config", "subset", "n", *(f"R@{k}" for k in KS), f"MRR@{MAX_K}"]
    rows = [header]
    for config, by_subset in report["metrics"].items():
        for name in SUBSETS:
            m = by_subset[name]
            rows.append(
                [
                    config,
                    name,
                    str(m["n"]),
                    *(_fmt_recall(m[f"recall@{k}"]) for k in KS),
                    f"{m[f'mrr@{MAX_K}']:.3f}",
                ]
            )
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    lines = ("  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)) for r in rows)
    return "\n".join(line.rstrip() for line in lines)


def missed_lines(
    report: Mapping[str, Any],
    questions: Sequence[Question],
    configs: Collection[str] | None = None,
) -> list[str]:
    by_id = {q.id: q for q in questions}
    by_qid = {r["id"]: r for r in report["questions"]}
    out = []
    for config, ids in report[f"missed_at_{MAX_K}"].items():
        if configs is not None and config not in configs:
            continue
        out.append(f"missed at k={MAX_K}, {config}: {len(ids)}")
        for qid in ids:
            q = by_id[qid]
            rank = by_qid[qid][config]["rank"]
            where = f"rank {rank}" if rank else "not retrieved"
            out.append(f"  {qid} {'/'.join(q.gold_articles)} ({where}): {q.question}")
    return out


@dataclass(frozen=True)
class Inputs:
    golden: Path
    golden_sha256: str
    questions: list[Question]
    corpus: dict[str, dict[str, Any]]
    corpus_sha256: str
    records: list[Question]


def load_inputs(data_dir: Path, name: str = golden.NAME) -> Inputs:
    """Frozen-checked golden records, their answerable subset and the validated corpus.

    Raises GoldenError or OSError.
    """
    paths = golden.Paths(data_dir, name)
    golden_sha = golden.sha256_hex(paths.golden.read_bytes())
    golden.check_frozen(json.loads(paths.meta.read_text(encoding="utf-8")), golden_sha)
    records = golden.load_golden(paths.golden)
    corpus, corpus_sha = golden.load_corpus(build.Paths(data_dir))
    golden.validate(records, corpus)
    questions = [q for q in records if q.type == golden.ANSWERABLE]
    return Inputs(paths.golden, golden_sha, questions, corpus, corpus_sha, records)


def run(data_dir: Path, output: Path, name: str = golden.NAME) -> int:
    try:
        inputs = load_inputs(data_dir, name)
    except (GoldenError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    questions, corpus = inputs.questions, inputs.corpus
    report = {
        "golden": inputs.golden.name,
        "golden_sha256": inputs.golden_sha256,
        "labor_law_sha256": inputs.corpus_sha256,
        "versions": {
            "python": platform.python_version(),
            "daleel": daleel.__version__,
            "bm25": "daleel.retrieval.bm25 (own implementation)",
        },
        "ks": list(KS),
        **evaluate(questions, corpus),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    golden.write_text(output, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(table(report))
    print()
    print("\n".join(missed_lines(report, questions)))
    print(f"\nwrote {output}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m daleel.eval.retrieval",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, default=fetch.DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return run(args.data_dir, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
