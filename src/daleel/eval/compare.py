"""Compare BM25 variants, dense encoders and their fusion on the answerable golden questions.

uv run --group embed python -m daleel.eval.compare   needs CUDA; writes
                                                     results/retrieval/comparison.json

Best BM25 and best dense config are chosen by overall R@5, then MRR@10, then R@10, then config
order; hybrid is RRF (k=60) of the two. The best config that is not one of the r1 baselines is
compared with bm25-prefix by an exact McNemar test on per-question R@5 hits.

The retriever selected for generation is fixed by decision (SELECTED, top 5), not by this
ranking. Per-question top-10 lists are kept only for it and bm25-prefix; ranks for every config.
"""

import argparse
import gc
import json
import math
import platform
import sys
import time
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import daleel
from daleel.corpus import fetch
from daleel.eval import golden, retrieval
from daleel.eval.golden import GoldenError, Question
from daleel.eval.retrieval import KS, MAX_K, Rankings, first_gold_rank
from daleel.retrieval.bm25 import CHUNKED_CONFIGS, CONFIGS, Config
from daleel.retrieval.chunks import CHUNK_TOKENS
from daleel.retrieval.encoders import MODELS, MODELS_BY_NAME, ModelSpec
from daleel.retrieval.fusion import RRF_K, rrf

DEFAULT_OUTPUT = Path("results") / "retrieval" / "comparison.json"
DEFAULT_CACHE = Path(".cache") / "embeddings"
BM25_CONFIGS = (*CONFIGS, *CHUNKED_CONFIGS)
CHUNK_OPTIONS = (None, CHUNK_TOKENS)
BASELINES = tuple(c.name for c in CONFIGS)
REFERENCE = "bm25-prefix"
HYBRID = "hybrid"
TEST_K = 5
SELECTED = "me5-large-instruct-chunked"
GENERATION_K = 5
SELECTED_REASON = (
    "No input truncation: unchunked, art-002 exceeds the model's 512-token limit; chunked, "
    "every unit fits. Its difference from me5-large-instruct is within noise."
)
LIMITATIONS = (
    "The best BM25, best dense, best new and selected configs were chosen on the same 77 "
    "answerable questions they are scored on; there is no held-out split, so their scores "
    "are optimistic.",
)
PACKAGES = ("numpy", "torch", "transformers", "sentence-transformers", "huggingface-hub")


def dense_name(spec: ModelSpec, chunk_tokens: int | None) -> str:
    return spec.name if chunk_tokens is None else f"{spec.name}-chunked"


def cache_path(cache_dir: Path, spec: ModelSpec, chunk_tokens: int | None, corpus_sha: str) -> Path:
    chunking = "articles" if chunk_tokens is None else f"chunks{chunk_tokens}"
    return cache_dir / f"{spec.name}-{spec.revision[:12]}-{chunking}-{corpus_sha[:16]}.npz"


def best(metrics: Mapping[str, Any], names: Sequence[str]) -> str:
    def key(item: tuple[int, str]) -> tuple[int, float, int, int]:
        position, name = item
        m = metrics[name]["overall"]
        return (m["recall@5"]["hits"], m[f"mrr@{MAX_K}"], m[f"recall@{MAX_K}"]["hits"], -position)

    return max(enumerate(names), key=key)[1]


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict[str, Any]:
    """Two-sided exact McNemar test: binomial(n = discordant pairs, p = 1/2)."""
    if len(a) != len(b):
        raise ValueError("paired outcomes must have the same length")
    a_only = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    b_only = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = a_only + b_only
    tail = sum(math.comb(n, i) for i in range(min(a_only, b_only) + 1)) / 2**n
    return {"a_only": a_only, "b_only": b_only, "p_value": round(min(1.0, 2 * tail), 6)}


def hits_at(
    questions: Sequence[Question], ranking: Mapping[str, Sequence[str]], k: int
) -> list[bool]:
    out = []
    for q in questions:
        rank = first_gold_rank(ranking[q.id], q.gold_articles)
        out.append(rank is not None and rank <= k)
    return out


def assemble(
    questions: Sequence[Question],
    rankings: Rankings,
    bm25_names: Sequence[str],
    dense_names: Sequence[str],
    selected: str = SELECTED,
) -> dict[str, Any]:
    """Add the hybrid run, score everything, pick the best configs and run the paired test.

    Per-question top-10 lists are kept only for the selected config and the reference.
    """
    first = retrieval.score_rankings(questions, rankings)["metrics"]
    best_bm25 = best(first, bm25_names)
    best_dense = best(first, dense_names)
    all_rankings = {
        **rankings,
        HYBRID: {
            q.id: [
                h.article_id for h in rrf([rankings[best_bm25][q.id], rankings[best_dense][q.id]])
            ]
            for q in questions
        },
    }
    if selected not in all_rankings:
        raise ValueError(f"selected config {selected} has no rankings")
    scored = retrieval.score_rankings(questions, all_rankings)
    candidates = [name for name in all_rankings if name not in BASELINES]
    best_new = best(scored["metrics"], candidates)
    test = mcnemar_exact(
        hits_at(questions, all_rankings[best_new], TEST_K),
        hits_at(questions, all_rankings[REFERENCE], TEST_K),
    )
    keep_top = {selected, REFERENCE}
    for entry in scored["questions"]:
        for name in all_rankings:
            if name not in keep_top:
                entry[name] = {"rank": entry[name]["rank"]}
    return {
        "selection": {
            "criterion": f"overall recall@5 hits, then mrr@{MAX_K}, then recall@{MAX_K} hits",
            "best_bm25": best_bm25,
            "best_dense": best_dense,
            "hybrid": {"rrf_k": RRF_K, "fuses": [best_bm25, best_dense]},
            "best_new": best_new,
        },
        "selected": {"config": selected, "top_k": GENERATION_K, "reason": SELECTED_REASON},
        "mcnemar": {
            "metric": f"recall@{TEST_K}",
            "a": best_new,
            "b": REFERENCE,
            "test": "exact binomial, two-sided",
            **test,
        },
        "limitations": list(LIMITATIONS),
        **scored,
    }


def bm25_entry(config: Config) -> dict[str, Any]:
    return {
        "name": config.name,
        "kind": "bm25",
        "strip_prefixes": config.strip_prefixes,
        "k1": config.k1,
        "b": config.b,
        "chunk_tokens": config.chunk_tokens,
    }


def dense_runs(
    questions: Sequence[Question],
    articles: Sequence[Mapping[str, Any]],
    specs: Sequence[ModelSpec],
    cache_dir: Path,
    corpus_sha: str,
    refresh: bool,
) -> tuple[dict[str, dict[str, list[str]]], list[dict[str, Any]], list[str]]:
    import torch

    from daleel.retrieval.dense import DenseIndex
    from daleel.retrieval.encoders import SentenceTransformerEncoder

    rankings: dict[str, dict[str, list[str]]] = {}
    entries: list[dict[str, Any]] = []
    log: list[str] = []
    texts = [q.question for q in questions]
    for spec in specs:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        encoder = SentenceTransformerEncoder(spec)
        load_s = time.perf_counter() - start
        weights_mib = torch.cuda.memory_allocated() / 2**20
        dtype = next(encoder.model.parameters()).dtype
        log.append(f"{spec.name}: loaded in {load_s:.1f}s, {dtype}, weights {weights_mib:.0f} MiB")
        for chunk_tokens in CHUNK_OPTIONS:
            name = dense_name(spec, chunk_tokens)
            cache = cache_path(cache_dir, spec, chunk_tokens, corpus_sha)
            if refresh:
                cache.unlink(missing_ok=True)
            start = time.perf_counter()
            index = DenseIndex(articles, encoder, chunk_tokens, cache=cache)
            encode_s = time.perf_counter() - start
            start = time.perf_counter()
            hits = index.search_many(texts)
            search_s = time.perf_counter() - start
            rankings[name] = {
                q.id: [h.article_id for h in hs] for q, hs in zip(questions, hits, strict=True)
            }
            lengths = encoder.token_counts(index.chunks.texts)
            truncated = sum(n > spec.max_seq_length for n in lengths)
            entries.append(
                {
                    "name": name,
                    "kind": "dense",
                    "model_id": spec.model_id,
                    "revision": spec.revision,
                    "license": spec.license,
                    "query_prompt": spec.query_prompt,
                    "document_prompt": "",
                    "max_seq_length": spec.max_seq_length,
                    "dtype": "float16",
                    "chunk_tokens": chunk_tokens,
                    "indexed_units": len(index.chunks.texts),
                    "longest_unit_tokens": max(lengths),
                    "truncated_units": truncated,
                }
            )
            source = "cache" if index.from_cache else f"encoded in {encode_s:.2f}s"
            log.append(
                f"  {name}: {len(lengths)} units ({source}), {len(texts)} queries "
                f"in {search_s:.2f}s, longest {max(lengths)} tokens, truncated {truncated}"
            )
        peak = torch.cuda.max_memory_allocated() / 2**20
        reserved = torch.cuda.max_memory_reserved() / 2**20
        log.append(f"  peak VRAM {peak:.0f} MiB allocated, {reserved:.0f} MiB reserved")
        del encoder, index
    return rankings, entries, log


def versions() -> dict[str, str]:
    import torch

    out = {"python": platform.python_version(), "daleel": daleel.__version__}
    out.update({p: metadata.version(p) for p in PACKAGES})
    out["cuda"] = str(torch.version.cuda)
    out["device"] = torch.cuda.get_device_name(0)
    return out


def run(
    data_dir: Path,
    output: Path,
    cache_dir: Path,
    model_names: Sequence[str],
    refresh: bool = False,
) -> int:
    try:
        inputs = retrieval.load_inputs(data_dir)
    except (GoldenError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    import torch

    if not torch.cuda.is_available():
        print("error: CUDA is not available", file=sys.stderr)
        return 1

    specs = [MODELS_BY_NAME[n] for n in model_names]
    if SELECTED not in {dense_name(s, c) for s in specs for c in CHUNK_OPTIONS}:
        print(f"error: --models must include the model of {SELECTED}", file=sys.stderr)
        return 1

    questions = inputs.questions
    articles = list(inputs.corpus.values())
    rankings: dict[str, dict[str, list[str]]] = {}
    indexed = 0
    for config in BM25_CONFIGS:
        rankings[config.name], indexed = retrieval.bm25_rankings(questions, articles, config)
    dense, dense_entries, log = dense_runs(
        questions, articles, specs, cache_dir, inputs.corpus_sha256, refresh
    )
    rankings.update(dense)
    assembled = assemble(
        questions, rankings, [c.name for c in BM25_CONFIGS], [e["name"] for e in dense_entries]
    )
    report = {
        "golden": inputs.golden.name,
        "golden_sha256": inputs.golden_sha256,
        "labor_law_sha256": inputs.corpus_sha256,
        "versions": versions(),
        "ks": list(KS),
        "chunk_tokens": CHUNK_TOKENS,
        "indexed_articles": indexed,
        "configs": [
            *(bm25_entry(c) for c in BM25_CONFIGS),
            *dense_entries,
            {"name": HYBRID, "kind": "rrf", **assembled["selection"]["hybrid"]},
        ],
        **assembled,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    golden.write_text(output, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print("\n".join(log))
    print()
    print(retrieval.table(report))
    print()
    selection, test = report["selection"], report["mcnemar"]
    print(
        f"best bm25 {selection['best_bm25']}, best dense {selection['best_dense']}, "
        f"best new {selection['best_new']}"
    )
    print(
        f"McNemar R@{TEST_K} {test['a']} vs {test['b']}: {test['a_only']} vs "
        f"{test['b_only']} discordant, p = {test['p_value']}"
    )
    print(f"selected {report['selected']['config']}, top {report['selected']['top_k']}")
    print()
    shown = {selection["best_new"], report["selected"]["config"]}
    print("\n".join(retrieval.missed_lines(report, questions, shown)))
    print(f"\nwrote {output}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m daleel.eval.compare",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, default=fetch.DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--models", nargs="+", choices=list(MODELS_BY_NAME), default=[m.name for m in MODELS]
    )
    parser.add_argument("--refresh", action="store_true", help="re-encode, ignoring the cache")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return run(args.data_dir, args.output, args.cache_dir, args.models, args.refresh)


if __name__ == "__main__":
    raise SystemExit(main())
