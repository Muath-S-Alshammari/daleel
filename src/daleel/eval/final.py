"""Run the pre-registered final evaluation in configs/final_eval.json.

uv run --group llm python -m daleel.eval.final --set dev                      dry run, writes
                                                                             runs/final_dev_*
uv run --group llm python -m daleel.eval.final --set golden --confirm-final   the final run, writes
                                                                             results/generation/final_*

The golden run needs both --set golden and --confirm-final, and stops if a golden result already
exists. --set dev runs the same code path and writes only to runs/.

Before any model loads, the config is checked against the code: question set and corpus sha256,
generator and verifier revisions, decoding, retriever and top_k, gate checks and thresholds,
perturbation types and metric names. Any difference stops the run; so does a loaded generator
whose revision or decoding differs from the config.

Records: every question as written, a twin for each twin-eligible answerable question, and one
perturbed writing per type for each answerable question (daleel.eval.perturb). Retrieval runs
once. Each generator answers every record, one model on the GPU at a time and the verifier model
last, so the same loaded ALLaM then scores G6 for both generators. Records are scored after
G1-G6 with daleel.generation.rescore.
"""

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from importlib import metadata
from pathlib import Path
from typing import Any

from daleel.corpus import fetch
from daleel.eval import perturb, retrieval
from daleel.eval.compare import DEFAULT_CACHE, GENERATION_K, SELECTED, mcnemar_exact, versions
from daleel.eval.golden import ANSWERABLE, DEV, GOLDEN, SETS, GoldenError, Question, QuestionSet
from daleel.eval.retrieval import wilson
from daleel.generation import rescore
from daleel.generation.citations import label_index
from daleel.generation.gate import CHECKS, LOW_VERIFY, MIN_SUPPORT, MIN_VERIFY, MODEL_REFUSAL
from daleel.generation.llm import MAX_NEW_TOKENS, MODELS_BY_ID
from daleel.generation.pipeline import selected_retriever
from daleel.generation.rescore import ANSWER, REFUSE, Row
from daleel.generation.run import ORIGINAL, TWIN, Job, expand, log
from daleel.generation.verify import MODEL_ID as VERIFIER_ID
from daleel.generation.verify import Verification

DEFAULT_CONFIG = Path("configs") / "final_eval.json"
OUTPUT_DIRS = {GOLDEN.folder: Path("results") / "generation", DEV.folder: Path("runs")}
PERTURBED = "perturbed_"
GATE_LABELS = ("G1", "G2", "G3", "G4", "G5", "G6")
METRICS = (
    "correctly_refused",
    "correct",
    "answered",
    "citation_accuracy",
    "key_fact_accuracy",
    "gate_reasons",
    "interval",
    "subsets",
    "key_fact_matching",
)
DECODING = "greedy"
EXTRA_PACKAGES = ("accelerate", "bitsandbytes")


def config_problems(
    config: Mapping[str, Any], qset: QuestionSet, sha: str, corpus_sha: str
) -> list[str]:
    """Every place the config and the code or data disagree."""
    out: list[str] = []

    def expect(name: str, got: Any, want: Any) -> None:
        if got != want:
            out.append(f"{name}: config has {got!r}, code or data has {want!r}")

    try:
        expect(
            f"question_sets.{qset.folder}.sha256",
            config["question_sets"][qset.folder]["sha256"],
            sha,
        )
        expect("labor_law_sha256", config["labor_law_sha256"], corpus_sha)
        names = [g["name"] for g in config["generators"]]
        expect("generator names", len(set(names)), len(names))
        for g in config["generators"]:
            spec = MODELS_BY_ID.get(g["model_id"])
            expect(f"generators.{g['name']}.revision", g["revision"], spec and spec.revision)
        expect("decoding.strategy", config["decoding"]["strategy"], DECODING)
        expect("decoding.max_new_tokens", config["decoding"]["max_new_tokens"], MAX_NEW_TOKENS)
        retriever = config["retriever"]
        spec, chunk_tokens = selected_retriever()
        expect("retriever.config", retriever["config"], SELECTED)
        expect("retriever.model_id", retriever["model_id"], spec.model_id)
        expect("retriever.revision", retriever["revision"], spec.revision)
        expect("retriever.chunk_tokens", retriever["chunk_tokens"], chunk_tokens)
        expect("retriever.top_k", retriever["top_k"], GENERATION_K)
        gate = config["gate"]
        expect(
            "gate.checks",
            gate["checks"],
            dict(zip(GATE_LABELS, (*CHECKS, LOW_VERIFY), strict=True)),
        )
        expect("gate.min_support", gate["min_support"], MIN_SUPPORT)
        expect("gate.min_verify", gate["min_verify"], MIN_VERIFY)
        expect("verifier.model_id", config["verifier"]["model_id"], VERIFIER_ID)
        expect(
            "verifier.revision", config["verifier"]["revision"], MODELS_BY_ID[VERIFIER_ID].revision
        )
        expect("perturbation_types", config["perturbation_types"], list(perturb.TYPES))
        expect("metrics", list(config["metrics"]), list(METRICS))
        comparison = config["comparison"]
        expect("comparison models", {comparison["a"], comparison["b"]} <= set(names), True)
    except (KeyError, TypeError) as exc:
        out.append(f"config is missing or misshapes {exc}")
    return out


def generator_problems(
    entry: Mapping[str, Any], decoding: Mapping[str, Any], info: Mapping[str, Any]
) -> list[str]:
    want = {
        "revision": entry["revision"],
        "decoding": decoding["strategy"],
        "max_new_tokens": decoding["max_new_tokens"],
        "quantization": decoding["quantization"],
    }
    return [
        f"{entry['name']}: loaded {key} {info[key]!r}, config has {value!r}"
        for key, value in want.items()
        if info[key] != value
    ]


def make_jobs(
    records: Sequence[Question], types: Sequence[str]
) -> tuple[list[Job], dict[str, list[str]]]:
    """Originals and twins, then perturbations; and per type the ids it did not apply to."""
    jobs = expand(records, (), twins=True)
    not_applicable: dict[str, list[str]] = {t: [] for t in types}
    for q in records:
        if q.type != ANSWERABLE:
            continue
        written = perturb.variants(q.question)
        for t in types:
            if written[t] is None:
                not_applicable[t].append(q.id)
            else:
                jobs.append(Job(replace(q, question=written[t]), PERTURBED + t, ()))
    return jobs, not_applicable


@dataclass(frozen=True)
class Outcome:
    id: str
    variant: str
    expected: str
    excluded: str | None
    amended: bool | None
    answered: bool
    correct: bool
    gold_cited: bool | None
    key_facts: bool | None
    reason: str | None
    cited: list[str]
    support: float | None
    verify: float | None


def outcomes(
    records: Sequence[Mapping[str, Any]],
    questions: Mapping[str, Question],
    corpus: Mapping[str, Mapping[str, Any]],
    checks: Sequence[Verification | None],
) -> tuple[list[Outcome], list[Row]]:
    rows, verdicts = rescore.score(records, questions, corpus, {}, checks)
    out = []
    for r, row, v in zip(records, rows, verdicts, strict=True):
        q = questions[r["id"]]
        judged = row.gate == ANSWER and row.expected == ANSWER
        out.append(
            Outcome(
                id=row.id,
                variant=row.variant,
                expected=row.expected,
                excluded=row.excluded,
                amended=q.amended,
                answered=row.gate == ANSWER,
                correct=row.gate_correct,
                gold_cited=bool(set(q.gold_articles) & set(v.cited)) if judged else None,
                key_facts=rescore.key_facts_found(r["output"], q) if judged else None,
                reason=row.reason,
                cited=list(v.cited),
                support=row.support,
                verify=row.verify,
            )
        )
    return out, rows


def rate(hits: int, n: int) -> dict[str, Any]:
    lo, hi = wilson(hits, n)
    return {
        "hits": hits,
        "n": n,
        "value": round(hits / n, 6) if n else None,
        "ci95": [round(lo, 6), round(hi, 6)],
    }


def record_sets(
    found: Sequence[Outcome], types: Sequence[str]
) -> dict[str, tuple[str, list[Outcome]]]:
    """Set name to its expected outcome and counted records."""
    counted = [o for o in found if o.excluded is None]
    answerable = [o for o in counted if o.variant == ORIGINAL and o.expected == ANSWER]
    unanswerable = [o for o in counted if o.variant == ORIGINAL and o.expected == REFUSE]
    twins = [o for o in counted if o.variant == TWIN]
    return {
        "answerable": (ANSWER, answerable),
        "answerable_amended": (ANSWER, [o for o in answerable if o.amended]),
        "answerable_not_amended": (ANSWER, [o for o in answerable if not o.amended]),
        "unanswerable": (REFUSE, unanswerable),
        "twins": (REFUSE, twins),
        "should_refuse": (REFUSE, unanswerable + twins),
        "perturbations": (ANSWER, [o for o in counted if o.variant.startswith(PERTURBED)]),
        **{
            f"perturbations_{t}": (ANSWER, [o for o in counted if o.variant == PERTURBED + t])
            for t in types
        },
    }


def set_metrics(expected: str, group: Sequence[Outcome]) -> dict[str, Any]:
    if expected == REFUSE:
        return {"correctly_refused": rate(sum(not o.answered for o in group), len(group))}
    answered = [o for o in group if o.answered]
    return {
        "correct": rate(sum(o.correct for o in group), len(group)),
        "answered": rate(len(answered), len(group)),
        "citation_accuracy": rate(sum(bool(o.gold_cited) for o in answered), len(answered)),
        "key_fact_accuracy": rate(sum(bool(o.key_facts) for o in answered), len(answered)),
    }


def gate_reasons(found: Sequence[Outcome]) -> dict[str, dict[str, int]]:
    counted = [o for o in found if o.excluded is None]
    return {
        name or "answered": {
            want: sum(o.reason == name and o.expected == want for o in counted)
            for want in (ANSWER, REFUSE)
        }
        for name in (MODEL_REFUSAL, *CHECKS, LOW_VERIFY, None)
    }


def stages(rows: Sequence[Row]) -> dict[str, dict[str, str]]:
    """Originals and counted twins before the gate, after G1-G5 and after G1-G6."""
    counted = [r for r in rows if r.excluded is None and r.variant in (ORIGINAL, TWIN)]
    refuse = [r for r in counted if r.expected == REFUSE]
    answer = [r for r in counted if r.expected == ANSWER]
    out = {}
    for stage, (outcome, ok) in {
        "before_gate": ("raw", "raw_correct"),
        "g1_g5": ("g5", "g5_correct"),
        "g1_g6": ("gate", "gate_correct"),
    }.items():
        out[stage] = {
            "correctly_refused": f"{sum(getattr(r, ok) for r in refuse)}/{len(refuse)}",
            "correct": f"{sum(getattr(r, ok) for r in answer)}/{len(answer)}",
            "answered": f"{sum(getattr(r, outcome) == ANSWER for r in answer)}/{len(answer)}",
        }
    return out


def compare_models(
    a: Sequence[Outcome], b: Sequence[Outcome], a_name: str, b_name: str
) -> dict[str, Any]:
    """Exact McNemar on final correctness, one pair per question as written."""
    a_by = {o.id: o.correct for o in a if o.variant == ORIGINAL}
    b_by = {o.id: o.correct for o in b if o.variant == ORIGINAL}
    ids = sorted(a_by.keys() & b_by.keys())
    test = mcnemar_exact([a_by[i] for i in ids], [b_by[i] for i in ids])
    return {
        "a": a_name,
        "b": b_name,
        "test": "exact McNemar, two-sided",
        "pairs": len(ids),
        "a_correct": sum(a_by[i] for i in ids),
        "b_correct": sum(b_by[i] for i in ids),
        **test,
    }


def output_paths(output_dir: Path, qset: QuestionSet, name: str) -> tuple[Path, Path]:
    stem = f"final_{name}" if qset == GOLDEN else f"final_{qset.folder}_{name}"
    return output_dir / f"{stem}.json", output_dir / f"{stem}.jsonl"


def summary_lines(name: str, report: Mapping[str, Any]) -> list[str]:
    out = [f"{name} ({report['generator']['model_id']}), {report['set']}, after G1-G6:"]
    for set_name, metrics in report["metrics"].items():
        cells = []
        for metric, m in metrics.items():
            ci = f"[{m['ci95'][0]:.2f},{m['ci95'][1]:.2f}]"
            cells.append(f"{metric} {m['hits']}/{m['n']} {ci}")
        out.append(f"  {set_name}: " + "; ".join(cells))
    reasons = ", ".join(
        f"{k} {v[ANSWER]}/{v[REFUSE]}" for k, v in report["gate_reasons"].items() if sum(v.values())
    )
    out.append(f"  gate reasons (should answer/should refuse): {reasons}")
    for stage, counts in report["stages"].items():
        out.append(
            f"  originals and twins {stage}: " + ", ".join(f"{k} {v}" for k, v in counts.items())
        )
    skipped = {t: len(ids) for t, ids in report["perturbations_not_applicable"].items() if ids}
    out.append(f"  perturbations not applicable: {skipped or 'none'}")
    out.append(f"  twins excluded: {report['twins_excluded'] or 'none'}")
    return out


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def run(
    config_path: Path, data_dir: Path, cache_dir: Path, qset: QuestionSet, output_dir: Path
) -> int:
    try:
        config_bytes = config_path.read_bytes()
        config = json.loads(config_bytes)
        inputs = retrieval.load_inputs(data_dir, qset)
    except (GoldenError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    found = config_problems(config, qset, inputs.sha256, inputs.corpus_sha256)
    if found:
        print(f"error: {config_path} does not match the code:", *found, sep="\n  ", file=sys.stderr)
        return 1
    entries = {g["name"]: g for g in config["generators"]}
    paths = {name: output_paths(output_dir, qset, name) for name in entries}
    done = [str(p[0]) for p in paths.values() if p[0].exists()]
    if qset == GOLDEN and done:
        print(f"error: {done} exist; the golden run is done once", file=sys.stderr)
        return 1
    types = config["perturbation_types"]
    jobs, not_applicable = make_jobs(inputs.records, types)

    import torch

    if not torch.cuda.is_available():
        print("error: CUDA is not available", file=sys.stderr)
        return 1

    from daleel.generation.llm import HFGenerator
    from daleel.generation.run import free_gpu, make_record, retrieve_jobs
    from daleel.generation.verify import Verifier

    corpus = inputs.corpus
    try:
        hits = retrieve_jobs(corpus, inputs.corpus_sha256, cache_dir, jobs)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    log(f"retrieved {len(jobs)} records with {SELECTED}, top {GENERATION_K}")
    labels = label_index(corpus.values())
    verifier_id = config["verifier"]["model_id"]
    order = sorted(entries.values(), key=lambda g: g["model_id"] == verifier_id)
    records: dict[str, list[dict[str, Any]]] = {}
    infos: dict[str, dict[str, Any]] = {}
    verifier_model = None
    for entry in order:
        name = entry["name"]
        start = time.perf_counter()
        generator = HFGenerator(
            MODELS_BY_ID[entry["model_id"]], max_new_tokens=config["decoding"]["max_new_tokens"]
        )
        infos[name] = generator.info()
        problems = generator_problems(entry, config["decoding"], infos[name])
        if problems:
            print("error:", *problems, sep="\n  ", file=sys.stderr)
            return 1
        seconds = time.perf_counter() - start
        log(f"loaded {entry['model_id']}@{infos[name]['revision']} in {seconds:.1f}s")
        records[name] = []
        paths[name][1].parent.mkdir(parents=True, exist_ok=True)
        with paths[name][1].open("w", encoding="utf-8", newline="\n") as raw:
            for i, (job, job_hits) in enumerate(zip(jobs, hits, strict=True), 1):
                record = make_record(qset, job, job_hits, corpus, generator, infos[name], labels)
                raw.write(json.dumps(record, ensure_ascii=False) + "\n")
                raw.flush()
                records[name].append(record)
                if i % 50 == 0:
                    log(f"  {name}: {i}/{len(jobs)}")
        if entry["model_id"] == verifier_id:
            verifier_model = generator
        else:
            del generator
            free_gpu()
    if verifier_model is None:
        verifier_model = HFGenerator(MODELS_BY_ID[verifier_id])
    verifier = Verifier(verifier_model)
    checks = {}
    for name, recs in records.items():
        start = time.perf_counter()
        checks[name] = rescore.verify_answered(verifier, recs, rescore.g1_g5(recs, corpus), corpus)
        log(f"G6 for {name} in {time.perf_counter() - start:.1f}s")
    verifier_info = {**config["verifier"], **verifier.info()}
    del verifier, verifier_model
    free_gpu()

    questions = {q.id: q for q in inputs.records}
    scored = {name: outcomes(records[name], questions, corpus, checks[name]) for name in entries}
    a, b = config["comparison"]["a"], config["comparison"]["b"]
    comparison = compare_models(scored[a][0], scored[b][0], a, b)
    environment = {**versions(), **{p: metadata.version(p) for p in EXTRA_PACKAGES}}
    for name, entry in entries.items():
        found_outcomes, rows = scored[name]
        report = {
            "protocol": config["protocol"],
            "config": config_path.as_posix(),
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "set": qset.name,
            "questions_sha256": inputs.sha256,
            "labor_law_sha256": inputs.corpus_sha256,
            "generator": {"name": name, "role": entry["role"], **infos[name]},
            "verifier": verifier_info,
            "retriever": config["retriever"],
            "gate": {k: config["gate"][k] for k in ("min_support", "min_verify")},
            "versions": environment,
            "records_run": len(jobs),
            "perturbations_not_applicable": not_applicable,
            "twins_excluded": {o.id: o.excluded for o in found_outcomes if o.excluded},
            "metrics": {
                set_name: set_metrics(want, group)
                for set_name, (want, group) in record_sets(found_outcomes, types).items()
            },
            "gate_reasons": gate_reasons(found_outcomes),
            "stages": stages(rows),
            "comparison": comparison,
            "generation_seconds": round(sum(r["seconds"] for r in records[name]), 2),
            "records": [asdict(o) for o in found_outcomes],
        }
        write_json(paths[name][0], report)
        print("\n".join(summary_lines(name, report)), end="\n\n")
    print(
        f"McNemar on {comparison['pairs']} questions as written, {a} vs {b}: correct "
        f"{comparison['a_correct']} vs {comparison['b_correct']}, discordant "
        f"{comparison['a_only']} vs {comparison['b_only']}, p = {comparison['p_value']}"
    )
    for json_path, jsonl_path in paths.values():
        print(f"wrote {json_path} and {jsonl_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m daleel.eval.final",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--set", choices=list(SETS), required=True, dest="qset")
    parser.add_argument(
        "--confirm-final", action="store_true", help="required to run the golden set"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=fetch.DEFAULT_DATA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args(argv)
    qset = SETS[args.qset]
    if qset == GOLDEN and not args.confirm_final:
        print("error: the golden run is the final evaluation; add --confirm-final", file=sys.stderr)
        return 2
    if qset != GOLDEN and args.confirm_final:
        print("error: --confirm-final is only for --set golden", file=sys.stderr)
        return 2
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return run(args.config, args.data_dir, args.cache_dir, qset, OUTPUT_DIRS[qset.folder])


if __name__ == "__main__":
    raise SystemExit(main())
