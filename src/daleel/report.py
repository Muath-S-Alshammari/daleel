"""Write the generated sections of README.md from the committed result and data files.

uv run python -m daleel.report                 rewrite the sections between the README markers
uv run python -m daleel.report --check         exit 1 if README.md is out of date
uv run python -m daleel.report --snapshot-dev  copy the comparison and gate stages of the dev dry
                                               run from runs/ into docs/dev_summary.json

Each generated section sits between <!-- BEGIN GENERATED: name --> and <!-- END GENERATED: name -->.
Every number in them is read from results/retrieval/comparison.json, from
results/generation/final_<name>.json for each generator in configs/final_eval.json, from the
corpus, golden and dev metadata under data/, and from docs/dev_summary.json (runs/ is not
committed). Text outside the markers is written by hand and holds no metrics. Intervals are Wilson
score 95%, as in the result files.
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daleel.eval.retrieval import wilson
from daleel.generation.llm import DEFAULT_MODEL

README = Path("README.md")
CONFIG = Path("configs") / "final_eval.json"
COMPARISON = Path("results") / "retrieval" / "comparison.json"
GENERATION = Path("results") / "generation"
CORPUS_META = Path("data") / "corpus" / "labor_law.meta.json"
VERIFICATION = Path("data") / "corpus" / "verification.json"
SOURCES = Path("data") / "sources.json"
GOLDEN_META = Path("data") / "golden" / "golden_v1.meta.json"
DEV_META = Path("data") / "dev" / "dev_v1.meta.json"
DEV_SUMMARY = Path("docs") / "dev_summary.json"
RUNS = Path("runs")

BEGIN = "<!-- BEGIN GENERATED: {} -->"
END = "<!-- END GENERATED: {} -->"

GATE_TEXT = {
    "no_citation": "no citation maps to a corpus article",
    "unparsed_or_unknown": "a citation is malformed or names no corpus article",
    "outside_context": "a cited article was not in the retrieved context",
    "number_not_grounded": "a quantity in the answer is in no cited article with the same value",
    "low_support": "under {min_support} of the answer's content words are in the cited articles",
    "low_verify": (
        "a second pass of {verifier} asks whether the cited articles answer the question; "
        "refused when P(yes) / (P(yes) + P(no)) is under {min_verify}"
    ),
}
STAGES = {"before_gate": "before gate", "g1_g5": "G1-G5", "g1_g6": "G1-G6"}
ANSWER_METRICS = ("correct", "answered", "citation_accuracy", "key_fact_accuracy")
ALPHA = 0.05


class ReportError(ValueError):
    pass


@dataclass(frozen=True)
class Inputs:
    config: dict[str, Any]
    comparison: dict[str, Any]
    finals: dict[str, dict[str, Any]]
    corpus: dict[str, Any]
    verification: dict[str, Any]
    sources: dict[str, Any]
    golden: dict[str, Any]
    dev: dict[str, Any]
    dev_summary: dict[str, Any]


def read(root: Path, path: Path) -> Any:
    return json.loads((root / path).read_text(encoding="utf-8"))


def load(root: Path) -> Inputs:
    config = read(root, CONFIG)
    return Inputs(
        config=config,
        comparison=read(root, COMPARISON),
        finals={
            g["name"]: read(root, GENERATION / f"final_{g['name']}.json")
            for g in config["generators"]
        },
        corpus=read(root, CORPUS_META),
        verification=read(root, VERIFICATION),
        sources=read(root, SOURCES),
        golden=read(root, GOLDEN_META),
        dev=read(root, DEV_META),
        dev_summary=read(root, DEV_SUMMARY),
    )


def short(model_id: str) -> str:
    return model_id.rsplit("/", 1)[-1]


def rate(m: Mapping[str, Any]) -> str:
    """hits/n, value and interval of a rate as the result files store it."""
    if not m["n"]:
        return f"{m['hits']}/0"
    lo, hi = m["ci95"]
    return f"{m['hits']}/{m['n']} {m['value']:.2f} [{lo:.2f}, {hi:.2f}]"


def fraction(text: str) -> str:
    """A stage count such as 70/77, with its value and Wilson interval."""
    hits, n = (int(x) for x in text.split("/"))
    return rate({"hits": hits, "n": n, "value": hits / n if n else None, "ci95": wilson(hits, n)})


def pvalue(p: float) -> str:
    return f"{p:.2g}"


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def names(inp: Inputs) -> dict[str, str]:
    """Generator name to the short model name, in config order."""
    return {name: short(r["generator"]["model_id"]) for name, r in inp.finals.items()}


def roles(inp: Inputs) -> tuple[str, str]:
    by_role = {g["role"]: g["name"] for g in inp.config["generators"]}
    return by_role["primary"], by_role["comparison"]


def pipeline(inp: Inputs) -> list[str]:
    by_id = {r["generator"]["model_id"]: r for r in inp.finals.values()}
    default = by_id[DEFAULT_MODEL]
    gen, ret, gate = default["generator"], default["retriever"], default["gate"]
    others = ", ".join(f"{short(m)} (`{m}`)" for m in by_id if m != DEFAULT_MODEL)
    params = {**gate, "verifier": short(default["verifier"]["model_id"])}
    lines = [
        f"- Retrieval: `{ret['config']}` ({ret['model_id']}). Articles are split into chunks of at"
        f" most {ret['chunk_tokens']} tokens; chunk scores are max-pooled per article and the top"
        f" {ret['top_k']} articles go into the prompt.",
        f"- Generation: {short(DEFAULT_MODEL)} (`{DEFAULT_MODEL}`) by default; {others} is the"
        f" other option. Both run with {gen['quantization']}, {gen['decoding']} decoding, at most"
        f" {gen['max_new_tokens']} new tokens.",
        "- Evidence gate: an output containing the refusal sentence is a model refusal. Otherwise"
        " the checks run in order and the first failure replaces the answer with the refusal.",
    ]
    for label, check in inp.config["gate"]["checks"].items():
        lines.append(f"  - {label} `{check}`: {GATE_TEXT[check].format(**params)}.")
    return lines


def corpus(inp: Inputs) -> list[str]:
    meta, summary = inp.corpus, inp.verification["summary"]
    by_role = {s["role"]: s for s in inp.sources["sources"]}
    text, ref = by_role["text"], by_role["reference"]
    status, basis, fixes = meta["by_status"], meta["by_basis"], meta["reference_corrections"]
    causes = ", ".join(
        f"{cause.replace('_', ' ')}: {n}" for cause, n in summary["flagged_by_cause"].items() if n
    )
    fix_sources = ", ".join(f"{n} from {source}" for source, n in fixes["by_source"].items())
    return [
        f"- Text: {text['publisher']}, {text['url']} (retrieved {text['retrieved_at'][:10]},"
        f" sha256 `{text['sha256'][:12]}`).",
        f"- Reference for checking only: {ref['publisher']}, {ref['url']} (retrieved"
        f" {ref['retrieved_at'][:10]}).",
        f"- {meta['records']} article records: {status['in_force']} in force,"
        f" {status['repealed']} repealed, {status['needs_review']} awaiting review. Only in-force"
        " articles are indexed.",
        f"- Text basis of the records: {basis['original']} original text,"
        f" {basis['auto_replacement']} whole-article replacements from amendment notes,"
        f" {basis['added']} added articles, {basis['manual_override']} reviewed texts for"
        " partial amendments.",
        f"- {fixes['applied']} reference corrections in {fixes['articles']} articles"
        f" ({fix_sources}).",
        f"- Check against the HRSD consolidated PDF: {summary['scored']} in-force articles"
        f" compared by normalized character counts, {summary['identical']} identical,"
        f" {summary['flagged']} flagged and reviewed ({causes}),"
        f" {summary['status_mismatches']} status mismatches, {summary['pdf_unmatched']} PDF"
        f" articles with no corpus match ({summary['pdf_unmatched_repealed']} of them repealed).",
        f"- data/corpus/labor_law.jsonl sha256 `{meta['labor_law_sha256'][:12]}`.",
    ]


def design(inp: Inputs) -> list[str]:
    sets = {"golden_v1": (inp.golden, "golden_sha256"), "dev_v1": (inp.dev, "dev_sha256")}
    rows = []
    for name, (meta, sha_key) in sets.items():
        c, sha = meta["counts"], meta[sha_key]
        rows.append(
            [
                name,
                str(c["total"]),
                str(c["answerable"]),
                str(c["unanswerable"]),
                str(c["amended"]),
                str(c["twin"]),
                f"`{sha[:12]}`",
            ]
        )
    header = ["Set", "Questions", "Answerable", "Unanswerable", "Amended", "Twins", "sha256"]
    reasons = ", ".join(
        f"{reason.replace('_', ' ')} {n}"
        for reason, n in inp.golden["counts"]["unanswerable_by_reason"].items()
    )
    run = inp.finals[roles(inp)[0]]
    m = run["metrics"]
    originals = m["answerable"]["correct"]["n"] + m["unanswerable"]["correctly_refused"]["n"]
    skipped = ", ".join(f"{t} {len(ids)}" for t, ids in run["perturbations_not_applicable"].items())
    return [
        *table(header, rows),
        "",
        f"Golden unanswerable questions by reason: {reasons}.",
        "",
        f"Records per generator in the golden run: {run['records_run']} ({originals} questions as"
        f" written, {m['twins']['correctly_refused']['n']} twins,"
        f" {m['perturbations']['correct']['n']} perturbed writings). Questions a perturbation"
        f" type leaves unchanged give no record: {skipped}.",
        "",
        f"Protocol registered {inp.config['registered']} in configs/final_eval.json, before the"
        " golden run.",
    ]


def retrieval_section(inp: Inputs) -> list[str]:
    comp = inp.comparison
    selected = comp["selected"]["config"]
    rows = []
    for config in comp["configs"]:
        name = config["name"]
        m = comp["metrics"][name]["overall"]
        rows.append(
            [
                f"{name} (selected)" if name == selected else name,
                f"{m['recall@1']['value']:.2f}",
                f"{m['recall@3']['value']:.2f}",
                rate({**m["recall@5"], "n": m["n"]}),
                f"{m['recall@10']['value']:.2f}",
                f"{m['mrr@10']:.2f}",
            ]
        )
    n = comp["metrics"][selected]["overall"]["n"]
    test = comp["mcnemar"]
    return [
        "### Retrieval",
        "",
        f"Answerable golden questions, n = {n}; a hit is any gold article in the top k."
        f" Generation uses `{selected}` with top {comp['selected']['top_k']}.",
        "",
        *table(["Config", "R@1", "R@3", "R@5 [95% CI]", "R@10", "MRR@10"], rows),
        "",
        f"Exact McNemar on R@5, {test['a']} vs {test['b']}: {test['a_only']} questions found only"
        f" by {test['a']}, {test['b_only']} only by {test['b']}, p = {pvalue(test['p_value'])}.",
        "",
        *(f"Note: {note}" for note in comp["limitations"]),
    ]


def stages_section(inp: Inputs) -> list[str]:
    rows = []
    for name, model in names(inp).items():
        for stage, label in STAGES.items():
            s = inp.finals[name]["stages"][stage]
            rows.append(
                [
                    model,
                    label,
                    fraction(s["correct"]),
                    fraction(s["answered"]),
                    fraction(s["correctly_refused"]),
                ]
            )
    header = ["Generator", "Stage", "Correct", "Answered", "Correctly refused"]
    return [
        "### Generation by gate stage",
        "",
        "Questions as written and their twins. Correct and answered are over should-answer"
        " records, correctly refused over should-refuse records (unanswerable questions and"
        " twins). Each cell is hits/n, rate [95% CI].",
        "",
        *table(header, rows),
    ]


def final_section(inp: Inputs) -> list[str]:
    models = names(inp)
    sets = {
        "answerable": ANSWER_METRICS,
        "unanswerable": ("correctly_refused",),
        "twins": ("correctly_refused",),
        "should_refuse": ("correctly_refused",),
    }
    rows = [
        [s, metric, *(rate(inp.finals[name]["metrics"][s][metric]) for name in models)]
        for s, metrics in sets.items()
        for metric in metrics
    ]
    return [
        "### After the full gate (G1-G6)",
        "",
        "Citation and key-fact accuracy are over answered records.",
        "",
        *table(["Record set", "Metric", *models.values()], rows),
    ]


def perturbation_section(inp: Inputs) -> list[str]:
    models = names(inp)
    types = inp.config["perturbation_types"]
    rows = [
        [
            label,
            *(rate(inp.finals[name]["metrics"][key]["correct"]) for name in models),
            *(rate(inp.finals[name]["metrics"][key]["answered"]) for name in models),
        ]
        for label, key in [*((t, f"perturbations_{t}") for t in types), ("all", "perturbations")]
    ]
    header = [
        "Type",
        *(f"{m} correct" for m in models.values()),
        *(f"{m} answered" for m in models.values()),
    ]
    return [
        "### Writing perturbations",
        "",
        "Each answerable question rewritten once per type; expected outcome: answer.",
        "",
        *table(header, rows),
    ]


def amended_section(inp: Inputs) -> list[str]:
    models = names(inp)
    comp = inp.comparison
    selected = comp["metrics"][comp["selected"]["config"]]
    rows = [
        [
            label,
            rate({**selected[subset]["recall@5"], "n": selected[subset]["n"]}),
            *(rate(inp.finals[name]["metrics"][key]["correct"]) for name in models),
        ]
        for label, subset, key in (
            ("amended", "amended", "answerable_amended"),
            ("not amended", "not_amended", "answerable_not_amended"),
        )
    ]
    header = ["Answerable subset", "Retrieval R@5", *(f"{m} correct" for m in models.values())]
    return [
        "### Amended articles",
        "",
        "Answerable questions whose gold article was amended since the original text, against"
        " the rest.",
        "",
        *table(header, rows),
    ]


def gate_section(inp: Inputs) -> list[str]:
    models = names(inp)
    labels = {check: f"{label} {check}" for label, check in inp.config["gate"]["checks"].items()}
    labels |= {"model_refusal": "model refusal", "answered": "passed, answered"}
    first = inp.finals[next(iter(models))]["gate_reasons"]
    rows = [
        [
            labels[reason],
            *(
                str(inp.finals[name]["gate_reasons"][reason][want])
                for name in models
                for want in ("answer", "refuse")
            ),
        ]
        for reason in first
    ]
    header = [
        "Outcome",
        *(f"{m} {want}" for m in models.values() for want in ("should answer", "should refuse")),
    ]
    records = inp.finals[next(iter(models))]["records_run"]
    return [
        "### Gate reasons",
        "",
        f"All {records} records per generator, by the first reason a record was refused, or"
        " passed.",
        "",
        *table(header, rows),
    ]


def comparison_section(inp: Inputs) -> list[str]:
    models = names(inp)
    c = inp.finals[roles(inp)[0]]["comparison"]
    test = c["test"][:1].upper() + c["test"][1:]
    seconds = ", ".join(
        f"{models[name]} {inp.finals[name]['generation_seconds']:.0f} s" for name in models
    )
    return [
        "### Generator comparison",
        "",
        f"{test}, one pair per question as written (n = {c['pairs']}). Outcome"
        " after G1-G6: a correct answer to an answerable question or a refusal of an"
        f" unanswerable one. Expected outcomes: {models[c['a']]} {c['a_correct']},"
        f" {models[c['b']]} {c['b_correct']};"
        f" discordant {c['a_only']} ({models[c['a']]} only) vs {c['b_only']}"
        f" ({models[c['b']]} only); p = {pvalue(c['p_value'])}.",
        "",
        f"Generation time over all records: {seconds}.",
    ]


def results(inp: Inputs) -> list[str]:
    sections = (
        retrieval_section,
        stages_section,
        final_section,
        perturbation_section,
        amended_section,
        gate_section,
        comparison_section,
    )
    lines: list[str] = []
    for section in sections:
        if lines:
            lines.append("")
        lines += section(inp)
    return lines


def findings(inp: Inputs) -> list[str]:
    models = names(inp)
    primary, other = roles(inp)
    a, b = models[primary], models[other]

    def split(c: Mapping[str, Any]) -> tuple[dict[str, int], dict[str, int]]:
        return (
            {c["a"]: c["a_correct"], c["b"]: c["b_correct"]},
            {c["a"]: c["a_only"], c["b"]: c["b_only"]},
        )

    dev = inp.dev_summary["comparison"]
    _, dev_only = split(dev)
    significance = "significant" if dev["p_value"] < ALPHA else "not significant"
    gold = inp.finals[primary]["comparison"]
    _, gold_only = split(gold)
    st = inp.finals[other]["stages"]
    dev_st = inp.dev_summary["stages"][other]
    low_verify = inp.finals[other]["gate_reasons"]["low_verify"]["answer"]
    records = inp.finals[other]["records_run"]
    return [
        f"- {a} was the pre-registered primary generator. On the dev set ({dev['pairs']}"
        f" questions) {b} was ahead: discordant {dev_only[primary]} {a}-only vs"
        f" {dev_only[other]} {b}-only, exact McNemar p = {pvalue(dev['p_value'])},"
        f" {significance}. {a} was still kept as the primary for cost: it is faster, needs less"
        " VRAM, and one model serves for both generation and verification.",
        "- The dev dry run used an earlier draft of configs/final_eval.json (config_sha256"
        f" `{inp.dev_summary['config_sha256'][:12]}`), before the digits perturbation was dropped"
        " and the key-fact rule was documented. The golden run used the committed config"
        f" (`{inp.finals[primary]['config_sha256'][:12]}`).",
        f"- On the golden set the discordant questions split {gold_only[other]} for {b} and"
        f" {gold_only[primary]} for {a} (p = {pvalue(gold['p_value'])}). The default generator"
        f" was switched to {b} after this run. The switch is post hoc, but {b}'s golden numbers"
        " are still held out: no prompt, threshold or other setting was tuned on golden, and"
        f" configs/final_eval.json still records {a} as the primary.",
        f"- The gate's thresholds were tuned on dev with {a} as generator and verifier, and on"
        f" golden they over-refuse. For {b}, correct should-answer records went from"
        f" {st['before_gate']['correct']} before the gate to {st['g1_g5']['correct']} after G1-G5"
        f" and {st['g1_g6']['correct']} after G1-G6, while correctly refused should-refuse"
        f" records went from {st['before_gate']['correctly_refused']} to"
        f" {st['g1_g6']['correctly_refused']}. On dev the same gate left {b}'s correct answers at"
        f" {dev_st['before_gate']['correct']} before and {dev_st['g1_g6']['correct']} after. Over"
        f" all {records} golden records, G6 alone refused {low_verify} should-answer records.",
        "- The thresholds were not re-tuned on golden: golden has now been seen, and re-tuning on"
        " it would leave no held-out estimate. Fixing the over-refusal needs a larger dev set and"
        " a fresh test set.",
    ]


def render(inp: Inputs) -> dict[str, str]:
    blocks = {
        "pipeline": pipeline,
        "corpus": corpus,
        "design": design,
        "results": results,
        "findings": findings,
    }
    return {name: "\n".join(build(inp)) + "\n" for name, build in blocks.items()}


def fill(text: str, blocks: Mapping[str, str]) -> str:
    """Replace what lies between each block's markers; every marker must appear exactly once."""
    for name, body in blocks.items():
        begin, end = BEGIN.format(name), END.format(name)
        if text.count(begin) != 1 or text.count(end) != 1:
            raise ReportError(f"README needs {begin} and {end} exactly once each")
        head, rest = text.split(begin)
        if end not in rest:
            raise ReportError(f"{end} comes before {begin}")
        _, tail = rest.split(end)
        text = f"{head}{begin}\n{body}{end}{tail}"
    return text


def snapshot_dev(root: Path) -> dict[str, Any]:
    """The dev dry run's model comparison and gate stages, with the sha256 of each source file."""
    config = read(root, CONFIG)
    sources: dict[str, Any] = {}
    stages: dict[str, Any] = {}
    reports = []
    for g in config["generators"]:
        path = RUNS / f"final_dev_{g['name']}.json"
        raw = (root / path).read_bytes()
        report = json.loads(raw)
        sources[g["name"]] = {"path": path.as_posix(), "sha256": hashlib.sha256(raw).hexdigest()}
        stages[g["name"]] = report["stages"]
        reports.append(report)
    first = reports[0]
    for report in reports[1:]:
        for key in ("set", "questions_sha256", "config_sha256", "comparison"):
            if report[key] != first[key]:
                raise ReportError(f"dev results disagree on {key}")
    return {
        "set": first["set"],
        "questions_sha256": first["questions_sha256"],
        "config_sha256": first["config_sha256"],
        "sources": sources,
        "comparison": first["comparison"],
        "stages": stages,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m daleel.report",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="fail if README.md is out of date")
    mode.add_argument("--snapshot-dev", action="store_true", help=f"write {DEV_SUMMARY}")
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    root = args.root
    try:
        if args.snapshot_dev:
            path = root / DEV_SUMMARY
            path.parent.mkdir(parents=True, exist_ok=True)
            data = json.dumps(snapshot_dev(root), ensure_ascii=False, indent=2) + "\n"
            path.write_text(data, encoding="utf-8", newline="\n")
            print(f"wrote {DEV_SUMMARY.as_posix()}")
            return 0
        current = (root / README).read_text(encoding="utf-8")
        updated = fill(current, render(load(root)))
    except (OSError, KeyError, ValueError) as exc:
        print(f"error: {exc!r}", file=sys.stderr)
        return 1
    if args.check:
        if updated != current:
            print("error: README.md is out of date; run python -m daleel.report", file=sys.stderr)
            return 1
        print("README.md is up to date")
        return 0
    (root / README).write_text(updated, encoding="utf-8", newline="\n")
    print("wrote README.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
