"""Load, validate and freeze the golden and dev question sets, and write the review sheet.

python -m daleel.eval.golden            validate and check against the frozen meta
python -m daleel.eval.golden --freeze   validate and write the meta (sha256, counts, corpus)
python -m daleel.eval.golden --review   validate and write the review sheet for reviewers
python -m daleel.eval.golden --set dev  the same for the dev set, plus leakage checks
                                        against the golden set

The dev set is for tuning prompts and the evidence gate. The golden set is run once at the end.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daleel.corpus import build, fetch
from daleel.text.normalize import normalize

ANSWERABLE = "answerable"
UNANSWERABLE = "unanswerable"
REASONS = ("near_miss", "not_in_corpus", "repealed", "out_of_scope", "out_of_domain")
COMMON_FIELDS = ("id", "type", "question", "gold_articles", "key_facts")
FIELDS = {
    ANSWERABLE: (*COMMON_FIELDS, "amended", "twin", "topic"),
    UNANSWERABLE: (*COMMON_FIELDS, "reason", "note"),
}
FIELD_TYPES: dict[str, type] = {
    "id": str,
    "type": str,
    "question": str,
    "gold_articles": list,
    "key_facts": list,
    "amended": bool,
    "twin": bool,
    "topic": str,
    "reason": str,
    "note": str,
}


class GoldenError(Exception):
    pass


@dataclass(frozen=True)
class KeyFact:
    any_of: tuple[str, ...]


@dataclass(frozen=True)
class Question:
    line: int
    id: str
    type: str
    question: str
    gold_articles: tuple[str, ...]
    key_facts: tuple[KeyFact, ...]
    present: frozenset[str]
    unknown_fields: tuple[str, ...] = ()
    amended: bool | None = None
    twin: bool | None = None
    topic: str | None = None
    reason: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class QuestionSet:
    folder: str
    name: str
    prefix: str


GOLDEN = QuestionSet("golden", "golden_v1", "q")
DEV = QuestionSet("dev", "dev_v1", "d")
SETS = {s.folder: s for s in (DEV, GOLDEN)}


@dataclass(frozen=True)
class Paths:
    data_dir: Path
    qset: QuestionSet = GOLDEN

    @property
    def questions(self) -> Path:
        return self.data_dir / self.qset.folder / f"{self.qset.name}.jsonl"

    @property
    def meta(self) -> Path:
        return self.data_dir / self.qset.folder / f"{self.qset.name}.meta.json"

    @property
    def review(self) -> Path:
        return self.data_dir / self.qset.folder / f"{self.qset.name}_review.md"


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _key_fact(value: Any, where: str) -> KeyFact:
    if not isinstance(value, dict) or set(value) != {"any_of"}:
        raise GoldenError(f"{where}: a key fact must be an object with only 'any_of'")
    variants = value["any_of"]
    if not isinstance(variants, list) or not variants:
        raise GoldenError(f"{where}: any_of must be a non-empty list")
    if not all(isinstance(v, str) and v.strip() for v in variants):
        raise GoldenError(f"{where}: any_of variants must be non-empty strings")
    return KeyFact(tuple(variants))


def parse_line(line_number: int, text: str) -> Question:
    where = f"line {line_number}"
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise GoldenError(f"{where}: invalid JSON ({exc.msg})") from exc
    if not isinstance(raw, dict):
        raise GoldenError(f"{where}: expected a JSON object")
    missing = [f for f in COMMON_FIELDS if f not in raw]
    if missing:
        raise GoldenError(f"{where}: missing fields {missing}")
    for name, expected in FIELD_TYPES.items():
        if name in raw and type(raw[name]) is not expected:
            raise GoldenError(f"{where}: {name} must be {expected.__name__}")
    if not all(isinstance(a, str) for a in raw["gold_articles"]):
        raise GoldenError(f"{where}: gold_articles must be strings")
    allowed = set(FIELD_TYPES)
    return Question(
        line=line_number,
        id=raw["id"],
        type=raw["type"],
        question=raw["question"],
        gold_articles=tuple(raw["gold_articles"]),
        key_facts=tuple(
            _key_fact(f, f"{where} key_facts[{i}]") for i, f in enumerate(raw["key_facts"])
        ),
        present=frozenset(raw),
        unknown_fields=tuple(k for k in raw if k not in allowed),
        **{k: raw.get(k) for k in ("amended", "twin", "topic", "reason", "note")},
    )


def load_golden(path: Path) -> list[Question]:
    text = path.read_bytes().decode("utf-8")
    if "\r" in text:
        raise GoldenError(f"{path}: line endings must be LF")
    return [parse_line(i, line) for i, line in enumerate(text.splitlines(), 1) if line.strip()]


def load_corpus(paths: build.Paths) -> tuple[dict[str, dict[str, Any]], str]:
    """Return corpus records by article_id and the corpus sha256, checked against its meta."""
    data = paths.corpus.read_bytes()
    digest = sha256_hex(data)
    meta = json.loads(paths.meta.read_text(encoding="utf-8"))
    if meta.get("labor_law_sha256") != digest:
        raise GoldenError(f"{paths.corpus} does not match {paths.meta}; rebuild the corpus")
    records = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    return {r["article_id"]: r for r in records}, digest


def is_amended(article: Mapping[str, Any]) -> bool:
    return bool(
        article["amended_by"] or article["reference_corrections"] or article["basis"] != "original"
    )


def _field_problems(q: Question) -> list[str]:
    if q.type not in FIELDS:
        return [f"{q.id}: type must be '{ANSWERABLE}' or '{UNANSWERABLE}', got '{q.type}'"]
    allowed = FIELDS[q.type]
    problems = []
    unknown = list(q.unknown_fields)
    unknown += [f for f in sorted(q.present) if f not in allowed and f in FIELD_TYPES]
    if q.type == UNANSWERABLE and "twin" in unknown:
        problems.append(f"{q.id}: twin is only for answerable questions")
        unknown.remove("twin")
    if unknown:
        problems.append(f"{q.id}: unknown fields {unknown}")
    missing = [f for f in allowed if f not in q.present]
    if missing:
        problems.append(f"{q.id}: missing fields {missing}")
    if not q.question.strip():
        problems.append(f"{q.id}: empty question")
    return problems


def _answerable_problems(q: Question, corpus: Mapping[str, Mapping[str, Any]]) -> list[str]:
    if not q.gold_articles:
        return [f"{q.id}: answerable with no gold_articles"]
    problems = []
    found = []
    for aid in q.gold_articles:
        article = corpus.get(aid)
        if article is None:
            problems.append(f"{q.id}: gold article {aid} is not in the corpus")
        elif article["status"] != "in_force":
            problems.append(f"{q.id}: gold article {aid} is {article['status']}, not in_force")
        else:
            found.append(article)
    if len(found) < len(q.gold_articles):
        return problems
    for i, fact in enumerate(q.key_facts):
        if not any(v in a["text"] for a in found for v in fact.any_of):
            problems.append(
                f"{q.id}: key_facts[{i}] {list(fact.any_of)} has no variant verbatim "
                f"in {list(q.gold_articles)}"
            )
    expected = any(is_amended(a) for a in found)
    if q.amended is not None and q.amended != expected:
        problems.append(
            f"{q.id}: amended is {str(q.amended).lower()}, but the gold articles say "
            f"{str(expected).lower()} (amended_by, reference_corrections or basis)"
        )
    return problems


def _unanswerable_problems(q: Question) -> list[str]:
    problems = []
    if q.gold_articles:
        problems.append(f"{q.id}: unanswerable must have empty gold_articles")
    if q.key_facts:
        problems.append(f"{q.id}: unanswerable must have empty key_facts")
    if q.reason is not None and q.reason not in REASONS:
        problems.append(f"{q.id}: reason '{q.reason}' must be one of {list(REASONS)}")
    return problems


def problems(
    records: Sequence[Question], corpus: Mapping[str, Mapping[str, Any]], prefix: str = "q"
) -> list[str]:
    out = []
    ids = Counter(q.id for q in records)
    out += [f"duplicate id {i} ({n} times)" for i, n in ids.items() if n > 1]
    for position, q in enumerate(records, 1):
        expected = f"{prefix}{position:03d}"
        if q.id != expected:
            out.append(f"line {q.line}: id {q.id} is out of sequence, expected {expected}")
    seen: dict[str, str] = {}
    for q in records:
        key = " ".join(q.question.split())
        if key in seen:
            out.append(f"{q.id}: duplicate question, same as {seen[key]}")
        seen.setdefault(key, q.id)
    for q in records:
        out += _field_problems(q)
        if q.type == ANSWERABLE:
            out += _answerable_problems(q, corpus)
        elif q.type == UNANSWERABLE:
            out += _unanswerable_problems(q)
    return out


def leakage_problems(dev: Sequence[Question], golden: Sequence[Question]) -> list[str]:
    """Dev questions must share no gold article and no question text with the golden set."""
    out = []
    golden_articles: dict[str, str] = {}
    for q in golden:
        for aid in q.gold_articles:
            golden_articles.setdefault(aid, q.id)
    golden_texts = {normalize(q.question): q.id for q in golden}
    for q in dev:
        out += [
            f"{q.id}: gold article {aid} is also gold in {golden_articles[aid]}"
            for aid in q.gold_articles
            if aid in golden_articles
        ]
        if normalize(q.question) in golden_texts:
            out.append(f"{q.id}: same question as {golden_texts[normalize(q.question)]}")
    return out


def raise_problems(found: Sequence[str]) -> None:
    if found:
        raise GoldenError(f"{len(found)} problems:\n" + "\n".join(found))


def validate(
    records: Sequence[Question], corpus: Mapping[str, Mapping[str, Any]], prefix: str = "q"
) -> None:
    raise_problems(problems(records, corpus, prefix))


def counts(records: Sequence[Question]) -> dict[str, Any]:
    answerable = [q for q in records if q.type == ANSWERABLE]
    reasons = Counter(q.reason for q in records if q.type == UNANSWERABLE)
    return {
        "total": len(records),
        "answerable": len(answerable),
        "unanswerable": sum(reasons.values()),
        "unanswerable_by_reason": {r: reasons.get(r, 0) for r in REASONS},
        "amended": sum(bool(q.amended) for q in answerable),
        "twin": sum(bool(q.twin) for q in answerable),
    }


def make_meta(
    qset: QuestionSet, path: Path, sha: str, corpus_sha: str, records: Sequence[Question]
) -> dict[str, Any]:
    return {
        qset.folder: path.name,
        f"{qset.folder}_sha256": sha,
        "lines": len(records),
        "counts": counts(records),
        "labor_law_sha256": corpus_sha,
    }


def check_frozen(meta: Mapping[str, Any], sha: str, qset: QuestionSet = GOLDEN) -> None:
    key = f"{qset.folder}_sha256"
    if meta.get(key) != sha:
        raise GoldenError(
            f"{qset.folder} sha256 {sha} does not match the frozen "
            f"{meta.get(key)}; frozen files must not change"
        )


def load_checked(
    data_dir: Path, qset: QuestionSet
) -> tuple[list[Question], str, dict[str, dict[str, Any]], str]:
    """Records checked against their frozen meta and validated, plus the validated corpus.

    For the dev set the golden set is loaded the same way and the leakage rules are applied.
    Raises GoldenError or OSError.
    """
    paths = Paths(data_dir, qset)
    sha = sha256_hex(paths.questions.read_bytes())
    check_frozen(json.loads(paths.meta.read_text(encoding="utf-8")), sha, qset)
    records = load_golden(paths.questions)
    corpus, corpus_sha = load_corpus(build.Paths(data_dir))
    raise_problems(set_problems(data_dir, qset, records, corpus))
    return records, sha, corpus, corpus_sha


def set_problems(
    data_dir: Path,
    qset: QuestionSet,
    records: Sequence[Question],
    corpus: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    found = problems(records, corpus, qset.prefix)
    if qset == DEV:
        found += leakage_problems(records, load_checked(data_dir, GOLDEN)[0])
    return found


REASON_LABELS = {
    "near_miss": "قريب من نص موجود لكن النظام لا يجيب عنه",
    "not_in_corpus": "خارج نص نظام العمل",
    "repealed": "مادة ملغاة",
    "out_of_scope": "نظام دولة أخرى",
    "out_of_domain": "ليس من موضوعات العمل",
}


def _yes_no(value: bool | None) -> str:
    return "نعم" if value else "لا"


def _quote(text: str) -> list[str]:
    return [f"> {line}" if line.strip() else ">" for line in text.splitlines()]


def review_markdown(
    records: Sequence[Question],
    corpus: Mapping[str, Mapping[str, Any]],
    meta: Mapping[str, Any],
    qset: QuestionSet = GOLDEN,
) -> str:
    c = meta["counts"]
    file_name = meta[qset.folder]
    out = [
        f"# مراجعة مجموعة الأسئلة المرجعية {Path(file_name).stem}",
        "",
        "ملف للمراجعة البشرية، يولد آليا من الملف المجمد ولا يعدل يدويا.",
        "",
        f"- الملف: `{file_name}`",
        f"- بصمة الملف sha256: `{meta[f'{qset.folder}_sha256']}`",
        f"- نص المواد من `labor_law.jsonl` ببصمة sha256: `{meta['labor_law_sha256']}`",
        f"- عدد الأسئلة: {c['total']} ({c['answerable']} قابلة للإجابة، "
        f"{c['unanswerable']} غير قابلة للإجابة)",
        f"- أسئلة موادها معدلة: {c['amended']}",
        f"- أسئلة مؤهلة لاختبار حذف الدليل (twin): {c['twin']}",
        "",
        "الحقيقة الأساسية تتحقق إذا ورد أي من صيغها حرفيا في نص المواد المرجعية.",
        "",
        "## الأسئلة القابلة للإجابة",
    ]
    for q in (q for q in records if q.type == ANSWERABLE):
        out += [
            "",
            f"### {q.id}",
            "",
            f"**السؤال:** {q.question}",
            "",
            f"- الموضوع: `{q.topic}`",
            f"- المواد المرجعية: {'، '.join(f'`{a}`' for a in q.gold_articles)}",
            f"- مادة معدلة: {_yes_no(q.amended)}",
            f"- مؤهل لاختبار حذف الدليل: {_yes_no(q.twin)}",
        ]
        if q.key_facts:
            out.append("- الحقائق الأساسية:")
            out += [
                f"  {i}. " + " أو ".join(f"«{v}»" for v in fact.any_of)
                for i, fact in enumerate(q.key_facts, 1)
            ]
        else:
            out.append("- الحقائق الأساسية: لا يوجد")
        for aid in q.gold_articles:
            article = corpus[aid]
            out += ["", f"**{aid}** ({article['part']})", "", *_quote(article["text"])]
    out += ["", "## الأسئلة غير القابلة للإجابة"]
    for q in (q for q in records if q.type == UNANSWERABLE):
        out += [
            "",
            f"### {q.id}",
            "",
            f"**السؤال:** {q.question}",
            "",
            f"- السبب: `{q.reason}` ({REASON_LABELS.get(q.reason or '', '')})",
            f"- ملاحظة: {q.note}",
        ]
    return "\n".join(out) + "\n"


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def run(data_dir: Path, freeze: bool, review: bool, qset: QuestionSet = GOLDEN) -> int:
    paths = Paths(data_dir, qset)
    try:
        sha = sha256_hex(paths.questions.read_bytes())
        records = load_golden(paths.questions)
        corpus, corpus_sha = load_corpus(build.Paths(data_dir))
        raise_problems(set_problems(data_dir, qset, records, corpus))
        meta = make_meta(qset, paths.questions, sha, corpus_sha, records)
        if paths.meta.is_file():
            check_frozen(json.loads(paths.meta.read_text(encoding="utf-8")), sha, qset)
        elif not freeze:
            raise GoldenError(f"{paths.meta} not found; run with --freeze")
    except (GoldenError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"{paths.questions}: valid, sha256 {sha}")
    print(json.dumps(meta["counts"], ensure_ascii=False))
    if freeze:
        write_text(paths.meta, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        print(f"wrote {paths.meta}")
    if review:
        write_text(paths.review, review_markdown(records, corpus, meta, qset))
        print(f"wrote {paths.review}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m daleel.eval.golden",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, default=fetch.DEFAULT_DATA_DIR)
    parser.add_argument("--freeze", action="store_true", help="write the meta file")
    parser.add_argument("--review", action="store_true", help="write the review sheet")
    parser.add_argument("--set", choices=list(SETS), default=GOLDEN.folder, dest="qset")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return run(args.data_dir, args.freeze, args.review, SETS[args.qset])


if __name__ == "__main__":
    raise SystemExit(main())
