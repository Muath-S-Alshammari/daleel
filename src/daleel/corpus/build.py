"""Build the current text of نظام العمل from the parsed BOE articles and their amendment notes."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from daleel.corpus import fetch, parse_boe
from daleel.corpus.parse_boe import ParseError

STATUSES = ("in_force", "repealed", "needs_review")
BASES = ("original", "auto_replacement", "added", "manual_override")
CORRECTION_FIELDS = {"article_id", "find", "replace", "category", "source", "note"}
CORRECTION_CATEGORIES = (
    "meaning_typo",
    "missing_words",
    "term_substitution",
    "spelling",
    "decree_text",
)
REFERENCE_SOURCES = {s.id for s in fetch.SOURCES if s.role == "reference"}
GAZETTE_URL = "https://www.uqn.gov.sa/"
AMENDMENT_PHRASES = (
    "تم تعديل",
    "عُدلت هذه المادة",
    "اُضيفت هذه المادة",
    "أُضيفت هذه المادة",
    "أضيفت هذه المادة",
    "لتكون بالنص الآتي",
)

QUOTED = re.compile(r'"([^"]*)"|«([^»]*)»|“([^”]*)”')
QUOTE_CHAR = re.compile(r'["«»“”]')
HEADING_LINE = re.compile(r"^المادة\s+\S.*:\s*$")
ARTICLE_ID = re.compile(r"^art-(\d{3})(-bis)?$")

MERGE = re.compile(r"إعادة\s+صياغ")
ADD_ARTICLE = re.compile(r"إضافة\s+مادة")
ADD_TARGET = re.compile(r"(?:تحمل\s+الرقم|يكون\s+ترتيبها)\s*\(([^()]+)\)")
ADDED_TAIL = re.compile(r"ضيفت\s+هذه\s+المادة")
MOVE = re.compile(r"هذه\s+المادة\s+ونقلها\s+لتكون\s*\(([^()]+)\)")
PARTIAL = re.compile(r"فقر[ةت]|فقرات|بنود|بند|تعريف|عبار[ةت]|كلم[ةت]")
OTHER_EDIT = re.compile(r"إضاف|ضيف|إحلال|نقل|حذف|لغاء|لغي")
REPEAL = re.compile(r"لغاء|لغيت|حُ?ذفت")
REPEALED_PART = re.compile(r"(الباب\s+.+?)\s+بموجب")
WHOLE = "لتكون بالنص الآتي"
THIS_ARTICLE = "هذه المادة"
TAIL_PUNCT = " \n.،؛"


class BuildError(Exception):
    pass


@dataclass(frozen=True)
class Action:
    kind: str
    text: str = ""
    target: str = ""
    reason: str = ""


@dataclass
class Review:
    article_id: str
    original_id: str | None
    original_text: str
    text: str
    notes: list[tuple[dict[str, Any], str]]
    reasons: list[str]
    merged_from: list[str] = field(default_factory=list)


@dataclass
class Result:
    records: list[dict[str, Any]]
    reviews: list[Review] = field(default_factory=list)
    absorbed: list[str] = field(default_factory=list)


def clean(text: str) -> str:
    lines = (line.strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def lead_of(text: str) -> str:
    return QUOTE_CHAR.split(text, maxsplit=1)[0]


def quoted_text(text: str) -> tuple[str, str, str] | str:
    """Return (lead, quoted, tail) when text holds exactly one quoted span, else the reason not."""
    spans = list(QUOTED.finditer(text))
    if len(spans) != 1:
        return f"{len(spans)} quoted texts, expected one"
    span = spans[0]
    lead, tail = text[: span.start()], text[span.end() :]
    if QUOTE_CHAR.search(lead) or QUOTE_CHAR.search(tail):
        return "unbalanced quotes"
    quoted = next(g for g in span.groups() if g is not None)
    return lead, clean(quoted), tail


def strip_heading(text: str, number: int, bis: bool) -> str | None:
    """Drop a leading "المادة ... :" line naming this article; None if it names another one."""
    first, _, rest = text.partition("\n")
    if not HEADING_LINE.match(first):
        return text
    try:
        heading = parse_boe.parse_heading(first)
    except ParseError:
        return text
    if heading[:2] != (number, bis) or not rest:
        return None
    return rest


def id_parts(article_id: str) -> tuple[int, bool]:
    match = ARTICLE_ID.match(article_id)
    if not match:
        raise BuildError(f"not a current article id: {article_id!r}")
    return int(match[1]), bool(match[2])


def _ordinal_ref(phrase: str) -> tuple[int, bool] | None:
    try:
        number, bis, _ = parse_boe.parse_heading(phrase)
    except ParseError:
        return None
    return number, bis


def _manual(reason: str) -> Action:
    return Action("manual", reason=reason)


def _replacement(kind: str, note_text: str, number: int, bis: bool) -> Action:
    found = quoted_text(note_text)
    if isinstance(found, str):
        return _manual(found)
    _, quoted, tail = found
    if tail.strip(TAIL_PUNCT):
        return _manual("text follows the quoted text")
    text = strip_heading(quoted, number, bis)
    if not text:
        return _manual("quoted text is empty or headed by another article")
    return Action(kind, text=text, target=parse_boe.article_id(number, bis, False))


def _names_part(lead: str, part: str | None) -> bool:
    match = REPEALED_PART.search(lead)
    return bool(match and part and match[1].strip() == part.split(":")[0].strip())


def classify(note_text: str, number: int, bis: bool, part: str | None) -> Action:
    lead = lead_of(note_text)
    if MERGE.search(lead):
        return _manual("merges several articles")
    if ADD_ARTICLE.search(lead):
        target = ADD_TARGET.search(lead)
        ref = _ordinal_ref(target[1]) if target else None
        if ref is None:
            return _manual("adds an article without a readable number")
        return Action("add_article", target=parse_boe.article_id(*ref, False))
    partial = PARTIAL.search(lead)
    if partial:
        return _manual(f"partial edit (mentions {partial[0]})")
    move = MOVE.search(lead)
    if move and "بالنص الآتي" in lead:
        ref = _ordinal_ref(move[1])
        if ref is None:
            return _manual("moves the article to an unreadable number")
        return _replacement("move", note_text, *ref)
    if WHOLE in lead and THIS_ARTICLE in lead and not OTHER_EDIT.search(lead):
        return _replacement("replace", note_text, number, bis)
    if REPEAL.search(lead):
        if QUOTE_CHAR.search(note_text):
            return _manual("repeal note also carries quoted text")
        if THIS_ARTICLE in lead or _names_part(lead, part):
            return Action("repeal")
        return _manual("repeal does not name this article or its part")
    return _manual("not a whole-article replacement, addition or repeal")


def note_decrees(note: Mapping[str, Any]) -> list[tuple[str, str]]:
    found = [(d, t) for d, t in parse_boe.extract_decrees(lead_of(note["text"])) if t]
    return found or [(note["decree"], note["decree_date_hijri"])]


def _sorted_notes(article_id: str, notes: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    for note in notes:
        if not note.get("decree_date_hijri"):
            raise BuildError(f"{article_id}: note without a decree date: {note['text'][:60]!r}")
    return sorted(notes, key=lambda n: n["decree_date_hijri"])


def _amended_by(decrees: Sequence[tuple[str, str]]) -> list[dict[str, str]]:
    ordered = dict.fromkeys(sorted(decrees, key=lambda d: d[1]))
    return [{"decree": d, "date_hijri": t} for d, t in ordered]


def _check_override(
    article_id: str,
    override: Mapping[str, Any],
    pending: Sequence[tuple[dict[str, Any], str]],
    decrees: Sequence[tuple[str, str]],
) -> None:
    if set(override) != {"text", "decrees", "reviewer_note"}:
        raise BuildError(f"{article_id}: override must have exactly text, decrees, reviewer_note")
    if not isinstance(override["text"], str) or not isinstance(override["decrees"], list):
        raise BuildError(f"{article_id}: override text must be a string and decrees a list")
    listed = set(override["decrees"])
    needed = {d for note, _ in pending for d, _ in note_decrees(note)}
    if needed - listed:
        raise BuildError(f"{article_id}: override does not cover decrees {sorted(needed - listed)}")
    if listed - {d for d, _ in decrees}:
        unknown = sorted(listed - {d for d, _ in decrees})
        raise BuildError(f"{article_id}: override lists decrees not in its notes: {unknown}")


def build_article(
    current_id: str,
    original_id: str | None,
    part: str | None,
    base_text: str,
    basis: str,
    base_decrees: Sequence[tuple[str, str]],
    notes: Sequence[dict[str, Any]],
    override: Mapping[str, Any] | None,
    move_decree: str | None = None,
) -> tuple[dict[str, Any], Review | None]:
    number, bis = id_parts(current_id)
    text, status = base_text, "in_force"
    decrees = list(base_decrees)
    pending: list[tuple[dict[str, Any], str]] = []
    labelled: list[tuple[dict[str, Any], str]] = []
    moved = False

    for note in _sorted_notes(current_id, notes):
        action = classify(note["text"], number, bis, part)
        if action.kind == "add_article":
            continue
        decrees += note_decrees(note)
        if action.kind == "move":
            if action.target == current_id and move_decree in {d for d, _ in note_decrees(note)}:
                moved = True
            else:
                action = _manual(f"moves the article to {action.target}, not in renumbering.json")
        if action.kind in ("replace", "move"):
            text, basis, status, pending = action.text, "auto_replacement", "in_force", []
        elif action.kind == "repeal":
            status, pending = "repealed", []
        else:
            pending.append((note, action.reason))
        labelled.append((note, action.kind if action.kind != "manual" else "not automated"))

    if move_decree is not None and not moved:
        raise BuildError(
            f"{current_id}: renumbering.json maps {original_id} here, but no note moves it"
        )

    review = None
    if pending:
        if override is None:
            status = "needs_review"
            review = Review(
                article_id=current_id,
                original_id=original_id,
                original_text=base_text,
                text=text,
                notes=labelled,
                reasons=[f"{n['decree_date_hijri']} {n['decree']}: {why}" for n, why in pending],
            )
        else:
            _check_override(current_id, override, pending, decrees)
            text, basis, status = clean(override["text"]), "manual_override", "in_force"
    elif override is not None:
        raise BuildError(f"{current_id}: manual override given, but the article needs no review")
    if status == "repealed":
        text = ""

    record = {
        "article_id": current_id,
        "number": number,
        "bis": bis,
        "status": status,
        "text": text,
        "part": part,
        "original_id": original_id,
        "basis": basis,
        "amended_by": _amended_by(decrees),
        "reference_corrections": [],
    }
    return record, review


def _addition(
    entry: Mapping[str, Any], by_id: Mapping[str, dict[str, Any]]
) -> tuple[str, list[tuple[str, str]], dict[str, Any], list[dict[str, Any]]]:
    current_id = entry["current_id"]
    number, bis = id_parts(current_id)
    source = by_id[entry["source"]]
    if source["kind"] == "added":
        if (source["number"], source["bis"]) != (number, bis):
            raise BuildError(f"{current_id}: source {source['article_id']} has another number")
        body = source["original_text"]
        if not parse_boe.ADDED_BODY.match(body):
            raise BuildError(f"{current_id}: {source['article_id']} is not an addition note")
        found = quoted_text(body)
        if isinstance(found, str):
            raise BuildError(f"{current_id}: {found}")
        lead, quoted, tail = found
        if tail.strip(TAIL_PUNCT) and not ADDED_TAIL.search(tail):
            raise BuildError(f"{current_id}: unexpected text after the quoted text")
        decrees = [(d, t) for d, t in parse_boe.extract_decrees(lead + tail) if t]
        notes = source["amendment_notes"]
    else:
        matches = [
            n
            for n in source["amendment_notes"]
            if _adds(n, source, current_id) and entry["decree"] in dict(note_decrees(n))
        ]
        if len(matches) != 1:
            raise BuildError(
                f"{current_id}: expected one addition note on {source['article_id']} "
                f"by {entry['decree']}, found {len(matches)}"
            )
        found = quoted_text(matches[0]["text"])
        if isinstance(found, str):
            raise BuildError(f"{current_id}: {found}")
        _, quoted, tail = found
        if tail.strip(TAIL_PUNCT):
            raise BuildError(f"{current_id}: unexpected text after the quoted text")
        decrees = note_decrees(matches[0])
        notes = []
    decrees = [(d, t) for d, t in decrees if d == entry["decree"]][:1]
    if not decrees:
        raise BuildError(f"{current_id}: addition is not by {entry['decree']}")
    text = strip_heading(quoted, number, bis)
    if not text:
        raise BuildError(f"{current_id}: quoted text is empty or headed by another article")
    return text, decrees, source, notes


def _adds(note: Mapping[str, Any], host: Mapping[str, Any], current_id: str) -> bool:
    action = classify(note["text"], host["number"], host["bis"], host["part"])
    return action.kind == "add_article" and action.target == current_id


def renumbering_problems(
    renumbering: Mapping[str, Any], by_id: Mapping[str, dict[str, Any]]
) -> list[str]:
    problems = []
    entries = renumbering.get("articles")
    absorbed = renumbering.get("absorbed")
    if not isinstance(entries, list) or not isinstance(absorbed, list):
        return ["renumbering.json must have lists 'articles' and 'absorbed'"]
    for entry in entries:
        if not {"current_id", "original_id", "decree"} <= set(entry):
            problems.append(f"renumbering entry missing fields: {entry}")
            continue
        if not ARTICLE_ID.match(entry["current_id"]):
            problems.append(f"renumbering: not a current article id: {entry['current_id']!r}")
        if entry["original_id"] == "added":
            refs = [entry.get("source"), *entry.get("also_noted_on", [])]
        else:
            refs = [entry["original_id"]]
            if entry["original_id"] in by_id and by_id[entry["original_id"]]["kind"] != "original":
                problems.append(f"renumbering: {entry['original_id']} is not an original article")
        problems += [
            f"renumbering: {entry['current_id']} points to missing record {ref!r}"
            for ref in refs
            if ref not in by_id
        ]
    for item in absorbed:
        if item.get("original_id") not in by_id:
            problems.append(f"renumbering: absorbed {item.get('original_id')!r} is missing")
    current = Counter(e.get("current_id") for e in entries)
    problems += [f"renumbering: {cid} listed {n} times" for cid, n in current.items() if n > 1]
    moved = {e.get("original_id") for e in entries}
    problems += [
        f"renumbering: {a['original_id']} is both moved and absorbed"
        for a in absorbed
        if a.get("original_id") in moved
    ]
    return problems


def accounting_problems(
    renumbering: Mapping[str, Any],
    by_id: Mapping[str, dict[str, Any]],
    output_ids: set[str],
) -> list[str]:
    problems = []
    added = [e for e in renumbering["articles"] if e["original_id"] == "added"]
    sources = Counter(e["source"] for e in added)
    for record in by_id.values():
        if record["kind"] == "added" and sources[record["article_id"]] != 1:
            problems.append(f"{record['article_id']}: added block is not the source of one entry")

    claims = set()
    for host in by_id.values():
        for note in host["amendment_notes"]:
            action = classify(note["text"], host["number"], host["bis"], host["part"])
            if action.kind != "add_article":
                continue
            decrees = {d for d, _ in note_decrees(note)}
            claimed = [
                e
                for e in added
                if e["current_id"] == action.target
                and e["decree"] in decrees
                and (
                    e["source"] == host["article_id"]
                    or host["article_id"] in e.get("also_noted_on", [])
                )
            ]
            if not claimed:
                problems.append(
                    f"{host['article_id']}: note adding {action.target} is not in renumbering.json"
                )
            claims.add((action.target, host["article_id"]))
    for entry in added:
        problems += [
            f"renumbering: {host} has no note adding {entry['current_id']}"
            for host in entry.get("also_noted_on", [])
            if (entry["current_id"], host) not in claims
        ]

    for item in renumbering["absorbed"]:
        original = by_id[item["original_id"]]
        merged = any(
            MERGE.search(lead_of(n["text"])) and item["decree"] in {d for d, _ in note_decrees(n)}
            for n in original["amendment_notes"]
        )
        if not merged:
            problems.append(f"{item['original_id']}: no merge note by {item['decree']}")
        problems += [
            f"renumbering: absorbed {item['original_id']} points to missing record {target!r}"
            for target in item.get("into", [])
            if target not in output_ids
        ]
        if not item.get("into"):
            problems.append(f"renumbering: absorbed {item['original_id']} has no 'into'")
    return problems


def occurrences(text: str, find: str) -> int:
    return sum(text.startswith(find, i) for i in range(len(text)))


def correction_problem(correction: Any) -> str | None:
    if not isinstance(correction, dict) or set(correction) != CORRECTION_FIELDS:
        return f"needs exactly {sorted(CORRECTION_FIELDS)}"
    if not all(isinstance(v, str) for v in correction.values()):
        return "all fields must be strings"
    if correction["category"] not in CORRECTION_CATEGORIES:
        return f"category must be one of {CORRECTION_CATEGORIES}"
    source = correction["source"]
    if source not in REFERENCE_SOURCES and not source.startswith(GAZETTE_URL):
        return f"source must be one of {sorted(REFERENCE_SOURCES)} or a {GAZETTE_URL} URL"
    if not correction["find"] or correction["find"] == correction["replace"]:
        return "find must be non-empty and differ from replace"
    return None


def apply_corrections(
    records: Sequence[dict[str, Any]], corrections: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Apply each correction in order; its find must occur exactly once in the text as it stands."""
    by_id = {r["article_id"]: r for r in records}
    problems = []
    for i, correction in enumerate(corrections):
        problem = correction_problem(correction)
        if problem:
            problems.append(f"reference correction {i}: {problem}")
            continue
        aid, find = correction["article_id"], correction["find"]
        record = by_id.get(aid)
        if record is None:
            problems.append(f"reference correction {i}: unknown article {aid}")
            continue
        count = occurrences(record["text"], find)
        if count != 1:
            problems.append(f"{aid}: correction find matches {count} times, expected 1: {find!r}")
            continue
        record["text"] = record["text"].replace(find, correction["replace"])
        record["reference_corrections"].append(
            {"category": correction["category"], "source": correction["source"]}
        )
    return problems


def check_corpus(records: Sequence[Mapping[str, Any]]) -> list[str]:
    problems = []
    ids = Counter(r["article_id"] for r in records)
    problems += [f"duplicate article_id: {aid}" for aid, n in sorted(ids.items()) if n > 1]
    for r in records:
        if r["status"] not in STATUSES or r["basis"] not in BASES:
            problems.append(f"{r['article_id']}: unknown status or basis")
        if r["status"] != "repealed" and not r["text"].strip():
            problems.append(f"{r['article_id']}: {r['status']} with empty text")
        found = [p for p in AMENDMENT_PHRASES if p in r["text"]]
        if found:
            problems.append(f"{r['article_id']}: text contains amendment-note phrases {found}")
    return problems


def build(
    records: Sequence[dict[str, Any]],
    renumbering: Mapping[str, Any],
    overrides: Mapping[str, Any],
    corrections: Sequence[Mapping[str, Any]] = (),
) -> Result:
    by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        if record["article_id"] in by_id:
            raise BuildError(f"duplicate input article_id: {record['article_id']}")
        by_id[record["article_id"]] = record
    problems = renumbering_problems(renumbering, by_id)
    if problems:
        raise BuildError("\n".join(problems))

    entries = renumbering["articles"]
    moved = {e["original_id"]: e for e in entries if e["original_id"] != "added"}
    absorbed = [a["original_id"] for a in renumbering["absorbed"]]
    result = Result(records=[], absorbed=absorbed)

    def add(record: dict[str, Any], review: Review | None) -> None:
        result.records.append(record)
        if review:
            result.reviews.append(review)

    for source in records:
        if source["kind"] != "original" or source["article_id"] in absorbed:
            continue
        entry = moved.get(source["article_id"])
        current_id = entry["current_id"] if entry else source["article_id"]
        add(
            *build_article(
                current_id,
                source["article_id"],
                source["part"],
                source["original_text"],
                "original",
                [],
                source["amendment_notes"],
                overrides.get(current_id),
                move_decree=entry["decree"] if entry else None,
            )
        )
    for entry in entries:
        if entry["original_id"] != "added":
            continue
        text, decrees, source, notes = _addition(entry, by_id)
        add(
            *build_article(
                entry["current_id"],
                None,
                source["part"],
                text,
                "added",
                decrees,
                notes,
                overrides.get(entry["current_id"]),
            )
        )

    result.records.sort(key=lambda r: (r["number"], r["bis"]))
    order = {r["article_id"]: i for i, r in enumerate(result.records)}
    result.reviews.sort(key=lambda r: order[r.article_id])
    for review in result.reviews:
        review.merged_from = [
            a["original_id"]
            for a in renumbering["absorbed"]
            if review.article_id in a.get("into", [])
        ]
    output_ids = set(order)
    problems = accounting_problems(renumbering, by_id, output_ids)
    problems += [
        f"override for unknown article {aid}" for aid in overrides if aid not in output_ids
    ]
    problems += apply_corrections(result.records, corrections)
    problems += check_corpus(result.records)
    if problems:
        raise BuildError("\n".join(problems))
    return result


def corpus_bytes(records: Sequence[Mapping[str, Any]]) -> bytes:
    lines = (json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    return "".join(lines).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_meta(
    result: Result, corpus: bytes, source_sha256: str, inputs: Mapping[str, bytes]
) -> dict[str, Any]:
    statuses = Counter(r["status"] for r in result.records)
    bases = Counter(r["basis"] for r in result.records)
    applied = [c for r in result.records for c in r["reference_corrections"]]
    categories = Counter(c["category"] for c in applied)
    corrections = {
        "applied": len(applied),
        "articles": sum(bool(r["reference_corrections"]) for r in result.records),
        "by_category": {c: categories.get(c, 0) for c in CORRECTION_CATEGORIES},
        "by_source": dict(sorted(Counter(c["source"] for c in applied).items())),
    }
    return {
        "source_id": parse_boe.BOE_SOURCE_ID,
        "source_content_sha256": source_sha256,
        **{f"{name}_sha256": sha256_hex(data) for name, data in inputs.items()},
        "records": len(result.records),
        "by_status": {s: statuses.get(s, 0) for s in STATUSES},
        "by_basis": {b: bases.get(b, 0) for b in BASES},
        "reference_corrections": corrections,
        "needs_review": [r.article_id for r in result.reviews],
        "absorbed": result.absorbed,
        "labor_law_sha256": sha256_hex(corpus),
    }


def review_markdown(reviews: Sequence[Review]) -> str:
    out = [
        "# Review queue",
        "",
        "Generated by `python -m daleel.corpus.build`. Not committed.",
        "Resolve an article by adding it to data/amendments/manual_overrides.json.",
        "",
    ]
    if not reviews:
        out.append("No article needs review.")
    for review in reviews:
        out += [f"## {review.article_id}", ""]
        if review.original_id and review.original_id != review.article_id:
            out += [f"Original id: {review.original_id}", ""]
        out += ["Why not automated:", ""]
        out += [f"- {reason}" for reason in review.reasons]
        if review.merged_from:
            out += ["", f"Merged with absorbed originals: {', '.join(review.merged_from)}"]
        out += ["", "Original text:", "", "```text", review.original_text, "```", ""]
        if review.text != review.original_text:
            out += ["Text kept in the corpus (last automatic):", "", "```text", review.text]
            out += ["```", ""]
        out += ["Notes in date order:", ""]
        for note, label in review.notes:
            out += [f"### {note['decree_date_hijri']} {note['decree']} ({label})", ""]
            out += ["```text", note["text"], "```", ""]
    return "\n".join(out).rstrip("\n") + "\n"


@dataclass(frozen=True)
class Paths:
    data_dir: Path

    @property
    def interim(self) -> Path:
        return self.data_dir / "interim" / "boe_articles.jsonl"

    @property
    def renumbering(self) -> Path:
        return self.data_dir / "amendments" / "renumbering.json"

    @property
    def overrides(self) -> Path:
        return self.data_dir / "amendments" / "manual_overrides.json"

    @property
    def corrections(self) -> Path:
        return self.data_dir / "amendments" / "reference_corrections.json"

    @property
    def review_queue(self) -> Path:
        return self.data_dir / "amendments" / "review_queue.md"

    @property
    def corpus(self) -> Path:
        return self.data_dir / "corpus" / "labor_law.jsonl"

    @property
    def meta(self) -> Path:
        return self.data_dir / "corpus" / "labor_law.meta.json"


def _read(path: Path) -> bytes:
    if not path.is_file():
        raise BuildError(f"not found: {path}")
    return path.read_bytes()


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise BuildError(f"not found: {path}; run python -m daleel.corpus.parse_boe first")
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def run(paths: Paths, records: Sequence[dict[str, Any]], strict: bool) -> int:
    """Build, write the review queue, and unless strict blocks it, the corpus and its meta."""
    try:
        renumbering_raw = _read(paths.renumbering)
        overrides_raw = _read(paths.overrides)
        corrections_raw = _read(paths.corrections)
        corrections = json.loads(corrections_raw.decode("utf-8"))
        if not isinstance(corrections, list):
            raise BuildError(f"{paths.corrections} must hold a list")
        result = build(
            records,
            json.loads(renumbering_raw.decode("utf-8")),
            json.loads(overrides_raw.decode("utf-8")),
            corrections,
        )
    except BuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    paths.review_queue.write_text(review_markdown(result.reviews), encoding="utf-8", newline="\n")
    needs_review = [r.article_id for r in result.reviews]
    if strict and needs_review:
        print(f"error: {len(needs_review)} articles need review: {needs_review}", file=sys.stderr)
        return 1

    corpus = corpus_bytes(result.records)
    meta = make_meta(
        result,
        corpus,
        parse_boe.content_sha256(records),
        {
            "renumbering": renumbering_raw,
            "manual_overrides": overrides_raw,
            "reference_corrections": corrections_raw,
        },
    )
    paths.corpus.parent.mkdir(parents=True, exist_ok=True)
    paths.corpus.write_bytes(corpus)
    meta_text = json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    paths.meta.write_text(meta_text, encoding="utf-8", newline="\n")

    print(f"records: {meta['records']}")
    print(f"by_status: {meta['by_status']}")
    print(f"by_basis: {meta['by_basis']}")
    print(f"reference_corrections: {meta['reference_corrections']}")
    print(f"needs_review ({len(needs_review)}): {needs_review}")
    print(f"wrote {paths.corpus}, {paths.meta}, {paths.review_queue}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m daleel.corpus.build", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=fetch.DEFAULT_DATA_DIR)
    parser.add_argument("--strict", action="store_true", help="fail while any article needs review")
    args = parser.parse_args(argv)
    paths = Paths(args.data_dir)
    try:
        records = load_records(paths.interim)
        parse_boe.check_structure(records)
    except (BuildError, ParseError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return run(paths, records, args.strict)


if __name__ == "__main__":
    raise SystemExit(main())
