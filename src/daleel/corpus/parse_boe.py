"""Split the BOE labor law page into one record per article block, with its amendment notes."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from daleel.corpus import fetch

BOE_SOURCE_ID = "boe-labor-law"
ORIGINAL_ARTICLE_COUNT = 245

UNITS = {
    "الأولى": 1,
    "الثانية": 2,
    "الثالثة": 3,
    "الرابعة": 4,
    "الخامسة": 5,
    "السادسة": 6,
    "السابعة": 7,
    "الثامنة": 8,
    "التاسعة": 9,
}
COMPOUND_UNITS = {**{k: v for k, v in UNITS.items() if v != 1}, "الحادية": 1}
TENS = {
    "العشرون": 20,
    "الثلاثون": 30,
    "الأربعون": 40,
    "الخمسون": 50,
    "الستون": 60,
    "السبعون": 70,
    "الثمانون": 80,
    "التسعون": 90,
}
TENS |= {word[:-2] + "ين": value for word, value in TENS.items()}
HUNDREDS_AFTER = {"المائة": 100, "المئة": 100, "المائتين": 200, "المئتين": 200}
HUNDREDS_ALONE = {"المائة": 100, "المئة": 100, "المائتان": 200, "المئتان": 200}

RENUMBERED = re.compile(
    r"\(\s*المادة\s+(?P<current>[^()]+?)\s+حالي\S*\s*\)\s*\(\s*المادة\s+(?P<former>[^()]+?)\s+سابق\S*\s*\)"
)
ADDED_BODY = re.compile(r"^\W*(?:[اأ]ُ?ضيفت\s+هذه\s+المادة|إضافة\s+مادة)")
DECREE = re.compile(r"م\s*/\s*(\d+)\s*\)?\s*(?:الصادر\s+)?[وب]?تاريخ\s*(\d+\s*/\s*\d+\s*/\s*\d+)")
BLOCK_TAGS = {"p", "div", "li", "ul", "ol", "tr", "table", "blockquote", "h1", "h2", "h3", "h4"}


class ParseError(Exception):
    pass


def ordinal_to_int(phrase: str) -> int:
    words = phrase.split()
    joined = " ".join(words)
    if joined in HUNDREDS_ALONE:
        return HUNDREDS_ALONE[joined]
    hundreds = 0
    if len(words) >= 2 and words[-2] == "بعد":
        if words[-1] not in HUNDREDS_AFTER:
            raise ParseError(f"cannot convert ordinal: {phrase!r}")
        hundreds = HUNDREDS_AFTER[words[-1]]
        words = words[:-2]
    return hundreds + _below_hundred(words, phrase)


def _below_hundred(words: list[str], phrase: str) -> int:
    match words:
        case ["العاشرة"]:
            return 10
        case [word] if word in UNITS:
            return UNITS[word]
        case [word] if word in TENS:
            return TENS[word]
        case [unit, "عشرة"] if unit in COMPOUND_UNITS:
            return 10 + COMPOUND_UNITS[unit]
        case [unit, tens] if unit in COMPOUND_UNITS and tens[:1] == "و" and tens[1:] in TENS:
            return COMPOUND_UNITS[unit] + TENS[tens[1:]]
    raise ParseError(f"cannot convert ordinal: {phrase!r}")


def parse_heading(heading: str) -> tuple[int, bool, int | None]:
    """Return (number, bis, renumbered_to). For renumbered articles, number is the former one."""
    renumbered = RENUMBERED.search(heading)
    if renumbered:
        current = ordinal_to_int(renumbered["current"])
        return ordinal_to_int(renumbered["former"]), False, current
    words = re.sub(r"[():：]", " ", heading).split()
    bis = "مكرر" in words
    words = [w for w in words if w not in ("المادة", "مكرر")]
    return ordinal_to_int(" ".join(words)), bis, None


def article_id(number: int, bis: bool, added: bool) -> str:
    if bis:
        return f"art-{number:03d}-bis"
    if added:
        return f"art-{number:03d}-added"
    return f"art-{number:03d}"


def _render(node: Tag, out: list[str]) -> None:
    for child in node.children:
        if isinstance(child, Comment):
            continue
        if isinstance(child, NavigableString):
            out.append(re.sub(r"\s+", " ", str(child)))
        elif isinstance(child, Tag):
            if child.name == "br":
                out.append("\n")
                continue
            block = child.name in BLOCK_TAGS
            if block:
                out.append("\n")
            _render(child, out)
            if block:
                out.append("\n")


def clean_text(node: Tag) -> str:
    out: list[str] = []
    _render(node, out)
    lines = (re.sub(r"[^\S\n]+", " ", line).strip() for line in "".join(out).split("\n"))
    return "\n".join(line for line in lines if line)


def _heading_text(tag: Tag) -> str:
    return re.sub(r"\s+", " ", tag.get_text(" ")).strip()


def _decree(match: re.Match[str]) -> tuple[str, str | None]:
    parts = [int(p) for p in re.findall(r"\d+", match[2])]
    if parts[0] > 1000:
        year, month, day = parts
    elif parts[2] > 1000:
        day, month, year = parts
    else:
        return f"م/{int(match[1])}", None
    return f"م/{int(match[1])}", f"{year:04d}-{month:02d}-{day:02d}"


def extract_decrees(text: str) -> list[tuple[str, str | None]]:
    return [_decree(m) for m in DECREE.finditer(text)]


def extract_decree(text: str) -> tuple[str | None, str | None]:
    found = extract_decrees(text)
    return found[0] if found else (None, None)


def note_type(text: str) -> str:
    lead = re.split(r'["«“]', text, maxsplit=1)[0]
    if "لتكون بالنص الآتي" in lead:
        return "full_replacement"
    if re.search(r"[إا]لغاء|أُ?لغيت", lead):
        return "repeal"
    if re.search(r"إضافة|[اأ]ُ?ضيفت|أضيف", lead):
        return "addition"
    return "other"


def _parse_block(block: Tag, part: str | None) -> dict[str, Any]:
    headings = [_heading_text(h) for h in block.find_all("h3", recursive=False)]
    article_headings = [h for h in headings if not h.startswith("الفصل")]
    if len(article_headings) != 1:
        raise ParseError(f"expected one article heading in block, found {headings!r}")
    heading = article_headings[0]
    number, bis, renumbered_to = parse_heading(heading)

    bodies = [
        c
        for c in block.find_all("div", class_="HTMLContainer")
        if not c.find_parent(class_="popup-list")
    ]
    if len(bodies) != 1:
        raise ParseError(f"{heading!r}: expected one article body, found {len(bodies)}")
    text = clean_text(bodies[0])
    added = bool(ADDED_BODY.match(text))

    notes = []
    for popup in block.select(".article_item_popup"):
        container = popup.find("div", class_="HTMLContainer")
        note_text = clean_text(container) if container else ""
        decree, date = extract_decree(note_text)
        notes.append({"text": note_text, "decree": decree, "decree_date_hijri": date})

    return {
        "article_id": article_id(number, bis, added),
        "number": number,
        "bis": bis,
        "kind": "added" if added or bis else "original",
        "renumbered_to": renumbered_to,
        "heading": heading,
        "part": part,
        "original_text": text,
        "amendment_notes": notes,
    }


def parse_html(html: str) -> list[dict[str, Any]]:
    soup = BeautifulSoup(html, "html.parser")
    records = []
    part = None
    for el in soup.find_all(["h3", "div"]):
        if el.name == "h3" and not el.find_parent(class_="article_item"):
            text = _heading_text(el)
            if text.startswith("الباب"):
                part = text
        elif el.name == "div" and "article_item" in (el.get("class") or []):
            records.append(_parse_block(el, part))
    return records


def check_structure(
    records: Sequence[dict[str, Any]], expected_count: int = ORIGINAL_ARTICLE_COUNT
) -> None:
    ids = [r["article_id"] for r in records]
    duplicates = sorted(i for i, n in Counter(ids).items() if n > 1)
    if duplicates:
        raise ParseError(f"duplicate article_id: {duplicates}")
    empty = [r["article_id"] for r in records if not r["original_text"]]
    if empty:
        raise ParseError(f"empty original_text: {empty}")

    originals = [r["number"] for r in records if r["kind"] == "original"]
    for prev, cur in zip(originals, originals[1:], strict=False):
        if cur <= prev:
            raise ParseError(f"original article numbers not increasing: {prev} then {cur}")
    if originals != list(range(1, expected_count + 1)):
        missing = sorted(set(range(1, expected_count + 1)) - set(originals))
        raise ParseError(f"original articles must be 1..{expected_count}; missing {missing}")

    for prev, record in zip(records, records[1:], strict=False):
        if record["bis"] and prev["article_id"] != article_id(record["number"], False, False):
            raise ParseError(f"{record['article_id']} does not follow its base article")
    if records and records[0]["bis"]:
        raise ParseError(f"{records[0]['article_id']} does not follow its base article")


def content_sha256(records: Sequence[dict[str, Any]]) -> str:
    canonical = [
        [r["article_id"], r["original_text"], [n["text"] for n in r["amendment_notes"]]]
        for r in records
    ]
    payload = json.dumps(canonical, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verified_input(data_dir: Path) -> Path:
    source = next(s for s in fetch.SOURCES if s.id == BOE_SOURCE_ID)
    manifest = fetch.manifest_path(data_dir)
    if not manifest.is_file():
        raise ParseError(f"manifest not found: {manifest}")
    entry = next((e for e in fetch.load_manifest(manifest) if e["id"] == BOE_SOURCE_ID), None)
    if entry is None:
        raise ParseError(f"{BOE_SOURCE_ID}: missing from {manifest}")
    path = fetch.raw_dir(data_dir) / source.filename
    problem = fetch.check_file(entry, path)
    if problem:
        raise ParseError(problem)
    return path


def write_jsonl(records: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    path.write_text("".join(lines), encoding="utf-8", newline="\n")


def summary_lines(records: Sequence[dict[str, Any]]) -> list[str]:
    notes = [(r["article_id"], n) for r in records for n in r["amendment_notes"]]
    types = Counter(note_type(n["text"]) for _, n in notes)
    other_ids = list(dict.fromkeys(aid for aid, n in notes if note_type(n["text"]) == "other"))
    added = [r["article_id"] for r in records if r["kind"] == "added"]
    renumbered = [r["article_id"] for r in records if r["renumbered_to"] is not None]
    return [
        f"records: {len(records)}",
        f"original articles: {sum(r['kind'] == 'original' for r in records)}",
        f"added articles: {len(added)} {added}",
        f"bis: {sum(r['bis'] for r in records)}",
        f"renumbered: {len(renumbered)} {renumbered}",
        f"articles with notes: {sum(bool(r['amendment_notes']) for r in records)}",
        f"total notes: {len(notes)}",
        f"content_sha256: {content_sha256(records)}",
        "notes by type (preview): "
        + ", ".join(
            f"{t}={types.get(t, 0)}" for t in ("full_replacement", "repeal", "addition", "other")
        ),
        f"other: {other_ids}",
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m daleel.corpus.parse_boe", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=fetch.DEFAULT_DATA_DIR)
    args = parser.parse_args(argv)
    output = args.data_dir / "interim" / "boe_articles.jsonl"
    try:
        source = verified_input(args.data_dir)
        records = parse_html(source.read_text(encoding="utf-8"))
        check_structure(records)
    except ParseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    write_jsonl(records, output)
    for line in summary_lines(records):
        print(line)
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
