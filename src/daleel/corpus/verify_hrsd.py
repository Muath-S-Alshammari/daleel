"""Check data/corpus/labor_law.jsonl against the HRSD consolidated PDF of نظام العمل.

The PDF text layer is damaged (letter-reversed runs, swapped lam-alef, tatweel, presentation
forms), so articles are compared by order-insensitive character frequencies, not word by word.
"""

import argparse
import hashlib
import json
import logging
import math
import re
import statistics
import sys
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from daleel.corpus import build, fetch, parse_boe

REFERENCE_SOURCE_ID = "hrsd-labor-law-consolidated"
CAUSES = ("text_difference", "extraction_damage", "alignment")
UNREVIEWED = "unreviewed"

TATWEEL = "ـ"
DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
NOT_KEPT = re.compile(r"[^ء-غف-ي0-9]")
FOLD = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي"}
    | {chr(0x0660 + d): str(d) for d in range(10)}
    | {chr(0x06F0 + d): str(d) for d in range(10)}
)

ARTICLE_WORD = "المادة"
BIS_WORD = "مكرر"
HEADING = re.compile(r"^\s*(?P<head>\S+\s+[^:：]+?)\s*[:：]\s*(?P<rest>.*)$")
FOOTNOTE_MARK = re.compile(r"^\d+(?=\s|$)\s*")
REPEALED_MARK = ("ملغاة", "ةاغلم")
REPEALED_MAX_EXTRA = 10

AMENDMENT_VERBS = ("عدلت", "ألغيت", "الغيت", "أضيفت", "اضيفت", "إلغاء", "حذفت")
DECREE_REF = re.compile(r"م\s*/\s*\d")
PART_TITLE = re.compile(r"^\s*\d+\s+(?:الباب|بابلا)(?:\s|$)")
CHAPTER = re.compile(r"^\s*(?:الفصل|لصفلا)(?:\s|$)")
SECTION = re.compile(r"^\s*(?:أولا|ثانيا|ثالثا|رابعا|خامسا)\s*[:\-–]")
BOILERPLATE = re.compile(r"^\s*\d*\s*$|hrsd\.gov\.sa|الموفق|قفوملا")


class VerifyError(Exception):
    pass


def fold(text: str) -> str:
    """NFKC (presentation forms to base letters), without tatweel and diacritics."""
    text = unicodedata.normalize("NFKC", text).replace(TATWEEL, "")
    return DIACRITICS.sub("", text)


def normalize(text: str) -> str:
    """Comparison form: folded, alef and digit variants unified, only Arabic letters and digits."""
    return NOT_KEPT.sub("", fold(text).translate(FOLD))


def pdf_reverse(word: str) -> str:
    """Simulate the PDF damage: letters reversed, each lam-alef ligature kept in logical order."""
    return "".join(reversed(re.findall(r"ل[اأإآ]|.", word)))


def _heading_vocabulary() -> list[str]:
    tens = list(parse_boe.TENS)
    return [
        ARTICLE_WORD,
        BIS_WORD,
        "العاشرة",
        "عشرة",
        "بعد",
        *parse_boe.UNITS,
        *parse_boe.COMPOUND_UNITS,
        *tens,
        *("و" + word for word in tens),
        *parse_boe.HUNDREDS_AFTER,
        *parse_boe.HUNDREDS_ALONE,
    ]


def _word_tables() -> dict[str, dict[str, str]]:
    vocabulary = _heading_vocabulary()
    forward = {normalize(w): w for w in vocabulary}
    reversed_ = {normalize(pdf_reverse(w)): w for w in vocabulary}
    clashes = {k for k in forward.keys() & reversed_.keys() if forward[k] != reversed_[k]}
    if clashes:
        raise VerifyError(f"heading words read the same in both directions: {sorted(clashes)}")
    return {"forward": forward, "reversed": reversed_}


WORD_TABLES = _word_tables()


@dataclass(frozen=True)
class Heading:
    number: int
    bis: bool
    direction: str
    rest: str

    @property
    def article_id(self) -> str:
        return parse_boe.article_id(self.number, self.bis, False)


def parse_pdf_heading(line: str) -> Heading | None:
    """Read an article heading in forward or letter-reversed form; None if the line is not one."""
    match = HEADING.match(fold(line))
    if not match:
        return None
    keys = [normalize(w) for w in match["head"].split()]
    for direction, table in WORD_TABLES.items():
        if table.get(keys[0]) != ARTICLE_WORD or not all(k in table for k in keys):
            continue
        try:
            number, bis, _ = parse_boe.parse_heading(" ".join(table[k] for k in keys))
        except parse_boe.ParseError:
            return None
        rest = FOOTNOTE_MARK.sub("", match["rest"].strip())
        return Heading(number, bis, direction, rest)
    return None


def is_footnote(line: str) -> bool:
    text = re.sub(r"^\s*\d+\s*-\s*", "", fold(line)).lstrip()
    verbs = AMENDMENT_VERBS + tuple(pdf_reverse(v) for v in AMENDMENT_VERBS)
    return text.startswith(verbs) and bool(DECREE_REF.search(text))


@dataclass
class PdfArticle:
    article_id: str
    number: int
    bis: bool
    direction: str
    page: int
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def body_lines(page: str) -> list[str]:
    """Drop page numbers, part title pages, footnote blocks and boilerplate from one page."""
    kept = []
    for line in page.split("\n"):
        if PART_TITLE.match(fold(line)) or is_footnote(line):
            break
        if not BOILERPLATE.search(fold(line)):
            kept.append(line)
    return kept


def split_articles(pages: Sequence[str]) -> list[PdfArticle]:
    """Split page texts into articles; chapter and section titles before a heading are dropped."""
    lines = [(number, line) for number, page in enumerate(pages, 1) for line in body_lines(page)]
    headings = [parse_pdf_heading(line) for _, line in lines]
    articles: list[PdfArticle] = []
    skipping = False
    for i, ((page, line), heading) in enumerate(zip(lines, headings, strict=True)):
        if heading is not None:
            articles.append(
                PdfArticle(heading.article_id, heading.number, heading.bis, heading.direction, page)
            )
            if heading.rest:
                articles[-1].lines.append(heading.rest)
            skipping = False
            continue
        folded = fold(line)
        precedes_heading = i + 1 < len(headings) and headings[i + 1] is not None
        if CHAPTER.match(folded) or (SECTION.match(folded) and precedes_heading):
            skipping = True
        if articles and not skipping:
            articles[-1].lines.append(line)
    return articles


def extract_pages(pdf: Path) -> list[str]:
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    return [page.extract_text() or "" for page in PdfReader(pdf).pages]


def char_cosine(a: str, b: str) -> float:
    """Cosine similarity of character-frequency vectors of the normalized texts."""
    fa, fb = Counter(normalize(a)), Counter(normalize(b))
    dot = sum(fa[c] * fb[c] for c in fa.keys() & fb.keys())
    norm = math.sqrt(sum(v * v for v in fa.values())) * math.sqrt(sum(v * v for v in fb.values()))
    return dot / norm if norm else 0.0


def length_ratio(pdf_text: str, corpus_text: str) -> float:
    corpus_len = len(normalize(corpus_text))
    return len(normalize(pdf_text)) / corpus_len if corpus_len else math.inf


def char_delta(pdf_text: str, corpus_text: str) -> int:
    """Characters that would have to be added or removed to make the two multisets equal."""
    fa, fb = Counter(normalize(pdf_text)), Counter(normalize(corpus_text))
    return sum(((fa - fb) + (fb - fa)).values())


def is_repealed_in_pdf(text: str) -> bool:
    folded = normalize(text)
    found = [m for m in REPEALED_MARK if m in folded]
    return bool(found) and len(folded) - len(found[0]) <= REPEALED_MAX_EXTRA


COSINE_MIN = 1.0
LENGTH_RATIO_RANGE = (1.0, 1.0)
TOLERANCE = 1e-9
THRESHOLD_RULE = (
    "Flag a pair whose normalized character multisets differ: cosine below 1 or length ratio "
    "not 1, within 1e-9. Normalization removes every known kind of PDF damage, so a correct "
    "pair scores exactly 1. Differences start at one character, and one-character differences "
    "include both glyph damage and meaning-changing typos, which these scores cannot tell "
    "apart, so a looser cutoff would hide real errors."
)


def is_flagged(cosine: float, ratio: float) -> bool:
    low, high = LENGTH_RATIO_RANGE
    return cosine < COSINE_MIN - TOLERANCE or not low - TOLERANCE <= ratio <= high + TOLERANCE


def nearest_rank(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(math.ceil(fraction * len(ordered)) - 1, 0)]


def distribution(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    points = {"min": 0.0, "p5": 0.05, "p25": 0.25, "median": 0.5, "p95": 0.95}
    out = {name: round(nearest_rank(values, f), 6) for name, f in points.items()}
    return out | {"max": round(max(values), 6), "mean": round(statistics.fmean(values), 6)}


def _pdf_status(article: PdfArticle | None) -> str:
    if article is None:
        return "absent"
    return "repealed" if is_repealed_in_pdf(article.text) else "in_force"


def _structure_problems(articles: Sequence[PdfArticle]) -> dict[str, list[str]]:
    counts = Counter(a.article_id for a in articles)
    keys = [(a.number, a.bis) for a in articles]
    return {
        "duplicate_headings": sorted(aid for aid, n in counts.items() if n > 1),
        "out_of_order_headings": [
            articles[i].article_id for i in range(1, len(keys)) if keys[i] <= keys[i - 1]
        ],
    }


def check_review(review: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    entries = review.get("articles")
    if not isinstance(entries, dict):
        raise VerifyError("review must have an object 'articles'")
    for aid, entry in entries.items():
        if not isinstance(entry, dict) or set(entry) != {"cause", "note"}:
            raise VerifyError(f"review {aid}: needs exactly 'cause' and 'note'")
        if entry["cause"] not in CAUSES:
            raise VerifyError(f"review {aid}: cause must be one of {CAUSES}")
    return entries


def make_report(
    pages: Sequence[str],
    records: Sequence[Mapping[str, Any]],
    review: Mapping[str, Any],
    sources: Mapping[str, str],
) -> dict[str, Any]:
    reviewed = check_review(review)
    pdf_articles = split_articles(pages)
    pdf = {a.article_id: a for a in pdf_articles}
    corpus = {r["article_id"]: r for r in records}

    rows, flagged, mismatches = [], [], []
    for record in records:
        aid = record["article_id"]
        article = pdf.get(aid)
        row: dict[str, Any] = {
            "article_id": aid,
            "corpus_status": record["status"],
            "pdf_status": _pdf_status(article),
            "pdf_page": article.page if article else None,
        }
        if article is not None and (record["status"] == "repealed") != (
            row["pdf_status"] == "repealed"
        ):
            mismatches.append({k: row[k] for k in ("article_id", "corpus_status", "pdf_status")})
        if article is not None and "repealed" not in (record["status"], row["pdf_status"]):
            cosine = char_cosine(article.text, record["text"])
            ratio = length_ratio(article.text, record["text"])
            row |= {
                "cosine": round(cosine, 6),
                "length_ratio": round(ratio, 6),
                "char_delta": char_delta(article.text, record["text"]),
                "corpus_chars": len(normalize(record["text"])),
                "pdf_chars": len(normalize(article.text)),
                "flagged": is_flagged(cosine, ratio),
            }
            if row["flagged"]:
                entry = reviewed.get(aid, {"cause": UNREVIEWED, "note": ""})
                flagged.append({k: row[k] for k in ("article_id", "cosine", "length_ratio")})
                flagged[-1] |= {"char_delta": row["char_delta"], **entry}
        rows.append(row)

    pdf_unmatched = [
        {"article_id": a.article_id, "pdf_page": a.page, "pdf_status": _pdf_status(a)}
        for a in pdf_articles
        if a.article_id not in corpus
    ]
    corpus_unmatched = [
        r["article_id"] for r in records if r["status"] != "repealed" and r["article_id"] not in pdf
    ]
    scored = [r for r in rows if "cosine" in r]
    flagged_ids = {f["article_id"] for f in flagged}
    causes = Counter(f["cause"] for f in flagged)
    summary = {
        "pdf_pages": len(pages),
        "pdf_articles": len(pdf_articles),
        "pdf_headings_reversed": sum(a.direction == "reversed" for a in pdf_articles),
        "corpus_articles": len(records),
        "matched": sum(r["article_id"] in pdf for r in records),
        "scored": len(scored),
        "identical": sum(r["char_delta"] == 0 for r in scored),
        "flagged": len(flagged),
        "flagged_by_cause": {c: causes.get(c, 0) for c in (*CAUSES, UNREVIEWED)},
        "status_mismatches": len(mismatches),
        "pdf_unmatched": len(pdf_unmatched),
        "pdf_unmatched_repealed": sum(u["pdf_status"] == "repealed" for u in pdf_unmatched),
        "corpus_unmatched": len(corpus_unmatched),
        "stale_reviews": sorted(set(reviewed) - flagged_ids),
    }
    return {
        "sources": dict(sources),
        "threshold": {
            "cosine_min": COSINE_MIN,
            "length_ratio_min": LENGTH_RATIO_RANGE[0],
            "length_ratio_max": LENGTH_RATIO_RANGE[1],
            "tolerance": TOLERANCE,
            "rule": THRESHOLD_RULE,
        },
        "summary": summary,
        "distribution": {
            "cosine": distribution([r["cosine"] for r in scored]),
            "length_ratio": distribution([r["length_ratio"] for r in scored]),
        },
        "structure": _structure_problems(pdf_articles),
        "status_mismatches": mismatches,
        "pdf_unmatched": pdf_unmatched,
        "corpus_unmatched": corpus_unmatched,
        "flagged": flagged,
        "articles": rows,
    }


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verified_reference(data_dir: Path) -> tuple[Path, str]:
    """Return the HRSD PDF path and sha256 after checking it against data/sources.json."""
    manifest = fetch.manifest_path(data_dir)
    if not manifest.is_file():
        raise VerifyError(f"manifest not found: {manifest}")
    entry = next((e for e in fetch.load_manifest(manifest) if e["id"] == REFERENCE_SOURCE_ID), None)
    if entry is None or entry.get("role") != "reference":
        raise VerifyError(f"{REFERENCE_SOURCE_ID}: no reference entry in {manifest}")
    source = next(s for s in fetch.SOURCES if s.id == REFERENCE_SOURCE_ID)
    path = fetch.raw_dir(data_dir) / source.filename
    problem = fetch.check_file(entry, path)
    if problem:
        raise VerifyError(problem)
    return path, entry["sha256"]


def load_corpus(paths: build.Paths) -> tuple[list[dict[str, Any]], str]:
    """Return corpus records and their sha256, which must match labor_law.meta.json."""
    if not paths.corpus.is_file() or not paths.meta.is_file():
        raise VerifyError("corpus or meta not found; run python -m daleel.corpus.build first")
    data = paths.corpus.read_bytes()
    digest = sha256_hex(data)
    meta = json.loads(paths.meta.read_text(encoding="utf-8"))
    if meta.get("labor_law_sha256") != digest:
        raise VerifyError(f"{paths.corpus} does not match {paths.meta}; rebuild the corpus")
    lines = data.decode("utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()], digest


def summary_lines(report: Mapping[str, Any]) -> list[str]:
    s, dist = report["summary"], report["distribution"]
    out = [
        f"pdf: {s['pdf_pages']} pages, {s['pdf_articles']} articles "
        f"({s['pdf_headings_reversed']} with letter-reversed headings)",
        f"corpus: {s['corpus_articles']} articles, {s['matched']} matched in the pdf",
        f"pdf articles without a corpus match: {s['pdf_unmatched']} "
        f"({s['pdf_unmatched_repealed']} marked repealed) "
        f"{[u['article_id'] for u in report['pdf_unmatched']]}",
        f"in-force corpus articles without a pdf match: {s['corpus_unmatched']} "
        f"{report['corpus_unmatched']}",
        f"repealed-status mismatches: {s['status_mismatches']} "
        f"{[m['article_id'] for m in report['status_mismatches']]}",
        f"heading problems: {report['structure']}",
        f"scored pairs: {s['scored']}, identical multisets: {s['identical']}",
    ]
    for name in ("cosine", "length_ratio"):
        values = dist[name] or {}
        out.append(f"{name}: " + ", ".join(f"{k}={v}" for k, v in values.items()))
    out.append(f"flagged: {s['flagged']} {s['flagged_by_cause']}")
    out += [
        f"  {f['article_id']} cos={f['cosine']:.6f} ratio={f['length_ratio']:.4f} "
        f"delta={f['char_delta']} {f['cause']}: {f['note']}"
        for f in report["flagged"]
    ]
    if s["stale_reviews"]:
        out.append(f"reviews for articles no longer flagged: {s['stale_reviews']}")
    return out


def review_path(data_dir: Path) -> Path:
    return data_dir / "corpus" / "verification_review.json"


def report_path(data_dir: Path) -> Path:
    return data_dir / "corpus" / "verification.json"


def run(data_dir: Path) -> int:
    paths = build.Paths(data_dir)
    try:
        pdf_path, pdf_sha = verified_reference(data_dir)
        records, corpus_sha = load_corpus(paths)
        review_raw = review_path(data_dir).read_bytes() if review_path(data_dir).is_file() else b""
        review = json.loads(review_raw.decode("utf-8")) if review_raw else {"articles": {}}
        sources = {
            "reference_source_id": REFERENCE_SOURCE_ID,
            "reference_pdf_sha256": pdf_sha,
            "labor_law_sha256": corpus_sha,
            "review_sha256": sha256_hex(review_raw),
        }
        report = make_report(extract_pages(pdf_path), records, review, sources)
    except VerifyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    report_path(data_dir).write_text(text, encoding="utf-8", newline="\n")
    print("\n".join(summary_lines(report)))
    print(f"wrote {report_path(data_dir)}")
    unreviewed = report["summary"]["flagged_by_cause"][UNREVIEWED]
    return 1 if unreviewed or report["summary"]["stale_reviews"] else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m daleel.corpus.verify_hrsd", description=__doc__
    )
    parser.add_argument("--data-dir", type=Path, default=fetch.DEFAULT_DATA_DIR)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return run(args.data_dir)


if __name__ == "__main__":
    raise SystemExit(main())
