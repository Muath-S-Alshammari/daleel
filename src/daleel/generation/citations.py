"""Map citations in a model answer back to article ids, and detect the refusal.

A citation is a bracketed label, [المادة 53] or [المادة 79 مكرر], or the bare number the model
also writes, [53], المادة [53] or [79 مكرر], with Western or Eastern Arabic digits and optional
parentheses around مكرر. The doubled form المادة [المادة 53] counts once, as does any repeat. A
well-formed label that names no corpus article is unknown. Any other bracketed text that holds a
digit or mentions المادة ([229 أ], [7/3], [المادة 53، 54]) is unparsed.

The answer is a refusal when the refusal sentence appears anywhere in it.
"""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from daleel.generation.prompt import BIS, REFUSAL, label, make_label

DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "0123456789" * 2, "‎‏؜")
CITATION = re.compile(rf"\[\s*(?:المادة\s*)?([0-9]+)\s*(\(\s*{BIS}\s*\)|{BIS})?\s*\]")
BRACKETED = re.compile(r"\[[^\[\]]*(?:المادة|[0-9])[^\[\]]*\]")


@dataclass(frozen=True)
class Citations:
    article_ids: list[str]
    unknown: list[str]
    unparsed: list[str]


def label_index(articles: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Label to article id for every corpus article; labels must be unique."""
    index: dict[str, str] = {}
    for article in articles:
        key = label(article)
        if key in index:
            raise ValueError(f"{article['article_id']} and {index[key]} share the label {key}")
        index[key] = article["article_id"]
    return index


def _unique(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))


def parse_citations(text: str, index: Mapping[str, str]) -> Citations:
    text = text.translate(DIGITS)
    labels = [make_label(int(m[1]), m[2] is not None) for m in CITATION.finditer(text)]
    return Citations(
        article_ids=_unique(index[x] for x in labels if x in index),
        unknown=_unique(x for x in labels if x not in index),
        unparsed=_unique(m[0] for m in BRACKETED.finditer(text) if not CITATION.fullmatch(m[0])),
    )


def normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def is_refusal(text: str) -> bool:
    return REFUSAL in normalize_whitespace(text)
