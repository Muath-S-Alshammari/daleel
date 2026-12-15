"""Arabic normalization and tokenization for retrieval matching only.

Stored and displayed text is never normalized; these functions produce index and query keys.
"""

import re
import unicodedata

DIGITS = {cp: str(i) for i in range(10) for cp in (0x0660 + i, 0x06F0 + i)}
LETTERS = {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"}
TRANSLATION = str.maketrans({**DIGITS, **LETTERS})
TATWEEL = "ـ"
ARABIC_MARKS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭ]")
TOKEN = re.compile(r"[^\W_]+")

ARTICLE_PREFIXES = ("وال", "بال", "فال", "كال", "لل", "ال")
LETTER_PREFIXES = ("و", "ف", "ب", "ك", "ل")
MIN_STEM_AFTER_ARTICLE = 2
MIN_STEM_AFTER_LETTER = 3


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf" and c != TATWEEL)
    text = ARABIC_MARKS.sub("", text)
    text = text.translate(TRANSLATION).casefold()
    return " ".join(text.split())


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text)


def strip_prefix(token: str) -> str:
    for prefix in ARTICLE_PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= MIN_STEM_AFTER_ARTICLE:
            return token[len(prefix) :]
    for prefix in LETTER_PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= MIN_STEM_AFTER_LETTER:
            return token[len(prefix) :]
    return token


def analyze(text: str, strip_prefixes: bool = False) -> list[str]:
    tokens = tokenize(normalize(text))
    return [strip_prefix(t) for t in tokens] if strip_prefixes else tokens
