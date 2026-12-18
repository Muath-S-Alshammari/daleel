"""Deterministic Arabic writing variants of a question, for the robustness record set.

Each type rewrites the question the way people write it differently, without changing a word:

hamza_alef  أ إ آ ٱ become ا and a final ى becomes ي; with none, a word-initial ا that does not
            start the article ال becomes أ
ta_marbuta  a final ة becomes ه; with none, a final ه after two letters becomes ة
diacritics  the article ال gets a sukun on its lam before a moon letter and a shadda on a sun
            letter after it (الْعمل, الشّركة); not on relative pronouns such as الذي or اللي

daleel.text.normalize folds every one of these away, so a variant normalizes to the same key as
its question. A type that would leave the question unchanged gives no variant (None). The rules
are by spelling, not by word: التزام looks like it starts with the article and is marked as if it
did, and a final ه that is a pronoun (عليه) becomes ة as a careless writer might.
"""

import re
from collections.abc import Callable

LETTER = "\u0621-\u064a"
HAMZA_ALEF = str.maketrans("أإآٱ", "اااا")
FINAL_ALEF_MAQSURA = re.compile(f"ى(?![{LETTER}])")
INITIAL_ALEF = re.compile(f"(?<![{LETTER}])ا(?!ل)(?=[{LETTER}])")
FINAL_TA_MARBUTA = re.compile(f"(?<=[{LETTER}])ة(?![{LETTER}])")
FINAL_HA = re.compile(f"(?<=[{LETTER}]{{2}})ه(?![{LETTER}])")
WORD = re.compile(f"[{LETTER}]+")
ARTICLE = re.compile(f"^([وفبك]?ال)([{LETTER}])(?=[{LETTER}])")
SUN_LETTERS = frozenset("تثدذرزسشصضطظلن")
RELATIVES = frozenset(
    ("الذي", "التي", "الذين", "اللذان", "اللذين", "اللتان", "اللتين", "اللاتي", "اللواتي")
    + ("اللائي", "اللي")
)
SUKUN = "\u0652"
SHADDA = "\u0651"

HAMZA = "hamza_alef"
TA_MARBUTA = "ta_marbuta"
DIACRITICS = "diacritics"


def _changed(original: str, variant: str) -> str | None:
    return variant if variant != original else None


def hamza_alef(text: str) -> str | None:
    out = FINAL_ALEF_MAQSURA.sub("ي", text.translate(HAMZA_ALEF))
    if out == text:
        out = INITIAL_ALEF.sub("أ", text)
    return _changed(text, out)


def ta_marbuta(text: str) -> str | None:
    out = FINAL_TA_MARBUTA.sub("ه", text)
    if out == text:
        out = FINAL_HA.sub("ة", text)
    return _changed(text, out)


def _mark_article(word: str) -> str:
    match = ARTICLE.match(word)
    if match is None or word[len(match.group(1)) - 2 :] in RELATIVES:
        return word
    article, letter = match.groups()
    marked = f"{letter}{SHADDA}" if letter in SUN_LETTERS else f"{SUKUN}{letter}"
    return article + marked + word[match.end() :]


def diacritics(text: str) -> str | None:
    return _changed(text, WORD.sub(lambda m: _mark_article(m.group()), text))


TYPES: dict[str, Callable[[str], str | None]] = {
    HAMZA: hamza_alef,
    TA_MARBUTA: ta_marbuta,
    DIACRITICS: diacritics,
}


def variants(text: str) -> dict[str, str | None]:
    """One variant per type, None where the type does not apply."""
    return {name: make(text) for name, make in TYPES.items()}
