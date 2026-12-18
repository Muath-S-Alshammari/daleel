"""Quantities in Arabic text: digits, cardinal number words and percentages.

The evidence gate uses this to check that every quantity in an answer appears, with the same
value, in a cited article. Text is normalized first (Eastern digits, alef and ta marbuta forms,
diacritics). Compounds are read the way the law writes them: مائة وثمانون, اثنتي عشرة, خمسة عشر,
ثمانيًا وأربعين, ثلاثة آلاف, 100 ألف. A percentage is a number followed by % or ٪, في المائة or
بالمائة, and keeps its own flag, so 50% and 50 يومًا differ.

Not quantities: square-bracketed text (citation labels), list markers at the start of a line,
references to articles, paragraphs or items (المادة 16, المادة (الثالثة والسبعين), الفقرة (1)) and
ordinals such as الحادية عشرة. Fractions (نصف, ثلث), duals (يومين) and multiples (ضعف) are not read.
"""

import re
from dataclasses import dataclass
from fractions import Fraction

from daleel.text.normalize import normalize

UNIT = "unit"
TEEN_PREFIX = "teen_prefix"
TEN = "ten"
TENS = "tens"
HUNDRED = "hundred"
THOUSAND = "thousand"
MILLION = "million"
PLACE = {UNIT: 0, TEEN_PREFIX: 0, TEN: 1, TENS: 1, HUNDRED: 2, THOUSAND: 3, MILLION: 4}
MULTIPLIERS = {1000, 1_000_000}


@dataclass(frozen=True)
class Word:
    kind: str
    value: int


def _lexicon() -> dict[str, Word]:
    words: dict[str, Word] = {}

    def add(kind: str, value: int, forms: str) -> None:
        for form in forms.split():
            words[normalize(form)] = Word(kind, value)

    units = (
        (1, "واحد واحدة"),
        (2, "اثنان اثنين اثنتان اثنتين"),
        (3, "ثلاث ثلاثة ثلاثا"),
        (4, "أربع أربعة أربعا"),
        (5, "خمس خمسة خمسا"),
        (6, "ست ستة ستا"),
        (7, "سبع سبعة سبعا"),
        (8, "ثمان ثماني ثمانية ثمانيا"),
        (9, "تسع تسعة تسعا"),
    )
    for value, forms in units:
        add(UNIT, value, forms)
    add(TEEN_PREFIX, 1, "أحد إحدى")
    add(TEEN_PREFIX, 2, "اثنا اثني اثنتا اثنتي")
    add(TEN, 10, "عشر عشرة عشرا")
    tens = ("عشر", "ثلاث", "أربع", "خمس", "ست", "سبع", "ثمان", "تسع")
    for i, stem in enumerate(tens, 2):
        add(TENS, i * 10, f"{stem}ون {stem}ين")
    add(HUNDRED, 100, "مائة مئة")
    add(HUNDRED, 200, "مائتان مائتين مائتا مائتي مئتان مئتين")
    for i, stem in enumerate(("ثلاث", "أربع", "خمس", "ست", "سبع", "ثمان", "تسع"), 3):
        add(HUNDRED, i * 100, f"{stem}مائة {stem}مئة")
    add(THOUSAND, 1000, "ألف ألفا آلاف")
    add(THOUSAND, 2000, "ألفان ألفين")
    add(MILLION, 1_000_000, "مليون ملايين")
    return words


def _normalized(words: str) -> set[str]:
    return {normalize(w) for w in words.split()}


WORDS = _lexicon()
ORDINALS = _normalized(
    "أول أولى حادي حادية ثاني ثانية ثالث ثالثة رابع رابعة خامس خامسة سادس سادسة "
    "سابع سابعة ثامن ثامنة تاسع تاسعة عاشر عاشرة"
)
REFERENCE_HEADS = _normalized("مادة مادتين مادتان مواد فقرة فقرتين فقرتان فقرات بند بندين بنود")
REFERENCE_PARTS = _normalized("بعد مكرر فرعية فرعيتين")
PERCENT_SIGNS = {"%", "٪"}
PERCENT_WORDS = _normalized("المائة المئة")
PERCENT_JOINED = _normalized("بالمائة بالمئة")

BRACKETS = re.compile(r"\[[^\[\]]*\]")
LIST_MARKER = re.compile(
    r"^[ \t]*\(?[0-9٠-٩]+(?:[ \t]*/[ \t]*[0-9٠-٩]+)?[ \t]*[-–.)]", re.MULTILINE
)
TOKEN = re.compile(r"\d+(?:[,٬]\d{3})+(?!\d)|\d+(?:[.٫]\d+)?|[%٪]|[^\W\d_]+|[^\w\s]")
NUMBER = re.compile(r"\d")
DROPPED = {"(", ")"}


@dataclass(frozen=True, order=True)
class Quantity:
    value: Fraction
    percent: bool = False

    def __str__(self) -> str:
        value = self.value
        text = str(value.numerator) if value.denominator == 1 else str(float(value))
        return text + ("%" if self.percent else "")


def _forms(token: str) -> list[str]:
    """The token, then without one clitic (ب ل ف ك or لل), then without the article ال."""
    out = [token]
    if token.startswith("لل") and len(token) > 3:
        out.append("ال" + token[2:])
    elif token[:1] in ("ب", "ل", "ف", "ك") and len(token) > 3:
        out.append(token[1:])
    out += [f[2:] for f in list(out) if f.startswith("ال") and len(f) > 3]
    return out


def _lookup(token: str, table: set[str] | dict[str, Word]) -> str | None:
    return next((f for f in _forms(token) if f in table), None)


def _word(token: str) -> tuple[Word | None, bool]:
    """The number word a token spells and whether it carries a leading و."""
    form = _lookup(token, WORDS)
    if form is not None:
        return WORDS[form], False
    if token.startswith("و") and len(token) > 2:
        form = _lookup(token[1:], WORDS)
        if form is not None:
            return WORDS[form], True
    return None, False


def _strip_waw(token: str) -> str:
    return token[1:] if token.startswith("و") and len(token) > 2 else token


def _is(token: str, table: set[str]) -> bool:
    return _lookup(token, table) is not None or _lookup(_strip_waw(token), table) is not None


def _tokens(text: str) -> tuple[list[str], list[bool]]:
    """Tokens with parentheses dropped; a standalone و joins the token after it."""
    text = LIST_MARKER.sub(" ", BRACKETS.sub(" ", text))
    tokens: list[str] = []
    joined: list[bool] = []
    waw = False
    for token in TOKEN.findall(normalize(text)):
        if token in DROPPED:
            continue
        if token == "و":
            waw = True
            continue
        tokens.append(token)
        joined.append(waw)
        waw = False
    return tokens, joined


def _skip_reference(tokens: list[str], i: int) -> int:
    while i < len(tokens):
        token = tokens[i]
        word, _ = _word(token)
        if (
            NUMBER.match(token)
            or (word is not None and word.kind != UNIT)
            or _is(token, ORDINALS)
            or _is(token, REFERENCE_PARTS)
            or (len(token) == 1 and token.isalpha())
        ):
            i += 1
        else:
            break
    return i


def _skip_ordinal(tokens: list[str], i: int) -> int:
    while i < len(tokens):
        word, _ = _word(tokens[i])
        if (word is not None and word.kind in (TEN, TENS, HUNDRED)) or _is(
            tokens[i], ORDINALS | REFERENCE_PARTS
        ):
            i += 1
        else:
            break
    return i


def _joins(previous: Word, word: Word, waw: bool) -> bool:
    if not waw:
        if word.kind == TEN:
            return previous.kind in (UNIT, TEEN_PREFIX)
        if word.kind == HUNDRED and word.value == 100:
            return previous.kind == UNIT
        return word.kind in (THOUSAND, MILLION) and word.value in MULTIPLIERS
    if previous.kind == UNIT and word.kind == TENS:
        return True
    return (
        PLACE[previous.kind] >= 2
        and PLACE[word.kind] < PLACE[previous.kind]
        and word.kind != TEEN_PREFIX
    )


def _evaluate(words: list[Word]) -> int:
    total = 0
    current = 0
    previous: Word | None = None
    for word in words:
        if word.kind in (THOUSAND, MILLION) and word.value in MULTIPLIERS:
            total += (current or 1) * word.value
            current = 0
        elif word.kind == HUNDRED and word.value == 100 and previous and previous.kind == UNIT:
            current += previous.value * 99
        else:
            current += word.value
        previous = word
    return total + current


def _digits(token: str) -> Fraction:
    if re.fullmatch(r"\d+(?:[,٬]\d{3})+", token):
        return Fraction(int(re.sub(r"[,٬]", "", token)))
    return Fraction(token.replace("٫", "."))


def _number(tokens: list[str], joined: list[bool], i: int) -> tuple[Fraction, int] | None:
    token = tokens[i]
    if NUMBER.match(token):
        value = _digits(token)
        j = i + 1
        if j < len(tokens) and not joined[j]:
            word, waw = _word(tokens[j])
            if word is not None and not waw and word.value in MULTIPLIERS:
                value *= word.value
                j += 1
        return value, j
    word, _ = _word(token)
    if word is None:
        return None
    if word.kind == TEEN_PREFIX:
        following, waw = _word(tokens[i + 1]) if i + 1 < len(tokens) else (None, False)
        if following is None or following.kind != TEN or waw or joined[i + 1]:
            return None
    words = [word]
    j = i + 1
    while j < len(tokens):
        nxt, waw = _word(tokens[j])
        if nxt is None or not _joins(words[-1], nxt, waw or joined[j]):
            break
        words.append(nxt)
        j += 1
    return Fraction(_evaluate(words)), j


def _percent(tokens: list[str], i: int) -> tuple[bool, int]:
    if i < len(tokens) and tokens[i] in PERCENT_SIGNS:
        return True, i + 1
    if i < len(tokens) and tokens[i] in PERCENT_JOINED:
        return True, i + 1
    if i + 1 < len(tokens) and tokens[i] == "في" and tokens[i + 1] in PERCENT_WORDS:
        return True, i + 2
    return False, i


def quantities(text: str) -> list[Quantity]:
    tokens, joined = _tokens(text)
    found: list[Quantity] = []
    i = 0
    while i < len(tokens):
        if _is(tokens[i], REFERENCE_HEADS):
            i = _skip_reference(tokens, i + 1)
            continue
        if _is(tokens[i], ORDINALS):
            i = _skip_ordinal(tokens, i + 1)
            continue
        number = _number(tokens, joined, i)
        if number is None:
            i += 1
            continue
        value, i = number
        percent, i = _percent(tokens, i)
        found.append(Quantity(value, percent))
    return found
