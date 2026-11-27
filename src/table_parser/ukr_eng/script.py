"""Word-level Cyrillic/Latin disambiguation of OCR output.

The `ukr+eng` model often reads Cyrillic words as Latin look-alikes
("ШТ" -> "WT", "РЕМІНЬ" -> "PEMIHb") and is *more* confident in the misread
than `ukr` is in the right reading, so confidence alone can't pick between
the two models. Two properties of real words can:

- a word is written in one alphabet (letters such as А/A, which look the
  same in both, are compatible with either);
- a word has one casing pattern: all upper, all lower or Title case.
"""

from __future__ import annotations

from typing import Literal

Script = Literal["cyr", "lat", "mixed"]
Case = Literal["upper", "lower", "title", "mixed"]

# Latin letters visually identical to a Cyrillic one, and the reverse.
_LAT_TO_CYR = {
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "I": "І", "K": "К", "M": "М",
    "O": "О", "P": "Р", "T": "Т", "X": "Х",
    "a": "а", "c": "с", "e": "е", "i": "і", "o": "о", "p": "р", "x": "х", "y": "у",
}
_CYR_TO_LAT = {v: k for k, v in _LAT_TO_CYR.items()}
_FOLD = str.maketrans(_LAT_TO_CYR)

# A `ukr` word read at least this confidently beats a differing `ukr+eng`
# word that is just as plausible. `ukr` reads genuine Latin text as
# low-confidence garbage (M113 -> "МІІЗ" at 45) but its correct readings of
# words `ukr+eng` turns Latin are in the 70s-90s ("ШТ" at 72-84). Swept over
# the samples: 50-55 score best; 45 loses "МВД" (2108), 60+ loses cells of
# 7269 and 7199. 52 is the middle of that range.
UKR_TRUST = 52


def is_cyrillic(ch: str) -> bool:
    return "Ѐ" <= ch <= "ӿ"


def is_latin(ch: str) -> bool:
    return ch.isascii() and ch.isalpha()


def has_latin(word: str) -> bool:
    return any(is_latin(ch) for ch in word)


def fold(word: str) -> str:
    """Map Latin look-alikes to Cyrillic, so equivalent readings compare equal."""
    return word.translate(_FOLD)


def script_of(word: str) -> Script | None:
    """The alphabet of the word's unambiguous letters; None if it has none."""
    cyr = any(is_cyrillic(ch) and ch not in _CYR_TO_LAT for ch in word)
    lat = any(is_latin(ch) and ch not in _LAT_TO_CYR for ch in word)
    if cyr and lat:
        return "mixed"
    return "cyr" if cyr else "lat" if lat else None


def case_class(word: str) -> Case | None:
    letters = [ch for ch in word if ch.isalpha()]
    if not letters:
        return None
    if all(ch.isupper() for ch in letters):
        return "upper"
    if all(ch.islower() for ch in letters):
        return "lower"
    if letters[0].isupper() and all(ch.islower() for ch in letters[1:]):
        return "title"
    return "mixed"


def is_valid(word: str) -> bool:
    return script_of(word) != "mixed" and case_class(word) != "mixed"


def unify(word: str) -> str:
    """Write a word's look-alike letters in the alphabet of its other letters.

    A word whose letters are all look-alikes ("TK", "A3") is left as is.
    """
    script = script_of(word)
    if script == "cyr":
        return word.translate(_FOLD)
    if script == "lat":
        return "".join(_CYR_TO_LAT.get(ch, ch) for ch in word)
    return word


def cell_case(words: list[str]) -> Case | None:
    """Majority case (upper/lower) of a cell's words with 2+ letters."""
    upper = lower = 0
    for word in words:
        if sum(ch.isalpha() for ch in word) < 2:
            continue
        case = case_class(word)
        upper += case == "upper"
        lower += case == "lower"
    if upper == lower:
        return None
    return "upper" if upper > lower else "lower"


def is_lookalike(a: str, b: str) -> bool:
    """Whether `a` and `b` could be the same glyphs read in other alphabets.

    Such a misread swaps letters glyph for glyph ("WT"/"ШТ", "MB]"/"МВД")
    and never touches digits, which both models read alike. This rejects
    unrelated readings: "Ne" (the "№" sign) vs "м", "H1664/2" vs "НІ664/2",
    "B3" vs "83".
    """
    return len(a) == len(b) and all(
        x == y for x, y in zip(a, b) if x.isdigit() or y.isdigit()
    )


def prefer_alt(primary: str, primary_conf: float, alt: str, alt_conf: float, context: Case | None) -> bool:
    """Whether the `ukr` reading `alt` of a word should replace `primary`
    (the `ukr+eng` reading). `context` is the case of the rest of the cell."""
    if fold(primary) == fold(alt) or not is_lookalike(primary, alt):
        return False
    p_valid, a_valid = is_valid(primary), is_valid(alt)
    if p_valid != a_valid:
        return a_valid
    p_case, a_case = case_class(primary), case_class(alt)
    if context and p_case and a_case and p_case != a_case and context in (p_case, a_case):
        return a_case == context
    if alt_conf >= UKR_TRUST:
        return True
    return alt_conf > primary_conf
