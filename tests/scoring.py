"""Cell-level comparison of parsed tables against ground truth."""

from __future__ import annotations

import csv
import re
from pathlib import Path

# Latin/Cyrillic (and digit/letter) pairs that are visually identical in a
# scan; OCR can't be expected to tell them apart, so fold them before
# comparing. Real misreads (e.g. "шт" -> "WT") still count as errors.
_HOMOGLYPHS = str.maketrans({
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "I": "І", "K": "К", "M": "М",
    "O": "О", "P": "Р", "T": "Т", "X": "Х", "Y": "У",
    "a": "а", "c": "с", "e": "е", "i": "і", "o": "о", "p": "р", "x": "х", "y": "у",
    "З": "3",
})


def normalize(cell: str) -> str:
    """Ignore whitespace (line-wrap artefacts) and fold homoglyphs."""
    return re.sub(r"\s+", "", cell).translate(_HOMOGLYPHS)


def cell_matches(actual: str | float | None, expected: str | float) -> bool:
    """Compare a parsed cell with ground truth.

    Numeric cells come back as floats, while expected values are usually text
    (CSV, TOML); compare those numerically, everything else as normalized text.
    """
    if actual is None:
        return False
    if isinstance(actual, float) or isinstance(expected, (int, float)):
        try:
            return float(actual) == float(expected)
        except ValueError:
            return False
    return normalize(actual) == normalize(expected)


def load_csv(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.reader(fh))


def cell_accuracy(actual: list[list[str | float]], expected: list[list[str]]) -> float:
    """Share of expected cells matched exactly (after normalisation)."""
    total = sum(len(r) for r in expected)
    hits = 0
    for r, exp_row in enumerate(expected):
        act_row = actual[r] if r < len(actual) else []
        for c, exp in enumerate(exp_row):
            act = act_row[c] if c < len(act_row) else None
            hits += cell_matches(act, exp)
    return hits / total if total else 1.0


def mismatches(
    actual: list[list[str | float]], expected: list[list[str]]
) -> list[tuple[int, int, str | float, str]]:
    out = []
    for r, exp_row in enumerate(expected):
        act_row = actual[r] if r < len(actual) else []
        for c, exp in enumerate(exp_row):
            act = act_row[c] if c < len(act_row) else "<missing>"
            if act == "<missing>" or not cell_matches(act, exp):
                out.append((r, c, act, exp))
    return out
