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


def load_csv(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.reader(fh))


def cell_accuracy(actual: list[list[str]], expected: list[list[str]]) -> float:
    """Share of expected cells matched exactly (after normalisation)."""
    total = sum(len(r) for r in expected)
    hits = 0
    for r, exp_row in enumerate(expected):
        act_row = actual[r] if r < len(actual) else []
        for c, exp in enumerate(exp_row):
            act = act_row[c] if c < len(act_row) else None
            hits += act is not None and normalize(act) == normalize(exp)
    return hits / total if total else 1.0


def mismatches(actual: list[list[str]], expected: list[list[str]]) -> list[tuple[int, int, str, str]]:
    out = []
    for r, exp_row in enumerate(expected):
        act_row = actual[r] if r < len(actual) else []
        for c, exp in enumerate(exp_row):
            act = act_row[c] if c < len(act_row) else "<missing>"
            if normalize(act) != normalize(exp):
                out.append((r, c, act, exp))
    return out
