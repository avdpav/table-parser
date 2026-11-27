"""Language-independent cleanup of a cell's OCR text.

Language strategies (`table_parser.language`) build on `clean_cell`.
"""

from __future__ import annotations

import re

# Word wrapped with a hyphen inside a cell: "Кіль-\nкість" -> "Кількість".
# Only before a lowercase letter (checked in `_unwrap`), in any alphabet.
_HYPHEN_WRAP = re.compile(r"(?<=[^\W\d_])-\n(?=[^\W\d_])")
# Code wrapped after a hyphen: "5320-\n3502121" -> "5320-3502121".
_CODE_WRAP = re.compile(r"(?<=\d)-\n(?=\d)")

# A cell holding nothing but an I-like glyph is the digit 1 (tesseract
# often reads a lone "1" as Latin "I"/"l").
LONE_ONE = frozenset({"I", "l", "|"})

# Characters that table rules / speckles turn into at a line's edges.
_LEAD_JUNK = set("|[]{}‘'`.,_:;~ ")
_TRAIL_JUNK = set("|[]{}‘'`_~ ")
_PAIRS = {"(": ")", "[": "]", "{": "}"}
_CLOSERS = {v: k for k, v in _PAIRS.items()}


def _strip_edges(line: str) -> str:
    line = line.strip()
    while line and (line[0] in _LEAD_JUNK or (line[0] in _PAIRS and _PAIRS[line[0]] not in line)):
        line = line[1:]
    while line and (line[-1] in _TRAIL_JUNK or (line[-1] in _CLOSERS and _CLOSERS[line[-1]] not in line)):
        line = line[:-1]
    return line.strip()


def _unwrap(m: re.Match[str]) -> str:
    return "" if m.string[m.end()].islower() else m[0]


def clean_cell(text: str, lone_one: frozenset[str] = LONE_ONE) -> str:
    """Join wrapped lines and strip rule debris from a cell's text.

    A cell holding only one of `lone_one` is read as the digit "1".
    """
    if not text:
        return ""
    # Checked before edge stripping, which would discard a lone "|".
    if text.strip() in lone_one:
        return "1"
    text = _HYPHEN_WRAP.sub(_unwrap, text)
    text = _CODE_WRAP.sub("-", text)
    lines = [_strip_edges(ln) for ln in text.splitlines()]
    text = " ".join(ln for ln in lines if ln)
    return re.sub(r"\s+", " ", text).strip()
