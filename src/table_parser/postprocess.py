from __future__ import annotations

import re

# Tesseract's ukr/eng models rarely emit "№"; it comes out as one of these.
_NUMERO = re.compile(r"(?<!\w)(?:No|Ne|N°|Nº|Мо|мо|Ме|Nо)(?=\s?\d|\s+з/п)")
# Word wrapped with a hyphen inside a cell: "Кіль-\nкість" -> "Кількість".
_HYPHEN_WRAP = re.compile(r"(?<=[^\W\d_])-\n(?=[^\W\d_A-ZА-ЯІЇЄҐ])")
# Code wrapped after a hyphen: "5320-\n3502121" -> "5320-3502121".
_CODE_WRAP = re.compile(r"(?<=\d)-\n(?=\d)")

# A cell holding nothing but an I-like glyph is the digit 1 (tesseract
# often reads a lone "1" as Cyrillic "І" or Latin "I"/"l").
_LONE_ONE = {"І", "I", "l", "|", "і"}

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


def clean_cell(text: str) -> str:
    if not text:
        return ""
    # Checked before edge stripping, which would discard a lone "|".
    if text.strip() in _LONE_ONE:
        return "1"
    text = _HYPHEN_WRAP.sub("", text)
    text = _CODE_WRAP.sub("-", text)
    lines = [_strip_edges(ln) for ln in text.splitlines()]
    text = " ".join(ln for ln in lines if ln)
    text = re.sub(r"\s+", " ", text).strip()
    return _NUMERO.sub("№", text)
