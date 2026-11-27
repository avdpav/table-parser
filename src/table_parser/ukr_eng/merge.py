"""Word-by-word merge of a `ukr+eng` reading with a `ukr` re-reading."""

from __future__ import annotations

from table_parser.models import Word
from table_parser.ukr_eng.script import cell_case, prefer_alt


def overlaps(a: Word, b: Word) -> bool:
    """Same word in two readings: boxes share most of the narrower width."""
    ax, ay, aw, ah = a.box
    bx, by, bw, bh = b.box
    dx = min(ax + aw, bx + bw) - max(ax, bx)
    dy = min(ay + ah, by + bh) - max(ay, by)
    return dy > 0 and dx >= 0.5 * min(aw, bw)


def merge(primary: list[Word], alt: list[Word]) -> list[Word]:
    """Replace `primary` words by their `alt` reading where `prefer_alt` says so.

    Only words that match one-to-one are compared; where the two readings
    split the text into words differently, `primary` is kept.
    """
    matches = [[j for j, b in enumerate(alt) if overlaps(a, b)] for a in primary]
    claims = [0] * len(alt)
    for js in matches:
        for j in js:
            claims[j] += 1
    texts = [w.text for w in primary]
    out: list[Word] = []
    for i, (word, js) in enumerate(zip(primary, matches)):
        if len(js) == 1 and claims[js[0]] == 1:
            other = alt[js[0]]
            context = cell_case(texts[:i] + texts[i + 1 :])
            if prefer_alt(word.text, word.confidence, other.text, other.confidence, context):
                word = word._replace(text=other.text, confidence=other.confidence)
        out.append(word)
    return out
