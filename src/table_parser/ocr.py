from __future__ import annotations

import os
from typing import NamedTuple

import cv2
import numpy as np
import pytesseract

from table_parser.postprocess import clean_cell
from table_parser.script import cell_case, has_latin, prefer_alt, unify

# We parallelise across cells ourselves; letting every tesseract process
# also spin up OpenMP threads oversubscribes the CPU (~20x slower).
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

LANG = "ukr+eng"
# Second opinion for words LANG reads as Latin (see table_parser.script).
ALT_LANG = "ukr"
# Pixels cut from each side of a cell so table rules don't leak into OCR.
INSET = 6
# Inset used instead on the right side when text runs into the right rule
# (right-aligned amounts): INSET would clip the last glyph, turning a cut
# "0" into "C" and a cut "6" into "€". The rule is then removed by shape.
EDGE_INSET = 2
# A straight ink run at least this share of the crop's height (width) long
# is a table rule; text strokes are far shorter.
RULE_LENGTH = 0.7
# Smallest component (px) that counts as a glyph clipped by the crop edge.
MIN_GLYPH_AREA = 20
PAD = 20
# Below this many dark pixels (after removing rule remnants) a cell is empty.
# A thin "1" at 300 dpi is only ~35 px, so keep this small.
MIN_INK_PIXELS = 12
DARK = 160
# Max thickness (px) of a table-rule remnant left inside a cell crop.
RULE_THICKNESS = 4
# Margin kept around the text when trimming a cell crop.
TRIM_MARGIN = 4
# Trimmed text shorter than this (px) is treated as a single line of text:
# a lone digit, but also a full line such as "1 800,00" or an item code.
# Measured over all 677 non-empty cells of the 300 dpi samples: single lines
# trim to 21-45 px, two-line cells to 60-108 px, so any value in 46-60
# splits them perfectly; 52 is the middle of that gap.
SMALL_TEXT_HEIGHT = 52
# Upscale factors tried in turn on single-line text until one yields a reading.
SMALL_TEXT_SCALES = (2, 3)
# Kernel of the min-filter that thickens strokes of faint, thin-serif scans.
THICKEN_KERNEL = np.ones((2, 2), np.uint8)
# psm 6 = uniform block of text (multi-line cells); fall back to single
# line (7), raw line (13, no layout analysis: the only mode that reliably
# reads a lone thin "1") and single char (10) for content psm 6 drops.
PSMS = (6, 7, 13, 10)


class Reading(NamedTuple):
    text: str
    confidence: float  # mean word confidence (0-100); -1 when nothing was read


NOTHING = Reading("", -1.0)


class Word(NamedTuple):
    text: str
    confidence: float
    box: tuple[int, int, int, int]  # left, top, width, height
    line: tuple[int, int, int]  # tesseract block, paragraph, line




def _components(crop: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ink components of `crop`: labels, stats and a per-label rule flag.

    Rule remnants are components that touch the crop border and are either
    thin slivers or span most of the crop.
    """
    ink = (crop < DARK).astype(np.uint8)
    n, raw_labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    labels = np.asarray(raw_labels, dtype=np.int32)
    h, w = ink.shape
    rule = np.zeros(n, dtype=bool)
    for i in range(1, n):
        x, y, bw, bh, _area = stats[i]
        touches = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        sliver = bw <= RULE_THICKNESS or bh <= RULE_THICKNESS
        spans = bw >= 0.8 * w or bh >= 0.8 * h
        rule[i] = touches and (sliver or spans)
    return labels, stats, rule


def _clipped_right(crop: np.ndarray) -> bool:
    """Whether a glyph runs into the right edge of `crop` (and so was cut)."""
    _labels, stats, rule = _components(crop)
    h, w = crop.shape
    for i in range(1, len(stats)):
        x, y, bw, bh, area = stats[i]
        if rule[i] or area < MIN_GLYPH_AREA or bh >= SMALL_TEXT_HEIGHT:
            continue
        if x + bw >= w and y > 0 and y + bh < h:
            return True
    return False


def _strip_rules(crop: np.ndarray) -> np.ndarray:
    """Whiten long straight lines (table rules) in `crop`.

    Unlike the component test of `_content`, this separates a rule from a
    glyph that touches it.
    """
    ink = (crop < DARK).astype(np.uint8)
    h, w = ink.shape
    vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(int(RULE_LENGTH * h), 15)))
    horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (max(int(RULE_LENGTH * w), 15), 1))
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, vertical) | cv2.morphologyEx(ink, cv2.MORPH_OPEN, horizontal)
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8)).astype(bool)
    out = crop.copy()
    out[lines] = 255
    return out


def _content(crop: np.ndarray) -> np.ndarray | None:
    """Return `crop` trimmed to its text, or None if it holds no text.

    Rule remnants (see `_components`) are whitened. Everything else keeps
    its original gray levels: thin serif glyphs need their soft edges.
    """
    labels, _stats, rule = _components(crop)
    rule_px = rule[labels]
    text = (labels > 0) & ~rule_px
    if int(text.sum()) < MIN_INK_PIXELS:
        return None
    clean = crop.copy()
    rule_mask = cv2.dilate(rule_px.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    clean[rule_mask] = 255
    ys, xs = np.nonzero(text)
    m = TRIM_MARGIN
    return clean[max(ys.min() - m, 0) : ys.max() + m + 1, max(xs.min() - m, 0) : xs.max() + m + 1]


def thicken(gray: np.ndarray) -> np.ndarray:
    """Grow dark strokes by ~1 px, making faint hairline serifs legible."""
    return cv2.erode(gray, THICKEN_KERNEL)


def _pad(img: np.ndarray) -> np.ndarray:
    return cv2.copyMakeBorder(img, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=255)


def _words(img: np.ndarray, lang: str, psm: int) -> list[Word]:
    data = pytesseract.image_to_data(
        img, lang=lang, config=f"--psm {psm}", output_type=pytesseract.Output.DICT
    )
    out: list[Word] = []
    for i, text in enumerate(data["text"]):
        text = text.strip()
        if not text:
            continue
        box = (data["left"][i], data["top"][i], data["width"][i], data["height"][i])
        line = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        out.append(Word(text, float(data["conf"][i]), box, line))
    return out


def _join(words: list[Word]) -> str:
    lines: dict[tuple[int, int, int], list[str]] = {}
    for w in words:
        lines.setdefault(w.line, []).append(w.text)
    return "\n".join(" ".join(ws) for ws in lines.values())


def _overlaps(a: Word, b: Word) -> bool:
    """Same word in two readings: boxes share most of the narrower width."""
    ax, ay, aw, ah = a.box
    bx, by, bw, bh = b.box
    dx = min(ax + aw, bx + bw) - max(ax, bx)
    dy = min(ay + ah, by + bh) - max(ay, by)
    return dy > 0 and dx >= 0.5 * min(aw, bw)


def _merge(primary: list[Word], alt: list[Word]) -> list[Word]:
    """Replace `primary` words by their `alt` reading where `prefer_alt` says so.

    Only words that match one-to-one are compared; where the two readings
    split the text into words differently, `primary` is kept.
    """
    matches = [[j for j, b in enumerate(alt) if _overlaps(a, b)] for a in primary]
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


def _read(img: np.ndarray, lang: str) -> Reading:
    """OCR a trimmed text image; the text is cleaned with `clean_cell`.

    With the default `ukr+eng`, a reading that contains Latin letters is
    re-read with `ukr` alone and the two are merged word by word, since
    `ukr+eng` often reads Cyrillic words as Latin look-alikes.
    """
    img = _pad(img)
    for psm in PSMS:
        words = _words(img, lang, psm)
        # Judged after cleaning: a read of pure rule debris (e.g. "]") is
        # no reading at all, so the next psm gets its chance.
        if not clean_cell(_join(words)):
            continue
        if lang == LANG and any(has_latin(w.text) for w in words):
            words = _merge(words, _words(img, ALT_LANG, psm))
        words = [w._replace(text=unify(w.text)) for w in words]
        return Reading(clean_cell(_join(words)), sum(w.confidence for w in words) / len(words))
    return NOTHING


def _read_small(content: np.ndarray, lang: str) -> Reading:
    """Read single-line text, upscaled: tesseract often drops a lone thin
    "1" at native size. Upscaling more only when needed, since bigger isn't
    uniformly better ("11" turns into "1" at 3x on some scans)."""
    for scale in SMALL_TEXT_SCALES:
        img = cv2.resize(content, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        reading = _read(img, lang)
        if reading.text:
            return reading
    return NOTHING


def read_cell(gray: np.ndarray, x1: int, y1: int, x2: int, y2: int, lang: str = LANG) -> Reading:
    """OCR one table cell and return its cleaned text.

    Regular text is read twice, as-is and with thickened strokes (which
    rescues faint thin-serif scans where tesseract garbles or drops letters
    but can blur bold print), and tesseract's confidence picks the winner.
    Single-line text is upscaled instead of thickened, because thickening
    merges the serifs of small glyphs ("11" -> "п"). Text that runs into
    the right rule is re-cropped closer to it (see EDGE_INSET).
    """
    crop = gray[y1 + INSET : y2 - INSET, x1 + INSET : x2 - INSET]
    if crop.size == 0:
        return NOTHING
    if _clipped_right(crop):
        # Right side only: widening the left too lets rule residue in as a
        # leading "І", and left-aligned text isn't clipped in practice.
        crop = _strip_rules(gray[y1 + INSET : y2 - INSET, x1 + INSET : x2 - EDGE_INSET])
    content = _content(crop)
    if content is None:
        return NOTHING
    if content.shape[0] < SMALL_TEXT_HEIGHT:
        return _read_small(content, lang)
    best = _read(content, lang)
    # Thicken before trimming so the grown strokes also count as ink.
    thick = _content(thicken(crop))
    if thick is not None:
        reading = _read(thick, lang)
        if reading.confidence > best.confidence:
            best = reading
    return best


def ocr_cell(
    gray: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    lang: str = LANG,
    dec_sep: str | None = None,
    thousands_sep: str | None = None,
) -> str | float:
    txt: str = read_cell(gray, x1, y1, x2, y2, lang).text

    try:
        if thousands_sep:
            txt = txt.replace(thousands_sep, "")
        if dec_sep:
            txt = txt.replace(dec_sep, ".")

        return float(txt)
    except ValueError:
        return txt
