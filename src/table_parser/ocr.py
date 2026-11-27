from __future__ import annotations

import os
from typing import NamedTuple

import cv2
import numpy as np
import pytesseract

from table_parser.language import Language
from table_parser.languages import DEFAULT_LANGUAGE, get_language
from table_parser.models import Word

# We parallelise across cells ourselves; letting every tesseract process
# also spin up OpenMP threads oversubscribes the CPU (~20x slower).
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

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


def _read(img: np.ndarray, lang: Language) -> Reading:
    """OCR a trimmed text image with `lang`'s model.

    The words are then adjusted by `lang.refine` (which may re-read the
    image with another model) and the text is cleaned with `lang.clean`.
    """
    img = _pad(img)
    for psm in PSMS:
        words = _words(img, lang.tesseract, psm)
        # Judged after cleaning: a read of pure rule debris (e.g. "]") is
        # no reading at all, so the next psm gets its chance.
        if not lang.clean(_join(words)):
            continue
        words = lang.refine(words, lambda model, psm=psm: _words(img, model, psm))
        return Reading(lang.clean(_join(words)), sum(w.confidence for w in words) / len(words))
    return NOTHING


def _read_small(content: np.ndarray, lang: Language) -> Reading:
    """Read single-line text, upscaled: tesseract often drops a lone thin
    "1" at native size. Upscaling more only when needed, since bigger isn't
    uniformly better ("11" turns into "1" at 3x on some scans)."""
    for scale in SMALL_TEXT_SCALES:
        img = cv2.resize(content, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        reading = _read(img, lang)
        if reading.text:
            return reading
    return NOTHING


def read_cell(
    gray: np.ndarray, x1: int, y1: int, x2: int, y2: int, lang: Language | str = DEFAULT_LANGUAGE
) -> Reading:
    """OCR one table cell and return its cleaned text.

    Regular text is read twice, as-is and with thickened strokes (which
    rescues faint thin-serif scans where tesseract garbles or drops letters
    but can blur bold print), and tesseract's confidence picks the winner.
    Single-line text is upscaled instead of thickened, because thickening
    merges the serifs of small glyphs ("11" -> "п"). Text that runs into
    the right rule is re-cropped closer to it (see EDGE_INSET).
    `lang` is a strategy or a code registered in `table_parser.languages`.
    """
    lang = get_language(lang)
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
    lang: Language | str = DEFAULT_LANGUAGE,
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
