from __future__ import annotations

import os
from typing import NamedTuple

import cv2
import numpy as np
import pytesseract

from table_parser.postprocess import clean_cell

# We parallelise across cells ourselves; letting every tesseract process
# also spin up OpenMP threads oversubscribes the CPU (~20x slower).
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

LANG = "ukr+eng"
# Pixels cut from each side of a cell so table rules don't leak into OCR.
INSET = 6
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


def _content(crop: np.ndarray) -> np.ndarray | None:
    """Return `crop` trimmed to its text, or None if it holds no text.

    Rule remnants are components that touch the crop border and are either
    thin slivers or span most of the crop; they're whitened. Everything else
    keeps its original gray levels: thin serif glyphs need their soft edges.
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
    rule_px = rule[labels]
    text = ink.astype(bool) & ~rule_px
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


def _read(img: np.ndarray, lang: str) -> Reading:
    """OCR a trimmed text image; the text is cleaned with `clean_cell`."""
    img = _pad(img)
    for psm in PSMS:
        data = pytesseract.image_to_data(
            img, lang=lang, config=f"--psm {psm}", output_type=pytesseract.Output.DICT
        )
        lines: dict[tuple[int, int, int], list[str]] = {}
        confs: list[float] = []
        for block, par, line, word, conf in zip(
            data["block_num"], data["par_num"], data["line_num"], data["text"], data["conf"]
        ):
            word = word.strip()
            if not word:
                continue
            lines.setdefault((block, par, line), []).append(word)
            confs.append(float(conf))
        text = clean_cell("\n".join(" ".join(words) for words in lines.values()))
        # Judged after cleaning: a read of pure rule debris (e.g. "]") is
        # no reading at all, so the next psm gets its chance.
        if text:
            return Reading(text, sum(confs) / len(confs))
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
    merges the serifs of small glyphs ("11" -> "п").
    """
    crop = gray[y1 + INSET : y2 - INSET, x1 + INSET : x2 - INSET]
    if crop.size == 0:
        return NOTHING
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


def ocr_cell(gray: np.ndarray, x1: int, y1: int, x2: int, y2: int, lang: str = LANG) -> str:
    return read_cell(gray, x1, y1, x2, y2, lang).text
