from __future__ import annotations

import os

import cv2
import numpy as np
import pytesseract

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


def ocr_cell(gray: np.ndarray, x1: int, y1: int, x2: int, y2: int, lang: str = LANG) -> str:
    crop = gray[y1 + INSET : y2 - INSET, x1 + INSET : x2 - INSET]
    if crop.size == 0:
        return ""
    text_img = _content(crop)
    if text_img is None:
        return ""
    text_img = cv2.copyMakeBorder(text_img, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=255)
    # psm 6 = uniform block of text (multi-line cells); fall back to single
    # line (7) and single char (10) for short content psm 6 tends to drop.
    for psm in (6, 7, 10):
        text = pytesseract.image_to_string(text_img, lang=lang, config=f"--psm {psm}").strip()
        if text:
            return text
    return ""
