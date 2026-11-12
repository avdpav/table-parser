from __future__ import annotations

import cv2
import numpy as np

# How much bluer than red a pixel must be to count as stamp/pen ink.
BLUE_INK_DELTA = 60


def to_clean_gray(rgb: np.ndarray) -> np.ndarray:
    """Grayscale the page and whiten blue ink (stamps, signatures).

    Printed text and table rules are black, so dropping blue strokes removes
    most of the clutter that crosses grids without touching the content.
    """
    r = rgb[:, :, 0].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray[(b - r) > BLUE_INK_DELTA] = 255
    return gray
