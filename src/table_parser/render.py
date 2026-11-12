from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium

DPI = 300


def render_pages(pdf: str | Path | bytes, dpi: int = DPI) -> Iterator[np.ndarray]:
    """Yield each page of `pdf` as an RGB uint8 array rendered at `dpi`."""
    doc = pdfium.PdfDocument(pdf)
    try:
        for page in doc:
            bitmap = page.render(scale=_scale_for(page, dpi), rev_byteorder=True)
            yield bitmap.to_numpy()[:, :, :3].copy()
    finally:
        doc.close()


def _scale_for(page: pdfium.PdfPage, dpi: int) -> float:
    # Scanned PDFs often embed a 300 dpi image on a page sized 1pt == 1px.
    # Render so that the long side matches A4 at `dpi`, capped to the native
    # scale for oversized "pixel" pages, so we never upsample a scan.
    width_pt, height_pt = page.get_size()
    a4_long_px = 11.69 * dpi
    return min(a4_long_px / max(width_pt, height_pt), dpi / 72)
