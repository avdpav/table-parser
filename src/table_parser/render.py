from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium

DPI = 300
ROTATIONS = (0, 90, 180, 270)


def render_pages(
    pdf: str | Path | bytes,
    dpi: int = DPI,
    rotations: Mapping[int, int] | None = None,
) -> Iterator[np.ndarray]:
    """Yield each page of `pdf` as an RGB uint8 array rendered at `dpi`.

    `rotations` maps a 1-based page number to a clockwise rotation in degrees
    (0, 90, 180 or 270) applied to that page before it is rendered.
    """
    rotations = dict(rotations or {})
    doc = pdfium.PdfDocument(pdf)
    try:
        _check_rotations(rotations, len(doc))
        for page_no, page in enumerate(doc, start=1):
            bitmap = page.render(
                scale=_scale_for(page, dpi),
                rotation=rotations.get(page_no, 0),
                rev_byteorder=True,
            )
            yield bitmap.to_numpy()[:, :, :3].copy()
    finally:
        doc.close()


def _check_rotations(rotations: Mapping[int, int], page_count: int) -> None:
    for page_no, degrees in rotations.items():
        if not 1 <= page_no <= page_count:
            raise ValueError(f"cannot rotate page {page_no}, PDF has {page_count} page(s)")
        if degrees not in ROTATIONS:
            raise ValueError(f"page {page_no}: rotation must be one of {ROTATIONS}, got {degrees}")


def _scale_for(page: pdfium.PdfPage, dpi: int) -> float:
    # Scanned PDFs often embed a 300 dpi image on a page sized 1pt == 1px.
    # Render so that the long side matches A4 at `dpi`, capped to the native
    # scale for oversized "pixel" pages, so we never upsample a scan.
    # Rotation does not change the long side, so the scale is the same.
    width_pt, height_pt = page.get_size()
    a4_long_px = 11.69 * dpi
    return min(a4_long_px / max(width_pt, height_pt), dpi / 72)
