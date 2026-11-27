from __future__ import annotations
import img2table

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from img2table.document import Image
from img2table.tables.extraction import BBox as Img2TableBBox

from table_parser.language import Language
from table_parser.models import BBox, Table
from table_parser.ocr import ocr_cell

# Tesseract runs as a subprocess per cell, so threads parallelise fine.
OCR_WORKERS = 8


def extract_tables(
    gray: np.ndarray,
    page: int,
    lang: Language,
    workers: int = OCR_WORKERS,
    dec_sep: str | None = None,
    thousands_sep: str | None = None,
) -> list[Table]:
    """Detect ruled tables on a grayscale page and OCR every cell.

    img2table finds the grid (after deskewing the page). The text is then
    read per cell from the deskewed image, which gives much cleaner results
    than page-level OCR mapped onto cells, using the `lang` strategy.
    """
    ok, encoded = cv2.imencode(".png", gray)
    if not ok:
        raise RuntimeError(f"could not encode page {page}")
    doc = Image(encoded.tobytes(), detect_rotation=True)
    found = doc.extract_tables(ocr=None, implicit_rows=False, borderless_tables=False)
    if not found:
        return []
    deskewed = cv2.cvtColor(doc.images[0], cv2.COLOR_RGB2GRAY)

    tables: list[Table] = []
    with ThreadPoolExecutor(workers) as pool:
        for index, found_table in enumerate(found, start=1):
            grid = [
                [_to_bbox(c.bbox) for c in row]
                for row in found_table.content.values()
            ]
            unique = list(dict.fromkeys(box for row in grid for box in row))
            texts = dict(
                zip(unique, pool.map(lambda b: ocr_cell(deskewed, b.x1, b.y1, b.x2, b.y2, lang=lang, dec_sep=dec_sep, thousands_sep=thousands_sep), unique))
            )

            rows: list[list[str | float]] = []
            seen: set[BBox] = set()
            for row in grid:
                out: list[str | float] = []
                for box in row:
                    # A merged cell repeats across the slots it spans; keep
                    # its value only in the first (top-left) one.
                    out.append("" if box in seen else texts[box])
                    seen.add(box)
                rows.append(out)

            tables.append(Table(page=page, index=index, rows=rows, bbox=_to_bbox(found_table.bbox)))
    return tables


def _to_bbox(b: Img2TableBBox) -> BBox:
    """Convert an img2table bbox into our own frozen (hashable) BBox."""
    return BBox(b.x1, b.y1, b.x2, b.y2)
