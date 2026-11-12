from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from img2table.document import Image

from table_parser.models import BBox, Table
from table_parser.ocr import ocr_cell
from table_parser.postprocess import clean_cell

# Tesseract runs as a subprocess per cell, so threads parallelise fine.
OCR_WORKERS = 8


def extract_tables(gray: np.ndarray, page: int, workers: int = OCR_WORKERS) -> list[Table]:
    """Detect ruled tables on a grayscale page and OCR every cell.

    img2table finds the grid (after deskewing the page). The text is then
    read per cell from the deskewed image, which gives much cleaner results
    than page-level OCR mapped onto cells.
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
                [(c.bbox.x1, c.bbox.y1, c.bbox.x2, c.bbox.y2) for c in row]
                for row in found_table.content.values()
            ]
            unique = list(dict.fromkeys(box for row in grid for box in row))
            texts = dict(zip(unique, pool.map(lambda b: clean_cell(ocr_cell(deskewed, *b)), unique)))

            rows: list[list[str]] = []
            seen: set[tuple[int, int, int, int]] = set()
            for row in grid:
                out: list[str] = []
                for box in row:
                    # A merged cell repeats across the slots it spans; keep
                    # its value only in the first (top-left) one.
                    out.append("" if box in seen else texts[box])
                    seen.add(box)
                rows.append(out)

            b = found_table.bbox
            tables.append(Table(page=page, index=index, rows=rows, bbox=BBox(b.x1, b.y1, b.x2, b.y2)))
    return tables
