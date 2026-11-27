"""Extract ruled tables from scanned PDFs (Ukrainian + Latin text) as CSV."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from table_parser.csv_writer import write_csvs
from table_parser.extract import extract_tables
from table_parser.models import BBox, Table
from table_parser.preprocess import to_clean_gray
from table_parser.render import render_pages

__all__ = ["BBox", "Table", "parse_pdf", "write_csvs"]


def parse_pdf(
    pdf: str | Path | bytes,
    rotations: Mapping[int, int] | None = None,
    decimal_sep: str | None = None,
    thousands_sep: str | None = None,
) -> list[Table]:
    """Return every ruled table found in `pdf`, in page order.

    `rotations` maps a 1-based page number to a clockwise rotation in degrees
    (0, 90, 180 or 270), for scans that were saved turned the wrong way.
    Raises `ValueError` for a page outside the PDF or an unsupported angle.
    """
    tables: list[Table] = []
    for page_no, rgb in enumerate(render_pages(pdf, rotations=rotations), start=1):
        tables.extend(extract_tables(to_clean_gray(rgb), page=page_no, dec_sep=decimal_sep, thousands_sep=thousands_sep))
    return tables

