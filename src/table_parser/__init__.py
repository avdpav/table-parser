"""Extract ruled tables from scanned PDFs (Ukrainian + Latin text) as CSV."""

from __future__ import annotations

from pathlib import Path

from table_parser.csv_writer import write_csvs
from table_parser.extract import extract_tables
from table_parser.models import BBox, Table
from table_parser.preprocess import to_clean_gray
from table_parser.render import render_pages

__all__ = ["BBox", "Table", "parse_pdf", "write_csvs"]


def parse_pdf(pdf: str | Path | bytes) -> list[Table]:
    """Return every ruled table found in `pdf`, in page order."""
    tables: list[Table] = []
    for page_no, rgb in enumerate(render_pages(pdf), start=1):
        tables.extend(extract_tables(to_clean_gray(rgb), page=page_no))
    return tables

