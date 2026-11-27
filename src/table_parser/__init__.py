"""Extract ruled tables from scanned PDFs as CSV, OCR-ing them in a chosen language."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from table_parser.csv_writer import write_csvs
from table_parser.extract import extract_tables
from table_parser.language import Language
from table_parser.languages import DEFAULT_LANGUAGE, LANGUAGES, get_language
from table_parser.models import BBox, Table
from table_parser.preprocess import to_clean_gray
from table_parser.render import render_pages

__all__ = ["DEFAULT_LANGUAGE", "LANGUAGES", "BBox", "Language", "Table", "parse_pdf", "write_csvs"]


def parse_pdf(
    pdf: str | Path | bytes,
    rotations: Mapping[int, int] | None = None,
    decimal_sep: str | None = None,
    thousands_sep: str | None = None,
    language: Language | str = DEFAULT_LANGUAGE,
) -> list[Table]:
    """Return every ruled table found in `pdf`, in page order.

    `rotations` maps a 1-based page number to a clockwise rotation in degrees
    (0, 90, 180 or 270), for scans that were saved turned the wrong way.
    `language` is the OCR language: a code from `LANGUAGES` ("ukr+eng",
    "eng") or a `Language` strategy.
    Raises `ValueError` for a page outside the PDF, an unsupported angle or
    an unsupported language.
    """
    lang = get_language(language)
    tables: list[Table] = []
    for page_no, rgb in enumerate(render_pages(pdf, rotations=rotations), start=1):
        tables.extend(extract_tables(to_clean_gray(rgb), page=page_no, lang=lang, dec_sep=decimal_sep, thousands_sep=thousands_sep))
    return tables

