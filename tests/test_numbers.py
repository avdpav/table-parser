"""Numeric cell parsing with configurable decimal/thousands separators.

OCR itself is stubbed out: these tests pin down how `ocr_cell` turns the text
tesseract read into a number, independently of any scan.
"""

from __future__ import annotations

import numpy as np
import pytest

from table_parser import ocr
from table_parser.ocr import Reading, ocr_cell


@pytest.fixture
def read_as(monkeypatch):
    """Make `read_cell` return the given text instead of running tesseract."""

    def stub(text: str) -> None:
        monkeypatch.setattr(ocr, "read_cell", lambda *args, **kwargs: Reading(text, 90.0))

    return stub


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("3 058,00", 3058.0),
        ("1 234 567,89", 1234567.89),
        ("696,00", 696.0),
        ("0,5", 0.5),
    ],
)
def test_comma_decimal_space_thousands(read_as, text: str, expected: float):
    read_as(text)
    got = ocr_cell(np.zeros((10, 10), np.uint8), 0, 0, 10, 10, dec_sep=",", thousands_sep=" ")
    assert isinstance(got, float)
    assert got == pytest.approx(expected)
