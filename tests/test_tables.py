"""Generic functional tests driven by a cases manifest.

    uv run pytest --cases path/to/cases.toml

Each [[table]] case parses a PDF and compares one of its tables against an
expected CSV; each [[cell]] case OCRs a single cell image. Without --cases
these tests are skipped. See README ("Testing") for the manifest format.
"""

from __future__ import annotations

import cv2

from conftest import CellCase, TableCase
from scoring import cell_accuracy, cell_matches, load_csv, mismatches, normalize
from table_parser.ocr import ocr_cell


def _find(parsed, case: TableCase) -> list[list[str | float]]:
    for t in parsed(case.pdf, case.rotate, case.lang):
        if t.page == case.page and t.index == case.table:
            return t.rows
    raise AssertionError(f"table {case.table} on page {case.page} not found in {case.pdf.name}")


def test_table_shape(parsed, table_case: TableCase):
    expected = load_csv(table_case.expected)
    actual = _find(parsed, table_case)
    shape = lambda rows: (len(rows), len(rows[0]) if rows else 0)  # noqa: E731
    assert shape(actual) == shape(expected)


def test_table_accuracy(parsed, table_case: TableCase):
    expected = load_csv(table_case.expected)
    actual = _find(parsed, table_case)
    score = cell_accuracy(actual, expected)
    report = "\n".join(f"  r{r}c{c}: got {a!r}, want {e!r}" for r, c, a, e in mismatches(actual, expected))
    assert score >= table_case.min_accuracy, (
        f"cell accuracy {score:.1%} < {table_case.min_accuracy:.1%}, mismatching cells:\n{report}"
    )


def test_cell_ocr(cell_case: CellCase):
    img = cv2.imread(str(cell_case.image), cv2.IMREAD_GRAYSCALE)
    assert img is not None, f"cannot read image {cell_case.image}"
    h, w = img.shape
    got = ocr_cell(img, 0, 0, w, h, lang=cell_case.lang)
    want = cell_case.expected
    if isinstance(got, float):
        assert cell_matches(got, want), f"got {got!r}, want {want!r}"
    elif cell_case.match == "exact":
        assert got == want
    elif cell_case.match == "contains":
        assert want in got
    else:
        assert normalize(got) == normalize(want), f"got {got!r}, want {want!r}"
