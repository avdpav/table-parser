"""Page rotation in render_pages, on a small PDF built in memory."""

from __future__ import annotations

import io

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
import pytest

from table_parser.render import render_pages

WIDTH_PT, HEIGHT_PT, MARK_PT = 200, 300, 50


def _portrait_pdf_with_top_left_mark(pages: int = 1) -> bytes:
    """A portrait PDF whose pages have a black square in the top-left corner."""
    doc = pdfium.PdfDocument.new()
    for _ in range(pages):
        page = doc.new_page(WIDTH_PT, HEIGHT_PT)
        # PDF coordinates start at the bottom-left corner.
        rect = pdfium_c.FPDFPageObj_CreateNewRect(0, HEIGHT_PT - MARK_PT, MARK_PT, MARK_PT)
        pdfium_c.FPDFPageObj_SetFillColor(rect, 0, 0, 0, 255)
        pdfium_c.FPDFPath_SetDrawMode(rect, pdfium_c.FPDF_FILLMODE_ALTERNATE, False)
        pdfium_c.FPDFPage_InsertObject(page.raw, rect)
        page.gen_content()
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _render_first(rotations=None):
    return next(render_pages(_portrait_pdf_with_top_left_mark(), dpi=72, rotations=rotations))


def _dark(pixel) -> bool:
    return int(pixel.max()) < 128


def test_no_rotation_keeps_portrait():
    img = _render_first()
    assert img.shape[0] > img.shape[1]
    assert _dark(img[5, 5])


@pytest.mark.parametrize(
    ("degrees", "dark_corner"),
    [(90, "top_right"), (180, "bottom_right"), (270, "bottom_left")],
)
def test_rotation_is_clockwise(degrees, dark_corner):
    img = _render_first({1: degrees})
    if degrees in (90, 270):
        assert img.shape[1] > img.shape[0]
    else:
        assert img.shape[0] > img.shape[1]
    corners = {
        "top_left": img[5, 5],
        "top_right": img[5, -5],
        "bottom_left": img[-5, 5],
        "bottom_right": img[-5, -5],
    }
    assert [name for name, px in corners.items() if _dark(px)] == [dark_corner]


def test_rotation_applies_only_to_its_page():
    pdf = _portrait_pdf_with_top_left_mark(pages=2)
    first, second = render_pages(pdf, dpi=72, rotations={2: 90})
    assert first.shape[0] > first.shape[1]
    assert second.shape[1] > second.shape[0]


@pytest.mark.parametrize("rotations", [{2: 90}, {0: 90}, {1: 45}])
def test_invalid_rotations_raise(rotations):
    with pytest.raises(ValueError):
        _render_first(rotations)
