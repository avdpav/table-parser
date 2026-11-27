from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple


@dataclass(frozen=True)
class BBox:
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass
class Table:
    """A table extracted from one PDF page.

    `rows` is a rectangular grid of cell strings. A merged cell's value is
    stored in its top-left position; the other positions it spans are "".
    """

    page: int  # 1-based page number
    index: int  # 1-based index of the table on its page
    rows: list[list[str | float]]
    bbox: BBox | None = field(default=None, compare=False)

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.rows), (len(self.rows[0]) if self.rows else 0)


class Word(NamedTuple):
    """One word of a tesseract reading."""

    text: str
    confidence: float
    box: tuple[int, int, int, int]  # left, top, width, height
    line: tuple[int, int, int]  # tesseract block, paragraph, line
