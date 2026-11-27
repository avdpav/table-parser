"""Language strategies: what is OCR-language specific in reading a cell.

A `Language` names the tesseract model a cell is read with and may adjust
the result: `refine` post-processes the recognised words (e.g. re-reading
them with another model), `clean` tidies up the cell text. The defaults do
nothing language specific, so a new language only needs to override what it
has to. Strategies are registered in `table_parser.languages`.
"""

from __future__ import annotations

from abc import ABC
from collections.abc import Callable
from typing import ClassVar

from table_parser.models import Word
from table_parser.postprocess import clean_cell


class Language(ABC):
    code: ClassVar[str]  # public name: the CLI/API value, e.g. "ukr+eng"
    tesseract: ClassVar[str]  # tesseract `-l` value, e.g. "ukr+eng"

    def refine(self, words: list[Word], reread: Callable[[str], list[Word]]) -> list[Word]:
        """Adjust the words of a successful read.

        `reread(model)` reads the same image again (same page segmentation)
        with another tesseract model. The default keeps `words` as they are.
        """
        return words

    def clean(self, text: str) -> str:
        """Tidy up a cell's text; the default applies only generic cleanup."""
        return clean_cell(text)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.code!r})"
