"""English: plain tesseract `eng` reading with only generic cleanup."""

from __future__ import annotations

from table_parser.language import Language


class Eng(Language):
    code = "eng"
    tesseract = "eng"
