"""Ukrainian with Latin: the `ukr+eng` model plus Cyrillic/Latin fix-ups.

`ukr+eng` often reads Cyrillic words as Latin look-alikes ("ШТ" -> "WT"),
so a reading with Latin letters is re-read with `ukr` alone and the two are
merged word by word (see `script` and `merge`). Cell cleanup also restores
the "№" sign and reads a lone Cyrillic "І" as the digit 1.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from table_parser.language import Language
from table_parser.models import Word
from table_parser.postprocess import LONE_ONE, clean_cell
from table_parser.ukr_eng.merge import merge
from table_parser.ukr_eng.script import has_latin, unify

# Tesseract's ukr/eng models rarely emit "№"; it comes out as one of these.
_NUMERO = re.compile(r"(?<!\w)(?:No|Ne|N°|Nº|Мо|мо|Ме|Nо)(?=\s?\d|\s+з/п)")
# A lone "1" is also read as Cyrillic "І"/"і".
_LONE_ONE = LONE_ONE | {"І", "і"}


class UkrEng(Language):
    code = "ukr+eng"
    tesseract = "ukr+eng"
    # Second opinion for words `ukr+eng` reads as Latin.
    alt = "ukr"

    def refine(self, words: list[Word], reread: Callable[[str], list[Word]]) -> list[Word]:
        if any(has_latin(w.text) for w in words):
            words = merge(words, reread(self.alt))
        return [w._replace(text=unify(w.text)) for w in words]

    def clean(self, text: str) -> str:
        return _NUMERO.sub("№", clean_cell(text, lone_one=_LONE_ONE))
