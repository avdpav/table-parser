"""Registry of the supported OCR languages."""

from __future__ import annotations

from table_parser.eng import Eng
from table_parser.language import Language
from table_parser.ukr_eng import UkrEng

LANGUAGES: dict[str, Language] = {lang.code: lang for lang in (UkrEng(), Eng())}
DEFAULT_LANGUAGE = UkrEng.code


def get_language(lang: Language | str) -> Language:
    """Return the strategy registered as `lang` (a strategy is returned as is).

    Raises `ValueError` for a language that isn't supported.
    """
    if isinstance(lang, Language):
        return lang
    try:
        return LANGUAGES[lang]
    except KeyError:
        supported = ", ".join(sorted(LANGUAGES))
        raise ValueError(f"unsupported language {lang!r} (supported: {supported})") from None
