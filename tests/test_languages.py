"""Language strategies and their registry (no OCR involved)."""

import pytest

from table_parser.eng import Eng
from table_parser.languages import DEFAULT_LANGUAGE, LANGUAGES, get_language
from table_parser.models import Word
from table_parser.ukr_eng import UkrEng


def word(text: str, conf: float = 90, x: int = 0) -> Word:
    return Word(text, conf, (x, 0, 40, 20), (1, 1, 1))


def test_registry():
    assert set(LANGUAGES) == {"eng", "ukr+eng"}
    assert DEFAULT_LANGUAGE == "ukr+eng"
    assert isinstance(get_language("eng"), Eng)
    assert isinstance(get_language("ukr+eng"), UkrEng)
    lang = Eng()
    assert get_language(lang) is lang


def test_unknown_language():
    with pytest.raises(ValueError, match="unsupported language 'fr'.*eng, ukr\\+eng"):
        get_language("fr")


def test_eng_refine_is_a_no_op():
    def reread(model):
        raise AssertionError("eng must not re-read")

    words = [word("WT"), word("PEMIHb", x=50)]
    assert Eng().refine(words, reread) == words


def test_ukr_eng_rereads_latin_with_ukr():
    models = []

    def reread(model):
        models.append(model)
        return [word("ШТ", 76)]

    assert [w.text for w in UkrEng().refine([word("WT", 88)], reread)] == ["ШТ"]
    assert models == ["ukr"]


def test_ukr_eng_skips_reread_without_latin_and_unifies():
    def reread(model):
        raise AssertionError("no Latin letters, no re-read")

    # Latin "M" is a look-alike, written in the word's (Cyrillic) alphabet.
    assert [w.text for w in UkrEng().refine([word("МВД")], reread)] == ["МВД"]
    assert [w.text for w in UkrEng().refine([word("1 800,00")], reread)] == ["1 800,00"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("No18804 від\n20.09.26", "№18804 від 20.09.26"),
        ("Ne з/п", "№ з/п"),
        ("І", "1"),
        ("і", "1"),
        ("I", "1"),
        ("Кіль-\nкість", "Кількість"),
    ],
)
def test_ukr_eng_clean(raw, expected):
    assert UkrEng().clean(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("No 5", "No 5"),  # plain English, no "№" rewriting
        ("No18804", "No18804"),
        ("І", "І"),  # Cyrillic І is no digit in English
        ("I", "1"),
        ("|", "1"),
        ("Quan-\ntity", "Quantity"),
    ],
)
def test_eng_clean(raw, expected):
    assert Eng().clean(raw) == expected
