"""Word-level Cyrillic/Latin disambiguation (no OCR involved)."""

import pytest

from table_parser.ukr_eng.script import case_class, cell_case, is_lookalike, is_valid, prefer_alt, script_of, unify


@pytest.mark.parametrize(
    ("word", "script"),
    [("ШТ", "cyr"), ("WT", "lat"), ("MB]", None), ("ТК1515831", None), ("PEMIHb", "lat"),
     ("ЕЛЕМЕNТ", "mixed"), ("ЕLЕМЕНТ", "lat"), ("5320-3502121", None)],
)
def test_script_of(word, script):
    assert script_of(word) == script


@pytest.mark.parametrize(
    ("word", "case"),
    [("ШТ", "upper"), ("гл/238", "lower"), ("Кількість", "title"), ("PEMIHb", "mixed"),
     ("мВд", "mixed"), ("1 800,00", None)],
)
def test_case_class(word, case):
    assert case_class(word) == case


@pytest.mark.parametrize(
    ("word", "valid"),
    [("ШТ", True), ("WT", True), ("PEMIHb", False), ("мВд", False), ("ЕЛЕМЕNТ", False), ("238НБ-1307170", True)],
)
def test_is_valid(word, valid):
    assert is_valid(word) is valid


@pytest.mark.parametrize(
    ("word", "unified"),
    [
        ("MВД", "МВД"),  # Latin M among Cyrillic letters
        ("DВ", "DB"),  # Cyrillic В among Latin letters
        ("TK1515831", "TK1515831"),  # only look-alikes: left alone
        ("ЕЛЕМЕNТ", "ЕЛЕМЕNТ"),  # genuinely mixed: left alone
    ],
)
def test_unify(word, unified):
    assert unify(word) == unified


@pytest.mark.parametrize(
    ("a", "b", "lookalike"),
    [("WT", "ШТ", True), ("MB]", "МВД", True), ("Ne", "м", False), ("H1664/2", "НІ664/2", False),
     ("B3", "83", False)],
)
def test_is_lookalike(a, b, lookalike):
    assert is_lookalike(a, b) is lookalike


def test_cell_case_ignores_short_words():
    assert cell_case(["ЦВИІУН", "57к1006", "M113"]) == "upper"
    assert cell_case(["з", "3"]) is None


# (ukr+eng word, conf, ukr word, conf, case of the rest of the cell, take ukr?)
# Confidences are tesseract's, measured on the sample scans.
@pytest.mark.parametrize(
    ("primary", "p_conf", "alt", "a_conf", "context", "take_alt"),
    [
        ("WT", 88, "ШТ", 76, None, True),  # trusted ukr beats a more confident misread
        ("PEMIHb", 90, "РЕМІНЬ", 91, "upper", True),  # mixed case is no word
        ("DD", 96, "рр", 91, "upper", False),  # case agrees with the cell
        ("M113", 90, "МІІЗ", 45, "upper", False),  # untrusted ukr loses on confidence
        ("MB]", 12, "МВД", 27, None, True),  # untrusted, but still more confident
        ("TK1515831", 90, "ТК1515831", 82, "upper", False),  # same glyphs either way
        ("Ne", 89, "м", 61, "lower", False),  # not a look-alike ("№" sign)
    ],
)
def test_prefer_alt(primary, p_conf, alt, a_conf, context, take_alt):
    assert prefer_alt(primary, p_conf, alt, a_conf, context) is take_alt
