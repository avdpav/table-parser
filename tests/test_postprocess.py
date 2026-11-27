import pytest

from table_parser.postprocess import clean_cell


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("|5320-5206010\nСКЛО", "5320-5206010 СКЛО"),
        ("3 058,00)", "3 058,00"),
        ("696,00}", "696,00"),
        ("ПРИВОД ВЕНТИЛЯТОРА\n(3-х руч. 6 отв.)", "ПРИВОД ВЕНТИЛЯТОРА (3-х руч. 6 отв.)"),
        ("(місце складання)", "(місце складання)"),
        ("Кіль-\nкість", "Кількість"),
        ("5320-\n3502121", "5320-3502121"),
        ("ТОВ-\nКИЇВ", "ТОВ- КИЇВ"),  # no join before uppercase
        ("No18804 від\n20.09.26", "No18804 від 20.09.26"),  # "№" is ukr+eng only
        ("ВИДА ЗАВОДСЬКЕ В ЗБ.", "ВИДА ЗАВОДСЬКЕ В ЗБ."),
        ("І", "І"),  # Cyrillic "І" as "1" is ukr+eng only
        ("I", "1"),
        ("|", "1"),  # not stripped as rule debris first
        ("", ""),
    ],
)
def test_clean_cell(raw, expected):
    assert clean_cell(raw) == expected
