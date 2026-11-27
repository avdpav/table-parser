"""Argument handling of the command-line utility (parsing itself is stubbed)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pytest

import cli.__main__ as cli
from table_parser import Table


@pytest.mark.parametrize(
    ("text", "expected"),
    [("2:90", (2, 90)), ("1:-90", (1, 270)), ("3:360", (3, 0)), ("1:450", (1, 90))],
)
def test_parse_rotation(text, expected):
    assert cli.parse_rotation(text) == expected


@pytest.mark.parametrize("text", ["0:90", "-1:90", "1:45", "x", "1:", ":90", "1:90:1", "a:b"])
def test_parse_rotation_rejects(text):
    with pytest.raises(argparse.ArgumentTypeError):
        cli.parse_rotation(text)


@pytest.fixture
def stub_parse(monkeypatch):
    calls: list[dict] = []

    def fake_parse_pdf(pdf, rotations=None, decimal_sep=None, thousands_sep=None, language=None):
        calls.append({
            "pdf": Path(pdf),
            "rotations": rotations,
            "decimal_sep": decimal_sep,
            "thousands_sep": thousands_sep,
            "language": language,
        })
        return [Table(page=1, index=1, rows=[["a", "b"], ["1", "2"]])]

    monkeypatch.setattr(cli, "parse_pdf", fake_parse_pdf)
    return calls


@pytest.fixture
def pdf(tmp_path) -> Path:
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.4 stub")
    return path


def test_default_output_dir(stub_parse, pdf, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main([str(pdf)]) == 0
    out = tmp_path / "out" / "doc" / "doc_p1_t1.csv"
    with out.open(encoding="utf-8-sig", newline="") as fh:
        assert list(csv.reader(fh)) == [["a", "b"], ["1", "2"]]
    assert stub_parse == [
        {"pdf": pdf, "rotations": {}, "decimal_sep": None, "thousands_sep": None, "language": "ukr+eng"}
    ]


def test_separator_options(stub_parse, pdf, tmp_path):
    argv = [str(pdf), "-o", str(tmp_path), "--decimal-separator", ",", "--thousands-separator", " "]
    assert cli.main(argv) == 0
    assert stub_parse[0]["decimal_sep"] == ","
    assert stub_parse[0]["thousands_sep"] == " "


def test_lang_option(stub_parse, pdf, tmp_path):
    assert cli.main([str(pdf), "-o", str(tmp_path), "--lang", "eng"]) == 0
    assert stub_parse[0]["language"] == "eng"


def test_unknown_lang_is_an_error(stub_parse, pdf, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([str(pdf), "--lang", "fr"])
    assert exc.value.code == 2
    assert "invalid choice: 'fr'" in capsys.readouterr().err
    assert stub_parse == []


def test_output_option_and_rotations(stub_parse, pdf, tmp_path):
    out_dir = tmp_path / "custom" / "dir"
    argv = [str(pdf), "-o", str(out_dir), "--rotate=2:90", "--rotate", "1:-90", "--rotate=3:0"]
    assert cli.main(argv) == 0
    assert (out_dir / "doc_p1_t1.csv").is_file()
    assert stub_parse[0]["rotations"] == {2: 90, 1: 270}


def test_duplicate_rotation_page_is_an_error(stub_parse, pdf):
    with pytest.raises(SystemExit) as exc:
        cli.main([str(pdf), "--rotate=1:90", "--rotate=1:180"])
    assert exc.value.code == 2
    assert stub_parse == []


def test_missing_input_is_an_error(stub_parse, tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.main([str(tmp_path / "missing.pdf")])
    assert exc.value.code == 2


def test_bad_rotation_value_is_an_error(stub_parse, pdf):
    with pytest.raises(SystemExit) as exc:
        cli.main([str(pdf), "--rotate=1:45"])
    assert exc.value.code == 2


def test_rotation_page_out_of_range_is_an_error(pdf, monkeypatch, capsys):
    def fake_parse_pdf(pdf, rotations=None, **kwargs):
        raise ValueError("cannot rotate page 7, PDF has 3 page(s)")

    monkeypatch.setattr(cli, "parse_pdf", fake_parse_pdf)
    with pytest.raises(SystemExit) as exc:
        cli.main([str(pdf), "--rotate=7:90"])
    assert exc.value.code == 2
    assert "cannot rotate page 7" in capsys.readouterr().err


def test_unreadable_pdf_exits_1(pdf, capsys):
    assert cli.main([str(pdf)]) == 1
    assert "cannot read" in capsys.readouterr().err
