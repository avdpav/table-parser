from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from table_parser import DEFAULT_LANGUAGE, LANGUAGES, Table, parse_pdf

MATCH_MODES = ("exact", "normalized", "contains")


@dataclass(frozen=True)
class TableCase:
    """A PDF table to parse and compare against an expected CSV."""

    pdf: Path
    expected: Path
    page: int
    table: int
    min_accuracy: float = 1.0
    rotate: dict[int, int] = field(default_factory=dict)
    lang: str = DEFAULT_LANGUAGE


@dataclass(frozen=True)
class CellCase:
    """A single cell image to OCR and compare against an expected text."""

    image: Path
    expected: str | float
    match: str = "normalized"
    lang: str = DEFAULT_LANGUAGE


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--cases",
        metavar="PATH",
        type=Path,
        help="TOML manifest of [[table]] and [[cell]] cases for tests/test_tables.py (see README)",
    )


def _lang(entry: dict, name: str) -> str:
    lang = entry.get("lang", DEFAULT_LANGUAGE)
    if lang not in LANGUAGES:
        raise pytest.UsageError(f"{name}: lang must be one of {', '.join(sorted(LANGUAGES))}")
    return lang


def _table_case(entry: dict, base: Path) -> TableCase:
    expected = base / entry["expected"]
    page, table = entry.get("page"), entry.get("table")
    if page is None or table is None:
        m = re.search(r"_p(\d+)_t(\d+)$", expected.stem)
        if not m:
            raise pytest.UsageError(f"{expected.name}: give page/table or name the CSV *_p<N>_t<M>.csv")
        page = int(m[1]) if page is None else page
        table = int(m[2]) if table is None else table
    return TableCase(
        pdf=base / entry["pdf"],
        expected=expected,
        page=int(page),
        table=int(table),
        min_accuracy=float(entry.get("min_accuracy", 1.0)),
        rotate={int(p): int(d) % 360 for p, d in entry.get("rotate", {}).items()},
        lang=_lang(entry, expected.name),
    )


def _cell_case(entry: dict, base: Path) -> CellCase:
    match = entry.get("match", "normalized")
    if match not in MATCH_MODES:
        raise pytest.UsageError(f"{entry['image']}: match must be one of {', '.join(MATCH_MODES)}")
    return CellCase(
        image=base / entry["image"], expected=entry["expected"], match=match, lang=_lang(entry, entry["image"])
    )


def _load_cases(config: pytest.Config) -> tuple[list[TableCase], list[CellCase]]:
    if not hasattr(config, "_cases"):
        path = config.getoption("cases")
        tables: list[TableCase] = []
        cells: list[CellCase] = []
        if path is not None:
            if not path.is_file():
                raise pytest.UsageError(f"--cases: no such file {path}")
            with path.open("rb") as fh:
                manifest = tomllib.load(fh)
            base = path.resolve().parent
            tables = [_table_case(e, base) for e in manifest.get("table", [])]
            cells = [_cell_case(e, base) for e in manifest.get("cell", [])]
        config._cases = (tables, cells)  # type: ignore[attr-defined]
    return config._cases  # type: ignore[attr-defined]


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    tables, cells = _load_cases(metafunc.config)
    no_cases = pytest.param(None, marks=pytest.mark.skip(reason="no cases: pass --cases PATH"), id="no-cases")
    if "table_case" in metafunc.fixturenames:
        params = [pytest.param(c, id=c.expected.stem) for c in tables]
        metafunc.parametrize("table_case", params or [no_cases])
    if "cell_case" in metafunc.fixturenames:
        params = [pytest.param(c, id=c.image.stem) for c in cells]
        metafunc.parametrize("cell_case", params or [no_cases])


_cache: dict[tuple[Path, tuple[tuple[int, int], ...], str], list[Table]] = {}


@pytest.fixture(scope="session")
def parsed():
    """Parse a PDF once per test session (per set of rotations and language)."""

    def get(pdf: Path, rotations: dict[int, int] | None = None, lang: str = DEFAULT_LANGUAGE) -> list[Table]:
        key = (pdf, tuple(sorted((rotations or {}).items())), lang)
        if key not in _cache:
            _cache[key] = parse_pdf(pdf, rotations=rotations or None, language=lang)
        return _cache[key]

    return get
