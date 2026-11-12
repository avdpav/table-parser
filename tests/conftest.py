from __future__ import annotations

from pathlib import Path

import pytest

from table_parser import Table, parse_pdf

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"

_cache: dict[Path, list[Table]] = {}


@pytest.fixture(scope="session")
def parsed():
    """Parse a sample PDF once per test session."""

    def get(pdf: Path) -> list[Table]:
        if pdf not in _cache:
            _cache[pdf] = parse_pdf(pdf)
        return _cache[pdf]

    return get
