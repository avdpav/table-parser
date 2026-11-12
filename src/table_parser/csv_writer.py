from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

from table_parser.models import Table


def table_filename(stem: str, table: Table) -> str:
    return f"{stem}_p{table.page}_t{table.index}.csv"


def write_csvs(tables: Iterable[Table], out_dir: str | Path, stem: str = "table") -> list[Path]:
    """Write each table to `<out_dir>/<stem>_p<page>_t<index>.csv`.

    Files are UTF-8 with a BOM so Excel opens Cyrillic text correctly.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for table in tables:
        path = out / table_filename(stem, table)
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            csv.writer(fh).writerows(table.rows)
        written.append(path)
    return written
