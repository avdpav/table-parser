"""Stage 1 CLI: parse every PDF in samples/ into out/<pdf-stem>/*.csv.

Input and output locations are hardcoded on purpose (see STAGES.md);
argument parsing arrives in Stage 2.
"""

from __future__ import annotations

import time
from pathlib import Path

from table_parser import parse_pdf, write_csvs

INPUT_DIR = Path("samples")
OUTPUT_DIR = Path("out")


def main() -> None:
    pdfs = sorted(INPUT_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"no PDFs found in {INPUT_DIR.resolve()}")
    for pdf in pdfs:
        started = time.perf_counter()
        tables = parse_pdf(pdf)
        written = write_csvs(tables, OUTPUT_DIR / pdf.stem, stem=pdf.stem)
        print(f"{pdf.name}: {len(written)} table(s) in {time.perf_counter() - started:.1f}s")
        for table, path in zip(tables, written):
            rows, cols = table.shape
            print(f"  p{table.page} t{table.index} {rows}x{cols} -> {path}")


if __name__ == "__main__":
    main()
