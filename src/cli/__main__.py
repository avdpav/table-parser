"""Command-line interface: parse the tables of one scanned PDF into CSV files.

    table-parser INPUT.pdf [-o DIR] [--rotate PAGE:DEG ...] [--lang LANG]
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import pypdfium2 as pdfium

from table_parser import DEFAULT_LANGUAGE, LANGUAGES, parse_pdf, write_csvs

DEFAULT_OUTPUT_ROOT = Path("out")


def parse_rotation(text: str) -> tuple[int, int]:
    """Parse `PAGE:DEG` into (1-based page, clockwise degrees in 0..270)."""
    page_text, sep, deg_text = text.partition(":")
    try:
        if not sep:
            raise ValueError
        page, degrees = int(page_text), int(deg_text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected PAGE:DEGREES (e.g. 2:90), got {text!r}"
        ) from None
    if page < 1:
        raise argparse.ArgumentTypeError(f"page numbers start at 1, got {page}")
    if degrees % 90:
        raise argparse.ArgumentTypeError(
            f"degrees must be a multiple of 90, got {degrees}"
        )
    return page, degrees % 360


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="table-parser",
        description="Extract ruled tables from a scanned PDF into CSV files.",
    )
    parser.add_argument("input", type=Path, help="PDF file to parse")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        metavar="DIR",
        help=f"directory for the CSV files (default: {DEFAULT_OUTPUT_ROOT}/<pdf-name>/)",
    )
    parser.add_argument(
        "--rotate",
        type=parse_rotation,
        action="append",
        default=[],
        metavar="PAGE:DEG",
        help="rotate page PAGE (1-based) clockwise by DEG degrees, a multiple "
        "of 90, before parsing; can be repeated",
    )
    parser.add_argument(
        "--decimal-separator",
        type=str,
        default=None,
        metavar="DEC_SEP",
        help="which decimal separator is used for numbers in the PDF"
    )
    parser.add_argument(
        "--thousands-separator",
        type=str,
        default=None,
        metavar="THOUSANDS_SEP",
        help="which separator is used to separate thousands in numbers in the PDF"
    )
    parser.add_argument(
        "--lang",
        choices=sorted(LANGUAGES),
        default=DEFAULT_LANGUAGE,
        help=f"language of the text in the PDF (default: {DEFAULT_LANGUAGE})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    pdf: Path = args.input
    if not pdf.is_file():
        parser.error(f"input file not found: {pdf}")

    rotations: dict[int, int] = {}
    for page, degrees in args.rotate:
        if page in rotations:
            parser.error(f"--rotate given more than once for page {page}")
        rotations[page] = degrees
    rotations = {page: deg for page, deg in rotations.items() if deg}

    out_dir: Path = args.output or DEFAULT_OUTPUT_ROOT / pdf.stem

    decimal_sep: str = args.decimal_separator
    thousands_sep: str = args.thousands_separator

    started = time.perf_counter()
    try:
        tables = parse_pdf(
                           pdf,
                           rotations=rotations,
                           decimal_sep=decimal_sep,
                           thousands_sep=thousands_sep,
                           language=args.lang,
                       )
    except ValueError as exc:
        parser.error(f"--rotate: {exc}")
    except pdfium.PdfiumError as exc:
        print(f"{parser.prog}: error: cannot read {pdf}: {exc}", file=sys.stderr)
        return 1

    written = write_csvs(tables, out_dir, stem=pdf.stem)
    print(f"{pdf.name}: {len(written)} table(s) in {time.perf_counter() - started:.1f}s")
    for table, path in zip(tables, written):
        rows, cols = table.shape
        print(f"  p{table.page} t{table.index} {rows}x{cols} -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
