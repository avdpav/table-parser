## About
At tool to parse tables from scanned PDFs in multiple languages using OCR.

Supported languages: `ukr+eng` (Ukrainian with Latin text, the default) and `eng`.

## Usage
```
uv run table-parser path/to/file.pdf [-o DIR] [--rotate PAGE:DEG ...] [--lang LANG]
```

- `-o/--output DIR` - where to write the CSVs (default: `out/<pdf-name>/`),
  one file per table, named `<pdf-name>_p<page>_t<index>.csv`
- `--rotate PAGE:DEG` - rotate a badly scanned page clockwise before parsing;
  `DEG` is a multiple of 90, pages start at 1, can be repeated
- `--decimal-separator SEP` / `--thousands-separator SEP` - parse numeric cells
  as numbers using these separators
- `--lang {eng,ukr+eng}` - language of the text (default: `ukr+eng`). `ukr+eng`
  fixes Cyrillic words misread as Latin look-alikes; `eng` is plain tesseract
  `eng` with no Ukrainian-specific handling

```
uv run table-parser scan.pdf -o out/ --rotate=2:90 --rotate=3:180
```

## Structure
```
├── samples/
├── src
│   ├── cli/
│   ├── http/
│   └── table_parser/
```

`samples` - private example PDFs for functional tests (gitignored, see Testing)

`src/cli/` - a thin layer to be able to call the library from
a command line.

`src/http/` - a thin API layer to handle requests and pass
them down to `src/table_parser`

`src/table_parser/` - the main library containing actual logic
for parsing PDFs; language-specific handling lives in one package per
language (`ukr_eng/`, `eng/`)

## Adding a language
A language is a strategy (`table_parser.language.Language`):

- `code` - the name used by `--lang` / `parse_pdf(language=...)`
- `tesseract` - the tesseract model(s), e.g. `"deu"` or `"ukr+eng"`
- `refine(words, reread)` - optional: adjust the recognised words; `reread(model)`
  OCRs the same image with another model (`ukr_eng` uses this)
- `clean(text)` - optional: cell text cleanup on top of the generic `clean_cell`

Put it in its own package (`src/table_parser/<name>/`) and add an instance to
`LANGUAGES` in `src/table_parser/languages.py`. The tesseract models must be
installed (`tesseract --list-langs`).

## Testing
```
uv run pytest                                # unit tests
uv run pytest --cases path/to/cases.toml     # + functional tests on your own scans
```

The functional tests (`tests/test_tables.py`) take their inputs and expected
outputs from a TOML manifest, so no scans or ground truth need to be committed.
Without `--cases` they are skipped. Paths are relative to the manifest file.

```toml
[[table]]                 # parse a PDF, compare one table with a CSV
pdf = "scan.pdf"
expected = "scan_p1_t2.csv"
page = 1                  # optional when the CSV is named *_p<page>_t<index>.csv
table = 2
min_accuracy = 0.9        # share of matching cells, default 1.0
rotate = { "2" = 90 }     # optional, same as --rotate=2:90
lang = "eng"              # optional, same as --lang (default: ukr+eng)

[[cell]]                  # OCR a single cell image
image = "cell.png"
expected = "1 800,00"
match = "normalized"      # exact | normalized (default: ignore whitespace,
                          # fold Latin/Cyrillic look-alikes) | contains
lang = "ukr+eng"          # optional, as for [[table]]
```

`samples/` and `tests/local/` are gitignored: keep private scans, ground truth
and a manifest for them there (`uv run pytest --cases tests/local/cases.toml`).
