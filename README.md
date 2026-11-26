## About
At tool to parse tables from scanned PDFs in multiple languages using OCR.

**For now only eng+ukr are supported**

## Usage
```
uv run table-parser path/to/file.pdf [-o DIR] [--rotate PAGE:DEG ...]
```

- `-o/--output DIR` - where to write the CSVs (default: `out/<pdf-name>/`),
  one file per table, named `<pdf-name>_p<page>_t<index>.csv`
- `--rotate PAGE:DEG` - rotate a badly scanned page clockwise before parsing;
  `DEG` is a multiple of 90, pages start at 1, can be repeated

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
for parsing PDFs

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

[[cell]]                  # OCR a single cell image
image = "cell.png"
expected = "1 800,00"
match = "normalized"      # exact | normalized (default: ignore whitespace,
                          # fold Latin/Cyrillic look-alikes) | contains
```

`samples/` and `tests/local/` are gitignored: keep private scans, ground truth
and a manifest for them there (`uv run pytest --cases tests/local/cases.toml`).
