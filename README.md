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

`samples` - contains example PDFs used for functional tests

`src/cli/` - a thin layer to be able to call the library from
a command line.

`src/http/` - a thin API layer to handle requests and pass
them down to `src/table_parser`

`src/table_parser/` - the main library containing actual logic
for parsing PDFs
