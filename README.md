## About
At tool to parse tables from scanned PDFs in multiple languages using OCR.

**For now only eng+ukr are supported**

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
