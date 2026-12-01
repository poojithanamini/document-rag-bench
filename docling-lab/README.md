# Docling PDF converter

Run from this folder:

```bash
uv run lab.py sample.pdf
uv run lab.py "/path/to/your document.pdf"
```

The script saves only `output/<filename>.json` and `output/<filename>.md`.
JSON preserves structured document data, including table cells and merged-cell spans.
Markdown provides a readable representation. Table structure recognition is enabled
and OCR is disabled by default for digital PDFs with selectable text.

For scans, enable OCR:

```bash
uv run lab.py scanned.pdf --ocr
```

To compare extraction without table structure recognition:

```bash
uv run lab.py sample.pdf --no-tables
```

Repeated conversions of the same filename overwrite its JSON and Markdown outputs.
Copy outputs elsewhere before comparing configurations. Files with the same basename
also share output paths. The earlier baseline/without-tables experiment folders remain
available in `output/`; the simplified script does not generate those extra artifacts.

The environment is already installed. To recreate it:

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.lock.txt
```

The first conversion may download model weights from Hugging Face.
