# Independent PDF pipeline

This is our own orchestrator. It has no Docling imports, packages, document objects,
or model weights. It uses PyMuPDF for PDF text/rendering, a DocLayNet-trained
layout model from Credit Mutuel Arkea, Microsoft's Table Transformer models for
table detection/structure, and RapidOCR for optional scanned-page text.

## Run

```bash
uv run lab.py ../docling-lab/sample.pdf
```

Default output is `output/sample.json` and `output/sample.md`. Repeating a run
overwrites these paths. Markdown contains HTML tables to preserve merged cells.
JSON uses our own schema; it is not compatible with Docling's schema.

```bash
uv run lab.py document.pdf --page-images --debug
uv run lab.py scanned.pdf --ocr
uv run lab.py document.pdf --force-ocr
uv run lab.py document.pdf --no-tables --output output/without-tables
uv run lab.py document.pdf --no-layout --scale 1.5
```

- `--ocr`: OCR pages with no native text. Mixed pages with native text and scanned
  regions need `--force-ocr`; OCR selection is currently page-level.
- `--force-ocr`: replace native text with OCR on every page.
- `--no-tables`: retain detected table text, skip grid reconstruction.
- `--no-layout`: use native font/geometry labels instead of general layout inference.
- `--page-images`: save rendered page PNGs and their paths in JSON.
- `--scale`: rendering scale relative to 72 DPI (default 2 = 144 DPI).
- `--debug`: save model predictions and recovered tables for inspection.
- `--device cpu|mps|cuda`: choose an available model device; CPU is the tested default.
- `--output`: destination folder.

The first run downloads model weights. `uv.lock` pins package versions; model commit
IDs are recorded in output JSON, but future downloads are not pinned to those commits.

## Follow the code

1. `lab.py`: CLI options and JSON/Markdown saving.
2. `pdf_pipeline/pipeline.py`: `Converter.convert` coordinates every stage.
3. `pdf_pipeline/models.py`: calls pretrained models directly using Transformers.
4. `pdf_pipeline/tables.py`: normalizes row/column bands, resolves merged cells,
   and assigns native/OCR words to cells by geometric overlap.
5. `pdf_pipeline/document.py`: our page/table/cell objects and exporters.

Bounding boxes use PDF points with a top-left origin. Raw debug predictions explicitly
label pixel coordinates; structure predictions are converted back to PDF points.
Detection confidence is not a calibrated extraction-quality score. Missing grid
predictions fall back to table text and add warnings rather than silently dropping it.

## Scope and quality

This implements the major orchestration stages, not a proven replacement at Docling's
accuracy. Heading classification and reading order remain approximate. Layout regions
label native text blocks; block splitting/merging is not a complete learned assembler.
Rotated tables fall back to text. Cross-page table joining, equation recognition,
chart understanding, heading hierarchy, and explicit caption associations are not yet
implemented. OCR word coordinates are estimates from detected text-line polygons.
Scanned documents and complex column layouts need review. Test varied real documents
before using the output for automated decisions.

## Observed digital sample result

The full pipeline recovered the sample as a 5-row, 3-column table, with 13 cell
objects accounting for the merged header spans. The `Region` header spans two rows;
`Revenue (USD millions)` spans two columns. All nine body values matched the fixture,
including `0` and an empty value. The caption, note, and following paragraph were
retained. The title was classified as a heading, illustrating that matching table
content does not establish parity for all layout semantics.

The same cell-value/span checks passed on an image-only version of the sample using
`--ocr --no-layout`. The table-disabled path also completed, preserving table text
without a reconstructed grid. Three focused regression checks cover merged cells,
missing structure, and unmatched text. CPU was tested; MPS/CUDA were not.

## Sample validation

```bash
uv run check_sample.py output/sample.json
```

Checks the known synthetic table's values, spans, zero/empty distinction, surrounding
prose, and absence of Docling packages. This is a regression fixture, not a general
accuracy benchmark. Compare with `../docling-lab/output/baseline/document.json` and
the original PDF to inspect differences.

## Model references

- https://huggingface.co/cmarkea/detr-layout-detection
- https://huggingface.co/microsoft/table-transformer-detection
- https://huggingface.co/microsoft/table-transformer-structure-recognition-v1.1-all
