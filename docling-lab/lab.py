"""Convert a local PDF to JSON and Markdown with Docling."""
import argparse
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="Path to the PDF to convert")
    parser.add_argument("--ocr", action="store_true", help="Enable OCR for scanned pages")
    parser.add_argument("--no-tables", action="store_true", help="Disable table structure recognition")
    args = parser.parse_args()
    source = args.file.expanduser().resolve()
    if not source.is_file():
        parser.error(f"File does not exist: {source}")
    if source.suffix.lower() != ".pdf":
        parser.error("Please provide a PDF file")

    options = PdfPipelineOptions()
    options.do_ocr = args.ocr
    options.do_table_structure = not args.no_tables
    converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=options)
        },
    )

    result = converter.convert(source)
    if result.status.value != "success":
        raise RuntimeError(f"Conversion did not succeed: {result.status}; {result.errors}")

    output = Path(__file__).resolve().parent / "output"
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / f"{source.stem}.json"
    md_path = output / f"{source.stem}.md"
    result.document.save_as_json(json_path)
    md_path.write_text(result.document.export_to_markdown(), encoding="utf-8")
    print(f"JSON: {json_path}")
    print(f"Markdown: {md_path}")


if __name__ == "__main__":
    main()
