"""Worker executed in the selected parser's Python environment."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def create_parser(name):
    if name == "native":
        import pymupdf

        def native(path):
            with pymupdf.open(path) as document:
                return "\n\n".join(page.get_text() for page in document)

        return native
    if name == "docling":
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        options = PdfPipelineOptions(do_ocr=True, do_table_structure=True)
        converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})

        def docling(path):
            result = converter.convert(path)
            if result.status.value != "success":
                raise RuntimeError(f"Docling conversion failed for {path.name}: {result.errors}")
            return result.document.export_to_markdown()

        return docling

    sys.path.insert(0, str(ROOT / "pdf-pipeline"))
    from pdf_pipeline import Converter, Options

    converter = Converter(Options(do_ocr=True, do_table_structure=True))
    return lambda path: converter.convert(path).export_to_markdown()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parser", choices=("native", "docling", "independent"))
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    parse = create_parser(args.parser)
    timings = {}
    for path in sorted(args.source.glob("*.pdf")):
        start = perf_counter()
        markdown = parse(path)
        timings[path.stem] = round(perf_counter() - start, 3)
        (args.output / f"{path.stem}.md").write_text(markdown, encoding="utf-8")
    (args.output / "timings.json").write_text(json.dumps(timings, indent=2) + "\n")


if __name__ == "__main__":
    main()
