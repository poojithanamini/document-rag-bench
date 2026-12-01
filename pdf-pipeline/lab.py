"""Convert a PDF without Docling: uv run lab.py file.pdf."""
import argparse
from pathlib import Path
from pdf_pipeline import Converter, Options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--ocr", action="store_true", help="OCR pages without native text")
    parser.add_argument("--force-ocr", action="store_true", help="OCR every page instead of using native text")
    parser.add_argument("--no-tables", action="store_true", help="Skip structure recognition; still detect table regions")
    parser.add_argument("--page-images", action="store_true")
    parser.add_argument("--scale", type=float, default=2.0, help="Rendering scale; 2 is 144 DPI")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--debug", action="store_true", help="Save raw table detections and structure predictions")
    parser.add_argument("--no-layout", action="store_true", help="Use native font/geometry labels instead of the layout model")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "output")
    args = parser.parse_args()
    if not args.file.is_file() or args.file.suffix.lower() != ".pdf":
        parser.error("Provide an existing PDF file")
    options = Options(do_ocr=args.ocr, force_ocr=args.force_ocr,
                      do_table_structure=not args.no_tables, generate_page_images=args.page_images,
                      images_scale=args.scale, device=args.device, debug=args.debug, do_layout=not args.no_layout)
    document = Converter(options).convert(args.file, args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    json_path, md_path = args.output / f"{args.file.stem}.json", args.output / f"{args.file.stem}.md"
    document.save_as_json(json_path)
    md_path.write_text(document.export_to_markdown(), encoding="utf-8")
    print(f"JSON: {json_path.resolve()}\nMarkdown: {md_path.resolve()}")
    for warning in document.warnings:
        print(f"Review: {warning}")


if __name__ == "__main__":
    main()
