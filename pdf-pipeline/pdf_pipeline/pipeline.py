"""PDF backend → OCR → detection → table model → matching → assembly."""
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from time import perf_counter
import importlib.metadata
import json
import math
import csv

import pymupdf
from PIL import Image

from .document import Document, Element, Page
from .models import DETECTION, STRUCTURE, LAYOUT, Detector
from .tables import coverage, deduplicate, join_words, reconstruct


@dataclass
class Options:
    do_ocr: bool = False
    force_ocr: bool = False
    do_table_structure: bool = True
    generate_page_images: bool = False
    images_scale: float = 2.0
    device: str = "cpu"
    detection_threshold: float = .7
    structure_threshold: float = .5
    debug: bool = False
    do_layout: bool = True


class Converter:
    def __init__(self, options=None):
        self.options = options or Options()
        if not math.isfinite(self.options.images_scale) or self.options.images_scale <= 0:
            raise ValueError("images_scale must be a finite positive number")
        self.detector = None
        self.structure = None
        self.ocr = None
        self.layout = None

    def _native(self, page):
        words = [{"bbox": list(w[:4]), "text": w[4], "line": [w[5], w[6]]}
                 for w in page.get_text("words", sort=True)]
        blocks = []
        font_sizes = []
        for block in page.get_text("dict")["blocks"]:
            if block["type"] == 1:
                blocks.append(Element("figure", list(block["bbox"])))
                continue
            spans = [s for line in block.get("lines", []) for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            font_sizes.extend(s["size"] for s in spans)
            text = "\n".join("".join(s["text"] for s in line["spans"]) for line in block["lines"])
            blocks.append((list(block["bbox"]), text, max(s["size"] for s in spans)))
        body_size = median(font_sizes) if font_sizes else 10
        elements = []
        for block in blocks:
            if isinstance(block, Element):
                elements.append(block)
            else:
                box, text, size = block
                kind = "title" if size >= body_size * 1.7 else "heading" if size >= body_size * 1.2 else "text"
                elements.append(Element(kind, box, text))
        return words, elements

    def _ocr_words(self, image, sx, sy):
        import numpy as np
        from rapidocr import RapidOCR
        if self.ocr is None:
            self.ocr = RapidOCR()
        prediction = self.ocr(np.array(image))
        words = []
        # RapidOCR provides text-line polygons rather than word boxes. Split each
        # detected line proportionally; this approximation is recorded as a warning.
        if prediction.boxes is None:
            return words
        for line, (polygon, text) in enumerate(zip(prediction.boxes, prediction.txts)):
            xs, ys = polygon[:, 0], polygon[:, 1]
            left, top, right, bottom = map(float, (min(xs)/sx, min(ys)/sy, max(xs)/sx, max(ys)/sy))
            offset = 0
            for token in text.split():
                start = text.find(token, offset)
                end = start + len(token)
                words.append({"bbox": [left + (right-left)*start/max(len(text), 1), top,
                                       left + (right-left)*end/max(len(text), 1), bottom],
                              "text": token, "line": [line, 0]})
                offset = end
        return words

    def convert(self, filename, output_dir=None):
        started = perf_counter()
        source = Path(filename).expanduser().resolve()
        output = Path(output_dir or source.parent / "output").resolve()
        output.mkdir(parents=True, exist_ok=True)
        document = Document(str(source))
        document.warnings.append("Reading order and heading levels use geometry/font heuristics; multi-column layouts require review.")
        if self.detector is None:
            print("Loading table detection model…", flush=True)
            self.detector = Detector(DETECTION, self.options.device)
        if self.options.do_table_structure and self.structure is None:
            print("Loading table structure model…", flush=True)
            self.structure = Detector(STRUCTURE, self.options.device)
        if self.options.do_layout and self.layout is None:
            print("Loading document layout model…", flush=True)
            self.layout = Detector(LAYOUT, self.options.device)
        with pymupdf.open(source) as pdf:
            if pdf.needs_pass:
                raise ValueError("Password-protected PDFs are not supported")
            for index, native_page in enumerate(pdf):
                print(f"Processing page {index+1}/{len(pdf)}…", flush=True)
                if native_page.rotation:
                    document.warnings.append(f"Page {index+1}: normalized page rotation {native_page.rotation} degrees for coordinate alignment.")
                    native_page.set_rotation(0)
                pix = native_page.get_pixmap(matrix=pymupdf.Matrix(self.options.images_scale, self.options.images_scale), alpha=False, colorspace=pymupdf.csRGB)
                image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                sx, sy = pix.width/native_page.rect.width, pix.height/native_page.rect.height
                words, elements = self._native(native_page)
                page = Page(index+1, native_page.rect.width, native_page.rect.height)
                if self.options.force_ocr or (self.options.do_ocr and not words):
                    words = self._ocr_words(image, sx, sy)
                    page.text_source = "ocr"
                    groups = {}
                    for word in words:
                        groups.setdefault(tuple(word["line"]), []).append(word)
                    elements = [Element("text", [min(w["bbox"][0] for w in group), min(w["bbox"][1] for w in group),
                                                 max(w["bbox"][2] for w in group), max(w["bbox"][3] for w in group)], join_words(group))
                                for group in groups.values()]
                    document.warnings.append(f"Page {index+1}: OCR word coordinates are estimated from line polygons; review cell assignments.")
                elif not words:
                    document.warnings.append(f"Page {index+1}: no native text; use --ocr for scanned pages.")
                if self.options.generate_page_images:
                    image_path = output / f"{source.stem}-page-{index+1}.png"
                    image.save(image_path)
                    page.image_path = str(image_path)
                layout_predictions = self.layout.predict(image, .4) if self.layout else []
                label_map = {"title": "title", "section-header": "heading", "picture": "figure"}
                for element in elements:
                    candidates = []
                    for prediction in layout_predictions:
                        b = prediction["bbox"]
                        region = [b[0]/sx, b[1]/sy, b[2]/sx, b[3]/sy]
                        fraction = coverage(element.bbox, region)
                        if fraction > .5:
                            candidates.append((fraction * prediction["score"], prediction))
                    if candidates:
                        prediction = max(candidates, key=lambda c: c[0])[1]
                        label = prediction["label"].lower()
                        # Table assignment is handled separately using word-level geometry.
                        if label != "table":
                            element.kind = label_map.get(label, label)
                            element.confidence = prediction["score"]
                detections = deduplicate(self.detector.predict(image, self.options.detection_threshold))
                table_elements = []
                debug = {"layout_predictions_pixels": layout_predictions, "detections_pixels": detections, "tables": []}
                for prediction in detections:
                    pixel_box = prediction["bbox"]
                    box = [pixel_box[0]/sx, pixel_box[1]/sy, pixel_box[2]/sx, pixel_box[3]/sy]
                    table_words = [w for w in words if coverage(w["bbox"], box) > .5]
                    fallback = Element("table", box, text=join_words(table_words), confidence=prediction["score"])
                    if "rotated" in prediction["label"]:
                        document.warnings.append(f"Page {index+1}: rotated table preserved as text; rotation-aware structure is not implemented.")
                        table_elements.append(fallback)
                        continue
                    if not self.options.do_table_structure:
                        table_elements.append(fallback)
                        continue
                    crop_box = [max(0, math.floor(pixel_box[0]-12)), max(0, math.floor(pixel_box[1]-12)),
                                min(image.width, math.ceil(pixel_box[2]+12)), min(image.height, math.ceil(pixel_box[3]+12))]
                    if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
                        document.warnings.append(f"Page {index+1}: invalid table crop; retaining detected text.")
                        table_elements.append(fallback)
                        continue
                    objects = self.structure.predict(image.crop(tuple(crop_box)), self.options.structure_threshold)
                    for obj in objects:
                        b = obj["bbox"]
                        obj["bbox"] = [(b[0]+crop_box[0])/sx, (b[1]+crop_box[1])/sy,
                                       (b[2]+crop_box[0])/sx, (b[3]+crop_box[1])/sy]
                    table, warnings = reconstruct(objects, table_words, box, prediction["score"])
                    document.warnings.extend(f"Page {index+1}: {w}" for w in warnings)
                    table_elements.append(table or fallback)
                    debug["tables"].append({"bbox": box, "structure_predictions": objects})
                # Remove only table-contained words. Rebuild partial text blocks so
                # captions or adjacent prose are not lost when a block spans a table.
                retained = []
                for element in elements:
                    overlaps = [table for table in table_elements if coverage(element.bbox, table.bbox) > 0]
                    if not overlaps:
                        retained.append(element)
                    elif element.kind != "figure":
                        remaining = [w for w in words if coverage(w["bbox"], element.bbox) > .5 and
                                     not any(coverage(w["bbox"], table.bbox) > .5 for table in overlaps)]
                        if remaining:
                            element.text = join_words(remaining)
                            element.bbox = [min(w["bbox"][0] for w in remaining), min(w["bbox"][1] for w in remaining),
                                            max(w["bbox"][2] for w in remaining), max(w["bbox"][3] for w in remaining)]
                            retained.append(element)
                page.elements = sorted(retained + table_elements, key=lambda e: (e.bbox[1], e.bbox[0]))
                document.pages.append(page)
                if self.options.debug:
                    (output / f"{source.stem}-page-{index+1}-debug.json").write_text(json.dumps(debug, indent=2))
                    for number, table in enumerate(table_elements):
                        prefix = output / f"{source.stem}-page-{index+1}-table-{number}"
                        if table.cells:
                            prefix.with_suffix(".html").write_text(table.table_html(), encoding="utf-8")
                            grid = [["" for _ in range(table.columns)] for _ in range(table.rows)]
                            for cell in table.cells:
                                grid[cell.row][cell.column] = cell.text
                            with prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
                                csv.writer(stream).writerows(grid)
        document.metadata = {"options": asdict(self.options), "seconds": round(perf_counter()-started, 2),
                             "coordinate_system": "PDF points, top-left origin, unrotated inputs recommended",
                             "models": {DETECTION: self.detector.revision, STRUCTURE: self.structure.revision if self.structure else None,
                                        LAYOUT: self.layout.revision if self.layout else None},
                             "packages": {name: importlib.metadata.version(name) for name in ["pymupdf", "transformers", "torch", "rapidocr"]}}
        return document
