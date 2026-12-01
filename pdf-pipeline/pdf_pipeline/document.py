"""Our document objects and exporters. Coordinates are PDF points, top-left origin."""
from dataclasses import asdict, dataclass, field
from html import escape
import json
from pathlib import Path
from typing import Any


@dataclass
class Cell:
    row: int
    column: int
    bbox: list[float]
    text: str = ""
    row_span: int = 1
    column_span: int = 1
    is_header: bool = False


@dataclass
class Element:
    kind: str
    bbox: list[float]
    text: str = ""
    cells: list[Cell] = field(default_factory=list)
    rows: int = 0
    columns: int = 0
    confidence: float | None = None

    def table_html(self):
        # HTML inside Markdown retains spans that pipe tables cannot express.
        lines = ["<table>"]
        for row in range(self.rows):
            lines.append("  <tr>")
            for cell in sorted((c for c in self.cells if c.row == row), key=lambda c: c.column):
                tag = "th" if cell.is_header else "td"
                attrs = f' rowspan="{cell.row_span}" colspan="{cell.column_span}"'
                lines.append(f"    <{tag}{attrs}>{escape(cell.text)}</{tag}>")
            lines.append("  </tr>")
        return "\n".join(lines + ["</table>"])


@dataclass
class Page:
    number: int
    width: float
    height: float
    elements: list[Element] = field(default_factory=list)
    image_path: str | None = None
    text_source: str = "native"


@dataclass
class Document:
    source: str
    pages: list[Page] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def save_as_json(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    def export_to_markdown(self):
        parts = []
        for page in self.pages:
            parts.append(f"<!-- page {page.number} -->")
            for item in page.elements:
                if item.kind == "table" and item.cells:
                    parts.append(item.table_html())
                elif item.kind in {"title", "heading"}:
                    parts.append(("# " if item.kind == "title" else "## ") + item.text)
                elif item.kind == "figure":
                    parts.append("<!-- figure: see source page -->")
                elif item.text:
                    parts.append(item.text)
        return "\n\n".join(parts) + "\n"
