"""Check observed extraction against independent, known sample values."""
import importlib.metadata
import json
from pathlib import Path
import sys

installed = [dist.metadata["Name"].lower() for dist in importlib.metadata.distributions()]
assert not any(name.startswith("docling") for name in installed), "Docling found in this environment"
document = json.loads(Path(sys.argv[1]).read_text())
tables = [e for p in document["pages"] for e in p["elements"] if e["kind"] == "table"]
assert len(tables) == 1, f"Expected one table, got {len(tables)}"
table = tables[0]
assert (table["rows"], table["columns"]) == (5, 3), (table["rows"], table["columns"])
grid = {}
for cell in table["cells"]:
    for r in range(cell["row"], cell["row"] + cell["row_span"]):
        for c in range(cell["column"], cell["column"] + cell["column_span"]):
            assert (r, c) not in grid, f"Overlapping cells at {r}, {c}"
            grid[r, c] = cell["text"]
for row, expected in enumerate([["APAC", "12", "15"], ["Europe", "8", "0"], ["Americas", "10", ""]], 2):
    for col, value in enumerate(expected):
        assert grid[row, col] == value, f"Cell {row},{col}: {grid[row,col]!r} != {value!r}"
assert any(c["text"] == "Region" and c["row_span"] == 2 for c in table["cells"])
assert any(c["text"] == "Revenue (USD millions)" and c["column_span"] == 2 for c in table["cells"])
prose = " ".join(e["text"] for p in document["pages"] for e in p["elements"] if e["kind"] != "table")
assert "empty cell means unavailable" in prose
assert "APAC revenue increased" in prose
print("PASS: no Docling packages; correct grid, values, merged headers, zero/blank distinction, and surrounding prose")
