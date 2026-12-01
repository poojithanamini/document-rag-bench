"""Turn model boxes into a grid, resolve spans, then assign each word once."""
from .document import Cell, Element


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def intersection(a, b):
    return [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]


def coverage(box, container):
    return area(intersection(box, container)) / max(area(box), 1e-8)


def deduplicate(objects, threshold=.65):
    kept = []
    for obj in sorted(objects, key=lambda x: x["score"], reverse=True):
        if not any(coverage(obj["bbox"], k["bbox"]) > threshold and
                   coverage(k["bbox"], obj["bbox"]) > threshold for k in kept):
            kept.append(obj)
    return kept


def bands(objects, axis):
    ordered = sorted(deduplicate(objects), key=lambda x: (x["bbox"][axis] + x["bbox"][axis+2]) / 2)
    if not ordered:
        return []
    # Shared boundaries avoid overlapping neighboring rows or columns.
    edges = [ordered[0]["bbox"][axis]]
    edges += [(a["bbox"][axis+2] + b["bbox"][axis]) / 2 for a, b in zip(ordered, ordered[1:])]
    edges += [ordered[-1]["bbox"][axis+2]]
    return list(zip(edges, edges[1:]))


def join_words(words):
    lines = {}
    for word in words:
        lines.setdefault(tuple(word["line"]), []).append(word)
    return "\n".join(" ".join(w["text"] for w in sorted(line, key=lambda w: w["bbox"][0]))
                     for _, line in sorted(lines.items()))


def reconstruct(objects, words, bbox, confidence):
    rows = bands([o for o in objects if o["label"] == "table row"], 1)
    columns = bands([o for o in objects if o["label"] == "table column"], 0)
    if not rows or not columns:
        return None, ["Structure model did not produce both rows and columns"]
    headers = [o["bbox"] for o in objects if o["label"] == "table column header"]
    spans = [o for o in objects if o["label"] in {"table spanning cell", "table projected row header"}]
    occupied = set()
    cells = []
    for span in sorted(spans, key=lambda o: o["score"], reverse=True):
        box = span["bbox"]
        rr = [i for i, (lo, hi) in enumerate(rows) if max(0, min(hi, box[3])-max(lo, box[1])) / max(hi-lo, 1e-8) > .5]
        cc = [i for i, (lo, hi) in enumerate(columns) if max(0, min(hi, box[2])-max(lo, box[0])) / max(hi-lo, 1e-8) > .5]
        slots = {(r, c) for r in rr for c in cc}
        if len(slots) < 2 or occupied & slots:
            continue
        occupied |= slots
        cell_box = [columns[min(cc)][0], rows[min(rr)][0], columns[max(cc)][1], rows[max(rr)][1]]
        cells.append(Cell(min(rr), min(cc), cell_box, row_span=len(rr), column_span=len(cc),
                          is_header=any(coverage(cell_box, h) > .5 for h in headers)))
    for r, (top, bottom) in enumerate(rows):
        for c, (left, right) in enumerate(columns):
            if (r, c) not in occupied:
                box = [left, top, right, bottom]
                cells.append(Cell(r, c, box, is_header=any(coverage(box, h) > .5 for h in headers)))
    assignments = [[] for _ in cells]
    unassigned = []
    for word in words:
        matches = [coverage(word["bbox"], cell.bbox) for cell in cells]
        index = max(range(len(cells)), key=lambda i: matches[i])
        if matches[index] >= .5:
            assignments[index].append(word)
        else:
            unassigned.append(word["text"])
    for cell, assigned in zip(cells, assignments):
        cell.text = join_words(assigned)
    warnings = [f"Unassigned table words: {unassigned}"] if unassigned else []
    return Element("table", bbox, cells=sorted(cells, key=lambda c: (c.row, c.column)),
                   rows=len(rows), columns=len(columns), confidence=confidence), warnings
