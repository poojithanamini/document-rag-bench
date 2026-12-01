"""Build six deterministic, synthetic single-page PDF fixtures and 30 questions."""
import json
from pathlib import Path

import pymupdf as pdf


def generate(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    questions = []
    cases = [
        ("cedar", "table", "Cedar", "license"),
        ("maple", "table", "Maple", "renewal"),
        ("birch", "columns", "Birch", "support"),
        ("willow", "columns", "Willow", "dispatch"),
        ("spruce", "scan", "Spruce", "training"),
        ("ash", "scan", "Ash", "inspection"),
    ]
    names = ("Aster", "Basin", "Coral", "Dover", "Elm")
    for index, (slug, kind, title, policy) in enumerate(cases):
        doc = pdf.open()
        page = doc.new_page(width=612, height=792)
        page.insert_text((58, 66), f"{title} {policy} policy", fontsize=22)
        for row, name in enumerate(names):
            days = 11 + index * 19 + row * 3
            questions.append({
                "id": f"{slug}-{row + 1}", "document": slug, "page": 1,
                "category": kind,
                "question": f"In the {title} {policy} policy, what is the standard deadline in days for {name}?",
                "answer": str(days),
                "entity": name,
            })
        rows = questions[-len(names):]
        if kind == "table":
            xs = (60, 205, 365, 520)
            ys = [110 + i * 34 for i in range(len(names) + 2)]
            for x in xs:
                page.draw_line((x, ys[0]), (x, ys[-1]))
            for y in ys:
                page.draw_line((xs[0], y), (xs[-1], y))
            values = [
                ["Region", "Standard deadline (days)", "Extended deadline (days)"],
                *[[r["entity"], r["answer"], str(int(r["answer"]) + 47)] for r in rows],
            ]
            for column, x in enumerate(xs[:-1]):
                for i, values_row in enumerate(values):
                    page.insert_text((x + 8, ys[i] + 21), values_row[column], fontsize=11)
        else:
            for column, (x, heading, extended) in enumerate(
                [(58, "Standard deadlines", False), (324, "Extended deadlines", True)]
            ):
                page.insert_text((x, 122), heading, fontsize=15)
                for i, r in enumerate(rows):
                    days = int(r["answer"]) + (47 if extended else 0)
                    qualifier = "extended" if column else "standard"
                    page.insert_text((x, 154 + 29 * i), f'{r["entity"]}: {days} days ({qualifier})', fontsize=12)
            if kind == "scan":
                raster = doc[0].get_pixmap(matrix=pdf.Matrix(2, 2), alpha=False)
                scan = pdf.open()
                scan.new_page(width=612, height=792).insert_image(page.rect, pixmap=raster)
                doc.close()
                doc = scan
        doc.save(directory / f"{slug}.pdf", no_new_id=True, deflate=True)
        doc.close()
    (directory / "questions.json").write_text(json.dumps(questions, indent=2) + "\n")
