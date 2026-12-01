import tempfile
import unittest
from pathlib import Path
import json

import pymupdf

from fixtures import generate
from run import extract_answer, retrieval_text


class BenchmarkTests(unittest.TestCase):
    def test_fixture_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            generate(path)
            questions = json.loads((path / "questions.json").read_text())
            self.assertEqual(len({item["id"] for item in questions}), 30)
            self.assertEqual(len(list(path.glob("*.pdf"))), 6)
            with pymupdf.open(path / "ash.pdf") as document:
                self.assertEqual(document[0].get_text(), "")

    def test_answer_requires_standard_column(self):
        table = "| Region | Extended deadline | Standard deadline |\n| --- | --- | --- |\n| Basin | 90 | 43 |"
        self.assertEqual(extract_answer(table, "Basin"), "43")
        self.assertIsNone(extract_answer(table, "Aster"))

    def test_retrieval_excludes_markup_but_keeps_cell_text(self):
        markup = '<!-- page 1 --><td colspan="2">Aster &amp; Basin</td><td>19</td>'
        self.assertEqual(retrieval_text(markup).split(), ["Aster", "&", "Basin", "19"])

    def test_html_rows_and_conflicting_prose(self):
        table = "<table><tr><th>Region</th><th>Standard deadline</th></tr><tr><td>Elm</td><td>19</td></tr></table>"
        self.assertEqual(extract_answer(table, "Elm"), "19")
        self.assertEqual(extract_answer("Elm: 40 days (extended)\nElm: 19 days (standard)", "Elm"), "19")
        self.assertIsNone(extract_answer(table + "\nElm: 20 days (standard)", "Elm"))


if __name__ == "__main__":
    unittest.main()
