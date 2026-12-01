import unittest

from pdf_pipeline.tables import reconstruct


class TableRegressionTests(unittest.TestCase):
    def test_merged_header_and_empty_cell_keep_unique_assignments(self):
        objects = [{"label": "table row", "score": .99, "bbox": [0, y, 200, y+30]} for y in [0, 30]]
        objects += [{"label": "table column", "score": .99, "bbox": [x, 0, x+100, 60]} for x in [0, 100]]
        objects += [{"label": "table spanning cell", "score": .99, "bbox": [0, 0, 200, 30]},
                    {"label": "table column header", "score": .99, "bbox": [0, 0, 200, 30]}]
        words = [{"text": "Revenue", "bbox": [70, 5, 130, 20], "line": [0, 0]},
                 {"text": "0", "bbox": [10, 35, 20, 50], "line": [1, 0]}]
        table, warnings = reconstruct(objects, words, [0, 0, 200, 60], .99)
        self.assertFalse(warnings)
        self.assertEqual([(c.text, c.column_span) for c in table.cells], [("Revenue", 2), ("0", 1), ("", 1)])
        self.assertIn('colspan="2"', table.table_html())

    def test_missing_structure_is_reported(self):
        table, warnings = reconstruct([], [], [0, 0, 100, 100], .8)
        self.assertIsNone(table)
        self.assertTrue(warnings)

    def test_unmatched_text_is_reported(self):
        objects = [{"label": "table row", "score": .99, "bbox": [0, 0, 100, 20]},
                   {"label": "table column", "score": .99, "bbox": [0, 0, 100, 20]}]
        _, warnings = reconstruct(objects, [{"text": "missed", "bbox": [0, 30, 20, 40], "line": [0, 0]}], [0, 0, 100, 50], .9)
        self.assertIn("missed", warnings[0])


if __name__ == "__main__":
    unittest.main()
