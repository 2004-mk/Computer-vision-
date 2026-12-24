import ast
import json
import tokenize
import unittest
from io import StringIO
from pathlib import Path


class NotebookTests(unittest.TestCase):
    def test_t2_notebook_uses_production_detector(self):
        path = Path(__file__).resolve().parents[2] / "notebooks/T2/T2_Grid_Detection.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        ids = [cell["id"] for cell in notebook["cells"]]
        self.assertEqual(len(ids), len(set(ids)))
        code = []
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            ast.parse(source)
            self.assertFalse(any(token.type == tokenize.COMMENT
                                 for token in tokenize.generate_tokens(StringIO(source).readline)))
            code.append(source)
        combined = "\n".join(code)
        for function in ("detect_grid", "build_cell_map", "validate_t2_geometry",
                         "find_geometric_candidates", "projection_centers"):
            self.assertIn(function, combined)
        self.assertNotIn("def detect_grid(", combined)
