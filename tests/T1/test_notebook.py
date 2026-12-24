import ast
import json
import tokenize
import unittest
from io import StringIO
from pathlib import Path


class NotebookTests(unittest.TestCase):
    def test_t1_notebook_is_clean_and_compiles(self):
        path = Path(__file__).resolve().parents[2] / "notebooks/T1/T1_Video_Pipeline.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        ids = [cell["id"] for cell in notebook["cells"]]
        self.assertEqual(len(ids), len(set(ids)))
        code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertTrue(code_cells)
        for cell in code_cells:
            source = "".join(cell["source"])
            ast.parse(source)
            self.assertFalse(any(token.type == tokenize.COMMENT
                                 for token in tokenize.generate_tokens(StringIO(source).readline)))
            self.assertNotIn("C:\\\\Users", source)
        code = "\n".join("".join(cell["source"]) for cell in code_cells)
        for function in ("VideoSource", "run_live_loop", "gaussian_filter", "median_filter",
                         "bilateral_filter", "calculate_psnr", "otsu_threshold",
                         "adaptive_gaussian_threshold", "motion_blur", "run_live_testing_capture"):
            self.assertIn(function, code)
