import unittest
import numpy as np
from src.T4 import T4StatefulRuntime, T4IntegratedOutput, TrackingState
from src.T4.runtime import T4WordSearchAdapter, T4SolutionCache

class TestT4(unittest.TestCase):
    def test_states(self):
        self.assertEqual({s.name for s in TrackingState}, {"SEARCH","LOCK","READ","TRACK","LOST"})
    def test_interface(self):
        for name in ("update", "close"):
            self.assertTrue(callable(getattr(T4StatefulRuntime, name)))
    def test_blank_frame(self):
        with T4StatefulRuntime(("CAT",)) as runtime:
            out = runtime.update(np.full((720,1280,3),255,dtype=np.uint8))
            self.assertFalse(out.solution_valid)
            self.assertIsNone(out.solution)
    def test_word_search(self):
        import numpy as np

        matrix = np.full((8, 8), "X", dtype="<U1")
        matrix[0, :3] = list("CAT")

        result = T4WordSearchAdapter().search(
            matrix, ("CAT",), stable=True
        )

        self.assertTrue(any(
            item["word"] == "CAT" and item["found"]
            for item in result["results"]
        ))
    def test_reverse_word(self):
        import numpy as np

        matrix = np.full((8, 8), "X", dtype="<U1")
        matrix[0, :3] = list("TAC")

        result = T4WordSearchAdapter().search(
            matrix, ("CAT",), stable=True
        )

        self.assertTrue(any(
            item["word"] == "CAT" and item["found"]
            for item in result["results"]
        ))

if __name__ == "__main__": unittest.main()
