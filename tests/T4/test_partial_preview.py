import unittest
from types import SimpleNamespace
import numpy as np

from src.T4.partial_preview import PartialWordPreview
from src.T4.runtime import T4StatefulRuntime, T4IntegratedOutput
from src.T4.state import TrackingState


# Transcribed from the 12x12 second sheet for this regression test only.
# No ground truth is supplied to the live runtime.
GRID = np.array([list(row) for row in (
    "YIZTROUBLEOD", "ORAUVJPOCBFO", "TVRNLURGXDZM",
    "SUDOKUGGPBAI", "ACKWSQILGSNN", "IHYTISYETMPO",
    "MESTRATEGOWI", "ISEEHCRAPIZU", "SSVSNMIAAFRO",
    "BEAUIEUQM NHH".replace(" ", ""), "RSENFDTJXSCA", "TDDCHECKERSE"
)])
WORDS = ("TROUBLE", "SUDOKU", "STRATEGO", "CHECKERS")


class PartialPreviewTests(unittest.TestCase):
    def test_confirmed_words_not_blocked_by_unknown_cell(self):
        preview = PartialWordPreview(WORDS)
        matrix = GRID.copy()
        matrix[0, 0] = "?"
        self.assertIsNone(preview.update(matrix))
        self.assertIsNone(preview.update(matrix))
        solution = preview.update(matrix)
        self.assertEqual(solution["confirmed_cells"], 143)
        self.assertEqual(solution["found_words"], 4)
        self.assertTrue(all(r["status"] == "exact" for r in solution["results"]))

    def test_unknown_inside_word_never_becomes_wildcard(self):
        preview = PartialWordPreview(WORDS)
        matrix = GRID.copy()
        matrix[0, 4] = "?"
        for _ in range(3):
            solution = preview.update(matrix)
        self.assertEqual(solution["results"][0]["status"], "pending")
        self.assertEqual(solution["found_words"], 3)
        for _ in range(3):
            solution = preview.update(GRID)
        self.assertEqual(solution["found_words"], 4)

    def test_varying_unknown_cells_and_conflicting_letter(self):
        preview = PartialWordPreview(WORDS)
        for r in range(3):
            matrix = GRID.copy()
            matrix[r, 0] = "?"
            solution = preview.update(matrix)
        self.assertEqual(solution["confirmed_cells"], 141)
        self.assertEqual(solution["found_words"], 4)
        changed = GRID.copy()
        changed[0, 4] = "X"
        solution = preview.update(changed)
        self.assertEqual(solution["matrix"][0, 4], "?")
        self.assertEqual(solution["results"][0]["status"], "pending")

    def test_insufficient_evidence_and_reset(self):
        preview = PartialWordPreview(WORDS)
        sparse = np.full((12, 12), "?")
        sparse[:2] = GRID[:2]
        for _ in range(5):
            self.assertIsNone(preview.update(sparse))
        preview.reset()
        self.assertIsNone(preview.update(GRID))

    def test_actual_t4_partial_stage_without_complete_solution(self):
        runtime = T4StatefulRuntime(WORDS)
        try:
            runtime.start_session()
            runtime.state_controller.machine.state = TrackingState.READ
            # One uncertain cell fluctuates throughout the OCR vote history.
            for i in range(1, 13):
                m = GRID.copy()
                m[0, 0] = "Y" if i % 2 else "X"
                out = T4IntegratedOutput(i, runtime.session_id, tracking_good=True,
                                         geometry_valid=True, frame_stable=True)
                runtime.process_recognition(SimpleNamespace(matrix=m), i, runtime.session_id, out)
                from time import perf_counter
                out = runtime.finalize(out, perf_counter())
            self.assertFalse(out.solution_valid)
            self.assertEqual(out.state, "READ")
            self.assertEqual(out.partial_solution["confirmed_cells"], 143)
            self.assertEqual(out.partial_solution["found_words"], 4)
            self.assertEqual(runtime.search.executed_searches, 0)
            runtime.handle_tracking_loss()
            self.assertIsNone(runtime.partial.solution)
        finally:
            runtime.close()

    def test_temporary_unknown_inside_confirmed_word_does_not_remove_it(self):
        preview = PartialWordPreview(WORDS)
        for _ in range(3):
            preview.update(GRID)
        missing = GRID.copy()
        missing[0, 4] = "?"
        for _ in range(7):
            self.assertEqual(preview.update(missing)["found_words"], 4)
        self.assertEqual(preview.update(missing)["found_words"], 3)
        for _ in range(3):
            solution = preview.update(GRID)
        self.assertEqual(solution["found_words"], 4)

    def test_known_contradiction_revokes_cell_immediately(self):
        preview = PartialWordPreview(WORDS)
        for _ in range(3):
            preview.update(GRID)
        changed = GRID.copy()
        changed[0, 4] = "X"
        self.assertEqual(preview.update(changed)["found_words"], 3)
        self.assertEqual(preview.solution["matrix"][0, 4], "?")
