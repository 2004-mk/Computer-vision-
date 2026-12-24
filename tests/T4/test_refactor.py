import importlib
import sys
import unittest
from threading import Event
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.T2.geometry import project_points
from src.T4.fast_detection import lift_geometry
from src.T4.recognition import h_calculate_cell_visibility, T4CharacterRecognitionAdapter
from src.T4.recognition_stability import cell_consensus
from src.T4.stability import TemporalVoter
from src.T4.async_recognition import T4AsyncRecognitionController, T4AsyncRecognitionResult
from src.T3.recognition import Candidate
from src.T3.t2_bridge import T2Grid
from src.T2.geometry import build_neighbor_map


def geometry():
    corners = np.float32([[0, 0], [79, 0], [79, 79], [0, 79]])
    edges = np.linspace(0, 79, 9)
    centers = (edges[:-1] + edges[1:]) / 2
    return dict(source_points=corners, corners=corners, destination_points=corners,
                homography_matrix=np.eye(3), inverse_homography_matrix=np.eye(3),
                warp_width=80, warp_height=80, grid_rows=8, grid_columns=8,
                row_centers=centers, column_centers=centers,
                row_boundaries=edges, column_boundaries=edges)


class RefactorTests(unittest.TestCase):
    def test_lift_geometry_noninteger_scale(self):
        original = geometry()
        lifted = lift_geometry(original, (101, 200), (177, 357))
        np.testing.assert_allclose(project_points(lifted["source_points"], lifted["homography_matrix"]),
                                   lifted["destination_points"], atol=1e-5)
        np.testing.assert_allclose(lifted["homography_matrix"] @ lifted["inverse_homography_matrix"],
                                   np.eye(3), atol=1e-8)
        np.testing.assert_allclose(lifted["source_points"][0], [(357 / 200 - 1) / 2, (177 / 101 - 1) / 2])
        self.assertEqual(lifted["grid_rows"], 8)
        self.assertEqual(lifted["row_boundaries"][-1], lifted["warp_height"] - 1)

    def test_visibility_matches_per_cell_and_voting(self):
        g = geometry()
        rng = np.random.default_rng(42)
        mask = rng.integers(0, 2, (80, 80))
        edges = g["row_boundaries"].round().astype(int)
        expected = np.array([[(mask[y1:y2, x1:x2] == 0).mean() for x1, x2 in zip(edges, edges[1:])]
                             for y1, y2 in zip(edges, edges[1:])])
        np.testing.assert_allclose(h_calculate_cell_visibility(mask, g), expected, rtol=1e-7)
        frames = rng.choice(list("AAAAB?"), (7, 8, 8))
        voter = TemporalVoter()
        for frame in frames:
            voter.add_matrix(frame)
        consensus, confidence = voter.get_consensus()
        for r, c in np.ndindex(8, 8):
            letter, score = cell_consensus(frames[:, r, c])
            self.assertEqual(consensus[r, c], letter)
            self.assertAlmostEqual(confidence[r, c], score, places=6)

    def test_recognition_reuses_winning_candidates(self):
        grid = T2Grid(8, 8, np.full((8, 8, 48, 48), 255, np.uint8), build_neighbor_map(8, 8))
        ranked = tuple(tuple((Candidate("A", .9),) for _ in range(8)) for _ in range(8))
        orientation = SimpleNamespace(get_correction=lambda: 0, grid_shape=(8, 8))
        reader = SimpleNamespace(read_many=lambda *_: self.fail("Winning cells were read again"))
        result = T4CharacterRecognitionAdapter(reader, orientation).recognize(grid, ranked)
        self.assertEqual(result.recognized_cells, 64)
        self.assertTrue(np.all(result.matrix == "A"))

    def test_cancelled_job_cannot_be_accepted(self):
        started = Event()
        class Worker:
            def execute(self, job):
                started.set()
                if not job.cancel.wait(2):
                    raise RuntimeError("Cancellation not delivered")
                now = perf_counter()
                return T4AsyncRecognitionResult(job.session_id, job.generation_id, job.frame_id, True,
                                                  object(), job.submitted_at, now, 0, 0, 0, 0)
        tracking = dict(initialized=True, tracking_good=True, geometry_valid=True,
                        stable=True, blur_score=200, motion_score=0)
        with T4AsyncRecognitionController(["CAT"], worker=Worker()) as controller:
            controller.start_session(1)
            token = controller.orientation_generation
            submitted, _ = controller.submit(np.zeros((80, 80, 3), np.uint8), geometry(), tracking, 1)
            self.assertTrue(submitted)
            self.assertTrue(started.wait(1))
            controller.invalidate(preserve_orientation=True)
            self.assertEqual(controller.orientation_generation, token)
            controller.future.result(timeout=3)
            self.assertEqual(controller.poll(), (None, "STALE_RESULT"))
            controller.invalidate()
            self.assertGreater(controller.orientation_generation, token)

    def test_tracking_loss_retries_next_frame(self):
        if importlib.util.find_spec("cv2") is None:
            mock_cv = SimpleNamespace(error=RuntimeError, COLOR_BGR2GRAY=0, cvtColor=lambda x, _: x[:, :, 0])
            with patch.dict(sys.modules, {"cv2": mock_cv}):
                tracking = importlib.import_module("src.T4.tracking")
                self._retry(tracking)
        else:
            self._retry(importlib.import_module("src.T4.tracking"))

    def _retry(self, tracking):
        tracker = tracking.IntegratedT2T4Tracker()
        tracker.initialized = True
        tracker.tracking_data = dict(prev_gray=np.zeros((80, 80), np.uint8), prev_points=np.zeros((50, 1, 2)))
        frame = np.zeros((80, 80, 3), np.uint8)
        with patch.object(tracking, "track_points", return_value=(None, None)):
            output = tracker.update(frame)
        self.assertFalse(output["geometry_valid"])
        self.assertFalse(tracker.initialized)
        with patch.object(tracker, "initialize", return_value=False) as detect:
            tracker.update(frame)
        detect.assert_called_once()
