import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.T4 import tracking


class MotionRecheckTests(unittest.TestCase):
    def make_tracker(self):
        rng = np.random.default_rng(42)
        image = rng.integers(30, 230, (200, 200), dtype=np.uint8)
        frame = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        dest = np.float32([[0, 0], [99, 0], [99, 99], [0, 99]])
        corners = dest + np.float32([40, 40])
        H = cv2.getPerspectiveTransform(corners, dest)
        edges = np.linspace(0, 99, 9)
        centers = (edges[:-1] + edges[1:]) / 2
        g = dict(source_points=corners, corners=corners, destination_points=dest,
                 homography_matrix=H, inverse_homography_matrix=np.linalg.inv(H),
                 warp_width=100, warp_height=100, grid_rows=8, grid_columns=8,
                 row_centers=centers, column_centers=centers,
                 row_boundaries=edges, column_boundaries=edges)
        old = rng.uniform(42, 137, (132, 1, 2)).astype(np.float32)
        tracker = tracking.IntegratedT2T4Tracker()
        tracker.initialized = True
        tracker.tracking_data = dict(g, prev_gray=image, prev_points=old)
        tracker.last_detection_frame = 0
        motion = np.array([[1., 0., 8.], [0., 1., 3.], [0., 0., 1.]])
        new = cv2.perspectiveTransform(old, motion)
        mask = np.arange(132) < 92  # 69.697%, as in the actual CSV
        moved = cv2.warpPerspective(frame, motion, (200, 200))
        detected = tracking.update_t2_tracking_geometry(g, motion)
        detected["source_points"] = detected["corners"]
        return tracker, old, new, motion, mask, moved, detected

    def run_candidate(self, *, anchor=True, same_paper=True):
        t, old, new, H, mask, frame, detected = self.make_tracker()
        if not same_paper:
            frame = np.random.default_rng(9).integers(0, 255, frame.shape, dtype=np.uint8)
        with patch.object(tracking, "track_points", return_value=(old, new)), \
             patch.object(tracking, "estimate_homography", return_value=(H, mask)), \
             patch.object(t, "_detect", return_value=detected if anchor else None):
            return t.update(frame)

    def test_marginal_ratio_with_anchor_and_same_paper(self):
        result = self.run_candidate()
        self.assertTrue(result["tracking_good"])
        self.assertEqual(result["drift_check"], "MARGINAL_CONFIRMED")
        self.assertAlmostEqual(result["inlier_ratio"], 92/132)

    def test_marginal_ratio_without_anchor_is_rejected(self):
        self.assertFalse(self.run_candidate(anchor=False)["tracking_good"])

    def test_marginal_ratio_with_unrelated_paper_is_rejected(self):
        self.assertFalse(self.run_candidate(same_paper=False)["tracking_good"])

    def test_periodic_anchor_cannot_replace_good_lk_with_shifted_grid(self):
        t, old, new, H, mask, frame, detected = self.make_tracker()
        t.total_frames = 59
        wrong = dict(detected, source_points=detected["source_points"] + [4., 0.])
        with patch.object(tracking, "track_points", return_value=(old, new)), \
             patch.object(tracking, "estimate_homography", return_value=(H, np.ones(len(new), bool))), \
             patch.object(t, "_detect", return_value=wrong):
            result = t.update(frame)
        self.assertTrue(result["tracking_good"])
        self.assertEqual(result["drift_check"], "APPEARANCE_REJECTED")
        np.testing.assert_allclose(t.get_geometry()["corners"], detected["corners"], atol=1e-4)

    def test_periodic_anchor_accepts_matching_grid(self):
        t, old, new, H, mask, frame, detected = self.make_tracker()
        t.total_frames = 59
        with patch.object(tracking, "track_points", return_value=(old, new)), \
             patch.object(tracking, "estimate_homography", return_value=(H, np.ones(len(new), bool))), \
             patch.object(t, "_detect", return_value=detected):
            result = t.update(frame)
        self.assertTrue(result["tracking_good"])
        self.assertEqual(result["drift_check"], "CORRECTED")
