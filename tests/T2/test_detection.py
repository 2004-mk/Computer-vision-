import importlib.util
import unittest
from pathlib import Path

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV unavailable")
class DetectionTests(unittest.TestCase):
    def test_blank_and_text_rejected(self):
        import cv2
        from src.T2.detection import detect_grid
        blank = np.full((720, 1280, 3), 255, np.uint8)
        self.assertIsNone(detect_grid(blank))
        cv2.putText(blank, "NOT A WORD SEARCH", (80, 350),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
        self.assertIsNone(detect_grid(blank))

    def test_rectify_known_quadrilateral(self):
        from src.T2.detection import warp_binary
        from src.T2.geometry import project_points
        image = np.full((200, 300), 255, np.uint8)
        corners = np.array([[20, 10], [250, 25], [240, 180], [30, 170]], np.float32)
        warped, H, destination = warp_binary(image, corners, 220, 160)
        self.assertEqual(warped.shape, (160, 220))
        np.testing.assert_allclose(project_points(corners, H), destination, atol=1e-5)
        np.testing.assert_allclose(project_points(destination, np.linalg.inv(H)), corners, atol=1e-5)

    def test_recorded_baseline(self):
        import cv2
        from src.T2.detection import detect_grid
        from src.T2.geometry import build_cell_map, validate_t2_geometry
        root = Path(__file__).resolve().parents[2]
        frame = cv2.imread(str(root / "data/snapshots/live_testing/run_20261215_104936/T01_baseline_front.jpg"))
        self.assertIsNotNone(frame)
        geometry = detect_grid(frame)
        self.assertIsNotNone(geometry)
        self.assertEqual((geometry["grid_rows"], geometry["grid_columns"]), (10, 10))
        self.assertTrue(all(validate_t2_geometry(geometry)[0].values()))
        self.assertEqual(len(build_cell_map(geometry)), 100)
