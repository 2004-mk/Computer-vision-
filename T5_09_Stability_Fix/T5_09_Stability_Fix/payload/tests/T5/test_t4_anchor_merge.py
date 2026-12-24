"""Integration with the teammate's actual T4 tracker (OpenCV required)."""
import importlib.util
import unittest
import numpy as np
from test_ar_state import geometry

@unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV unavailable")
class T4AnchorTests(unittest.TestCase):
    def test_spatial_distribution(self):
        from src.T4.runtime import spatial_distribution_ok, evaluate_tracking_quality
        corners = np.array([[0,0],[200,0],[200,200],[0,200]], np.float32)
        spread = np.array([(x,y) for x in range(20,181,20) for y in range(20,181,20)], np.float32)
        cluster = spread * .1
        self.assertTrue(spatial_distribution_ok(spread,corners))
        self.assertFalse(spatial_distribution_ok(cluster,corners))
        self.assertTrue(evaluate_tracking_quality(np.eye(3),81,81,1.,0.,spread,corners)[0])
        self.assertFalse(evaluate_tracking_quality(np.eye(3),81,81,1.,0.,cluster,corners)[0])

    def test_bounded_correction_preserves_canonical_geometry(self):
        from src.T4.runtime import IntegratedT2T4Tracker
        g = geometry()
        truth = g["corners"] + [4,3]
        anchor = dict(source_points=np.roll(truth,1,axis=0),grid_rows=8,grid_columns=8)
        updated, drift = IntegratedT2T4Tracker.correct_drift(g,anchor)
        self.assertAlmostEqual(drift,5.)
        np.testing.assert_allclose(updated["corners"],truth,atol=1e-5)
        np.testing.assert_allclose(updated["homography_matrix"] @ updated["inverse_homography_matrix"],np.eye(3),atol=1e-8)
        np.testing.assert_array_equal(updated["row_centers"],g["row_centers"])
        self.assertIsNone(IntegratedT2T4Tracker.correct_drift(g,dict(anchor,source_points=truth+100))[0])
        self.assertIsNone(IntegratedT2T4Tracker.correct_drift(g,dict(anchor,grid_rows=9))[0])

    def test_runtime_exposes_periodic_anchor_metadata(self):
        from src.T4 import T4StatefulRuntime
        runtime = T4StatefulRuntime(["AAA"])
        try:
            g = geometry()
            runtime.tracker.initialized = True
            runtime.tracker.update = lambda f: dict(tracking_good=True,geometry_valid=True,
                initialized=True,full_detection=True,drift_check="CORRECTED",reason="Tracking Good",
                blur_score=200.,motion_score=0.,stable=True)
            runtime.tracker.get_geometry = lambda: g
            result = runtime.update(np.full((128,128,3),200,np.uint8))
            self.assertTrue(result.full_detection)
            self.assertTrue(result.periodic_anchor_check)
        finally:
            runtime.close()
