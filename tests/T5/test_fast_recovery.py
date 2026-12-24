"""Deterministic recovery safety tests; actual ORB test requires OpenCV."""
from copy import deepcopy
import importlib.util
import unittest
import numpy as np

from src.T5.recovery import FastRecovery, cell_agreement, identity_ok, geometry_after_motion
from src.T5.integration import ARPipeline, _offline_align
from src.T5.projection import project_points
from test_ar_state import geometry, output, moving
from test_integration import FakeRuntime


class RecoveryTests(unittest.TestCase):
    def test_new_pose_not_old_pose(self):
        old = geometry()
        motion = np.array([[1.1,.04,21.],[-.03,.96,14.],[.0002,.0001,1.]])
        new = geometry_after_motion(old,motion)
        np.testing.assert_allclose(new["corners"],project_points(motion,old["corners"]),atol=1e-5)
        np.testing.assert_allclose(project_points(new["homography_matrix"],new["corners"]),
                                   old["destination_points"],atol=1e-5)
        np.testing.assert_array_equal(new["row_centers"],old["row_centers"])
        self.assertFalse(np.array_equal(new["corners"],old["corners"]))

    def test_identity_rejects_one_changed_cell(self):
        a = np.random.default_rng(42).integers(20,230,(64,24,24),dtype=np.uint8)
        b = (a.astype(float)*.7+35).astype(np.uint8)
        self.assertTrue(identity_ok(a,b))
        b[31] = np.rot90(b[31])
        self.assertFalse(identity_ok(a,b))

    def test_blank_or_missing_cell_rejected(self):
        a = np.random.default_rng(42).integers(20,230,(64,24,24),dtype=np.uint8)
        b = a.copy(); b[3] = 100
        self.assertIsNone(cell_agreement(a,b))
        self.assertFalse(identity_ok(a,b))

    def test_armed_cache_expires(self):
        r = FastRecovery()
        r.key = {"verified":True}
        r.arm(1.)
        self.assertTrue(r.active(2.))
        r.arm(3.)
        self.assertFalse(r.active(5.1))
        self.assertIsNone(r.key)


class OfflineRecovery(FastRecovery):
    """Simulates a successful or rejected ORB proposal; no camera or fake poses in live code."""
    def capture(self,frame,g,gate,detector,overlay,timestamp):
        self.key = dict(solution=deepcopy(gate.solution),reference=deepcopy(gate.reference),
                        layout=gate.layout,occlusion_reference=detector.reference.copy(),
                        occlusion_layout=detector.layout,overlay=overlay,
                        image=_offline_align(frame,g))
    def propose(self,frame,timestamp):
        g = geometry(10)
        return g if self.verify(frame,g) else None
    def verify(self,frame,g):
        return np.array_equal(self.key["image"],_offline_align(frame,g))


class PipelineRecoveryTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        self.image=np.repeat(rng.integers(30,230,(128,128),dtype=np.uint8)[...,None],3,axis=2)
        self.runtime=FakeRuntime()
        self.pipeline=ARPipeline(["AAA"],runtime=self.runtime,backend="numpy")
        self.pipeline.recovery=OfflineRecovery()
        def seed(frame,g):
            self.runtime.tracker.initialized=True
            return True
        self.runtime.tracker.recover_from_geometry=seed

    def step(self,out,frame=None):
        self.runtime.next=out
        return self.pipeline.update(self.image if frame is None else frame,out.frame_id*.033)

    def lock_and_lose(self):
        for i in range(1,4): r=self.step(output(i))
        self.assertTrue(r.words)
        self.assertIsNotNone(self.pipeline.recovery.key)
        r=self.step(moving(4,geometry_valid=False))
        self.assertFalse(r.words)
        np.testing.assert_array_equal(r.image,self.image)
        self.assertIsNotNone(self.pipeline.recovery.lost_at)

    def test_recovers_without_new_recognition_or_overlay_build(self):
        self.lock_and_lose()
        shifted=np.zeros((128,148,3),np.uint8)
        shifted[:,10:138]=self.image
        o=moving(5,session_id=2,geometry=geometry(10),frame_stable=True,
                 recognition_status="JOB_SUBMITTED")
        r=self.step(o,shifted)
        self.assertEqual(r.status,"FAST_RECOVERED")
        self.assertEqual(r.recovery_status,"VERIFIED")
        self.assertFalse(o.solution_valid)
        self.assertTrue(r.words)
        self.assertEqual(r.overlay_builds,1)
        np.testing.assert_allclose(r.render_corners,geometry(10)["corners"],atol=1e-4)
        self.assertFalse(np.array_equal(r.image,shifted))

    def test_replacement_does_not_restore(self):
        self.lock_and_lose()
        other=np.zeros((128,148,3),np.uint8)
        o=moving(5,session_id=2,geometry=geometry(10),frame_stable=True,
                 recognition_status="JOB_SUBMITTED",full_detection=True)
        r=self.step(o,other)
        self.assertFalse(r.words)
        self.assertIsNone(self.pipeline.recovery.key)
        np.testing.assert_array_equal(r.image,other)

    def test_manual_reset_discards_key(self):
        self.lock_and_lose()
        self.pipeline.reset()
        self.assertIsNone(self.pipeline.recovery.key)

    @unittest.skipUnless(importlib.util.find_spec("cv2"),"OpenCV unavailable")
    def test_actual_keyframe_matching_translation(self):
        import cv2 as cv
        from types import SimpleNamespace
        # High-texture planar target, sufficiently distributed matched keypoints.
        base=np.random.default_rng(54).integers(25,230,(400,400),dtype=np.uint8)
        gray=np.full((640,800),240,np.uint8)
        gray[100:500,150:550]=base
        frame=cv.cvtColor(gray,cv.COLOR_GRAY2BGR)
        dest=np.array([[0,0],[399,0],[399,399],[0,399]],np.float32)
        corners=dest+[150,100]
        H=cv.getPerspectiveTransform(corners.astype(np.float32),dest)
        edges=np.arange(9)*50.
        g=dict(corners=corners.astype(np.float32),destination_points=dest,
               homography_matrix=H,inverse_homography_matrix=np.linalg.inv(H),
               grid_rows=8,grid_columns=8,warp_width=400,warp_height=400,
               row_centers=edges[:-1]+25,column_centers=edges[:-1]+25,
               row_boundaries=edges,column_boundaries=edges)
        from src.T5.ar_state import _layout
        gate=SimpleNamespace(solution={"matrix":np.full((8,8),"A")},reference=(None,None),layout=_layout(g))
        det=SimpleNamespace(reference=np.zeros((128,128,3)),layout=None)
        r=FastRecovery()
        r.capture(frame,g,gate,det,None,1.)
        self.assertIsNotNone(r.key)
        # Integer translation aligned to ORB pyramid resolution.
        motion=np.array([[1.,0.,32.],[0.,1.,16.],[0.,0.,1.]])
        moved=cv.warpPerspective(frame,motion,(800,640),borderValue=(240,240,240))
        r.arm(1.1)
        found=r.propose(moved,1.3)
        self.assertIsNotNone(found)
        np.testing.assert_allclose(found["corners"],corners+[32,16],atol=2.)
        from src.T4.runtime import IntegratedT2T4Tracker
        tracker=IntegratedT2T4Tracker()
        self.assertTrue(tracker.recover_from_geometry(moved,found))
        self.assertTrue(tracker.initialized)
