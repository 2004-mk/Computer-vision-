import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from src.T5.integration import ARPipeline, filter_occluded_points, palette_for
from src.T5.ar_state import ARSessionGate
from test_ar_state import geometry, output, moving
from test_occlusion import sample

ROOT=Path(__file__).resolve().parents[2]


class FakeRuntime:
    """Only replaces T4 for deterministic integration testing."""
    def __init__(self):
        self.tracker=SimpleNamespace(tracking_data=None,initialized=True)
        self.state_controller=SimpleNamespace(machine=SimpleNamespace(reset=lambda:None))
        self.next=None
        self.mask=None
        self.pause=False
        self.losses=0
        self.closed=False

    def update(self, frame, normalize_lighting=False, occlusion_provider=None):
        out=self.next
        self.mask,self.pause=None,False
        if out.geometry_valid and out.tracking_good:
            self.tracker.tracking_data={"prev_points":np.array([[[40.,40.]],[[10.,10.]]])}
            self.mask,self.pause=occlusion_provider(frame,out.geometry,out.session_id)
            if self.pause:
                out.solution=None;out.solution_valid=False;out.frame_stable=False
                out.state="READ";out.recognition_status="AR Occlusion: Reading Deferred"
        return out

    def handle_tracking_loss(self): self.losses+=1
    def close(self): self.closed=True


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        # Use textured random pattern; ground truth word layout is synthetic.
        self.rng=np.random.default_rng(42)
        self.image=np.repeat(self.rng.integers(30,230,(128,128),dtype=np.uint8)[...,None],3,axis=2)
        self.runtime=FakeRuntime()
        self.pipeline=ARPipeline(["AAA"],runtime=self.runtime,backend="numpy")

    def step(self, out, frame=None):
        self.runtime.next=out
        return self.pipeline.update(self.image if frame is None else frame,out.frame_id*.033)

    def lock(self):
        for i in range(1,4): r=self.step(output(i))
        self.assertEqual(r.overlay_builds,1)
        self.assertTrue(r.words)
        return r

    def test_auto_reference_and_cache(self):
        self.assertEqual(self.step(output(1)).status,"WAIT_CLEAN_REFERENCE")
        self.assertEqual(self.step(output(2)).status,"WAIT_CLEAN_REFERENCE")
        r=self.step(output(3))
        self.assertEqual(r.overlay_builds,1)
        r=self.step(output(4))
        self.assertEqual(r.overlay_builds,1)
        self.assertTrue(r.words)
        self.assertFalse(np.array_equal(r.image,self.image))

    def test_current_pose_and_cache(self):
        self.lock()
        shifted=np.zeros((128,148,3),np.uint8)
        shifted[:,10:138]=self.image
        r=self.step(moving(4,geometry=geometry(10)),shifted)
        self.assertEqual(r.status,"TRACKING_VERIFIED")
        self.assertEqual(r.overlay_builds,1)
        self.assertEqual(self.runtime.mask.shape,(128,128))
        self.assertLess(float(r.occlusion),.01)

    def test_occlusion_pauses_t4_and_masks_in_current_frame(self):
        self.lock()
        frame=self.image.copy()
        frame[3:28,15:42]=[110,150,205]
        r=self.step(output(4),frame)
        self.assertTrue(self.runtime.pause)
        self.assertGreater(self.runtime.mask[10,20],0)
        self.assertTrue(r.words)
        np.testing.assert_array_equal(r.image[6:19,16:29],frame[6:19,16:29])
        self.assertEqual(r.overlay_builds,1)

    def test_loss_invalidates_and_recovery(self):
        self.lock()
        r=self.step(moving(4,geometry_valid=False))
        self.assertTrue(r.redetected)
        self.assertFalse(r.words)
        np.testing.assert_array_equal(r.image,self.image)
        self.assertIsNone(self.pipeline.detector.reference)
        self.assertIsNone(self.pipeline.gate.solution)
        self.assertEqual(self.runtime.losses,1)
        self.assertFalse(self.runtime.tracker.initialized)
        for i in range(5,8): r=self.step(output(i,session_id=2))
        self.assertTrue(r.words)
        self.assertEqual(r.overlay_builds,2)

    def test_replacement_same_session_hides(self):
        self.lock()
        other=np.repeat(self.rng.integers(30,230,(128,128),dtype=np.uint8)[...,None],3,axis=2)
        r=self.step(moving(4),other)
        self.assertTrue(r.redetected)
        self.assertFalse(r.words)
        np.testing.assert_array_equal(r.image,other)

    def test_filter_points(self):
        pts=np.array([[[40.,40.]],[[10.,10.]]],np.float32)
        m=np.zeros((128,128),bool);m[30:50,30:50]=True
        np.testing.assert_array_equal(filter_occluded_points(pts,geometry(),m),pts[1:])

    def test_consistent_reading_while_consensus_rebuilds(self):
        gate=ARSessionGate(align=lambda frame,g:frame)
        im=self.image[...,0]
        self.assertIsNotNone(gate.update(im,output(),1).solution)
        raw=np.full((8,8),"A");raw[0,0]="?"
        o=moving(2,search_status="WAITING_FOR_STABILITY",reading_matrix=raw,recognition_status="RESULT_ACCEPTED")
        self.assertIsNotNone(gate.update(im,o,1.03).solution)
        raw[1,1]="B"
        o=moving(3,search_status="WAITING_FOR_STABILITY",reading_matrix=raw,recognition_status="RESULT_ACCEPTED")
        self.assertIsNotNone(gate.update(im,o,1.06).solution)
        raw[1,2]="B"
        o=moving(4,search_status="WAITING_FOR_STABILITY",reading_matrix=raw,recognition_status="RESULT_ACCEPTED")
        self.assertIsNone(gate.update(im,o,1.09).solution)

    def test_render_survives_consensus_and_anchor(self):
        self.lock()
        shifted = np.zeros((128,148,3), np.uint8)
        shifted[:,10:138] = self.image
        for i in range(4, 9):
            r = self.step(moving(i, geometry=geometry(10), full_detection=(i==6),
                    periodic_anchor_check=(i==6), search_status="WAITING_FOR_STABILITY",
                    recognition_status="WORKER_BUSY"), shifted)
            self.assertTrue(r.words)
            self.assertEqual(r.overlay_builds, 1)
            self.assertFalse(r.redetected)
            self.assertFalse(np.array_equal(r.image, shifted))
        self.assertGreater(r.render_corners[0,0], 0.)

    def test_palette_more_than_ten_words(self):
        colors=palette_for(24)
        self.assertEqual(len(set(colors)),24)

    @unittest.skipUnless(importlib.util.find_spec("cv2"),"OpenCV unavailable")
    def test_actual_status_bar(self):
        from src.T5.status_bar import draw_status
        r=self.lock()
        view=draw_status(r,["AAA","MISSING"],15.,mirror=True,debug=True)
        self.assertEqual(view.shape,r.image.shape)
        self.assertEqual(view.dtype,np.uint8)


class IntegrationPatchTests(unittest.TestCase):
    def test_guarded_patch_and_idempotence(self):
        sys.path.insert(0,str(ROOT/"notebooks/T5"))
        from apply_t5_integration_patch import apply_integration_patch
        backup=ROOT/"src/T4/runtime.py.t5-original"
        source=(backup if backup.exists() else ROOT/"src/T4/runtime.py").read_bytes()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"runtime.py";p.write_bytes(source)
            self.assertIn("enabled",apply_integration_patch(p))
            self.assertIn("already",apply_integration_patch(p))
            self.assertEqual(p.with_suffix(".py.t5-original").read_bytes(),source)
            compile(p.read_text(),str(p),"exec")

    @unittest.skipUnless(importlib.util.find_spec("cv2"),"OpenCV unavailable")
    def test_actual_t4_callback_mask(self):
        from src.T4 import T4StatefulRuntime
        runtime=T4StatefulRuntime(["AAA"])
        try:
            g=geometry()
            # Fake raw tracking output only; execute actual T4 update.
            runtime.tracker.initialized=True
            runtime.tracker.update=lambda f:dict(tracking_good=True,geometry_valid=True,
                full_detection=False,reason="Tracking Good",initialized=True,blur_score=200.,
                motion_score=0.,stable=True)
            runtime.tracker.get_geometry=lambda:g
            seen=[]
            def provider(frame,geo,session):
                seen.append((frame,geo,session))
                mask=np.zeros((128,128),np.uint8);mask[:16]=255
                return mask,True
            image=sample()
            out=runtime.update(image,occlusion_provider=provider)
            self.assertIs(seen[0][0],image)
            self.assertIs(seen[0][1],g)
            self.assertAlmostEqual(out.occlusion_ratio,.125)
            self.assertFalse(out.frame_stable)
        finally:
            runtime.close()
