import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from src.T5.ar_state import ARSessionGate, aligned_grid
from src.T5.overlay import AROverlayBuilder
from src.T5.pose_smoothing import PoseSmoother
from src.T5.projection import ARProjector

ROOT = Path(__file__).resolve().parents[2]


def geometry(dx=0):
    dest = np.array([[0,0],[127,0],[127,127],[0,127]], float)
    inverse = np.array([[1,0,dx],[0,1,0],[0,0,1.]], float)
    edges = np.arange(9)*16.
    centers = edges[:-1]+8
    return dict(corners=dest+[dx,0], destination_points=dest,
                homography_matrix=np.linalg.inv(inverse), inverse_homography_matrix=inverse,
                grid_rows=8, grid_columns=8, warp_width=128, warp_height=128,
                row_centers=centers, column_centers=centers, row_boundaries=edges, column_boundaries=edges)


def solution():
    matrix = np.full((8,8), "A")
    return dict(rows=8, cols=8, matrix=matrix, results=[
        dict(word="AAA", found=True, status="exact", matches=[dict(cells=[[0,0],[0,1],[0,2]])])])


def output(i=1, **kw):
    data = dict(session_id=1, frame_id=i, geometry_valid=True, tracking_good=True,
                frame_stable=True, full_detection=False, new_puzzle=False, state="TRACK",
                solution_valid=True, solution=solution(), geometry=geometry(),
                search_status="NOT_STARTED", recognition_status="JOB_SUBMITTED")
    data.update(kw)
    return SimpleNamespace(**data)


def moving(i=2, **kw):
    values = dict(solution_valid=False, solution=None, frame_stable=False, state="READ",
                  recognition_status="Excessive Motion", geometry=geometry(10))
    values.update(kw)
    return output(i, **values)


class ARStateTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(42).integers(50,220,(128,128),dtype=np.uint8)
        self.gate = ARSessionGate(align=lambda frame, geometry: frame)

    def start(self):
        self.assertEqual(self.gate.update(self.image, output(), 1).status, "VERIFIED")

    def test_motion_continues_with_verified_identity(self):
        self.start()
        self.assertEqual(self.gate.update(self.image, moving(), 1.03).status, "TRACKING_VERIFIED")
        self.assertIsNotNone(self.gate.update(self.image, moving(3), 1.06).solution)

    def test_illumination(self):
        self.start()
        changed = (self.image.astype(float)*.7+35).astype(np.uint8)
        self.assertIsNotNone(self.gate.update(changed, moving(), 1.03).solution)

    def test_replacement_same_session(self):
        self.start()
        other = np.random.default_rng(43).integers(50,220,(128,128),dtype=np.uint8)
        result = self.gate.update(other, moving(), 1.03)
        self.assertEqual(result.status, "IDENTITY_UNCERTAIN")
        self.assertTrue(result.request_redetection)
        self.assertIsNone(self.gate.update(self.image, output(3), 1.06).solution)

    def test_loss_and_recovery(self):
        self.start()
        self.assertIsNone(self.gate.update(self.image, moving(geometry_valid=False), 1.03).solution)
        self.assertIsNone(self.gate.update(self.image, output(3), 1.06).solution)
        self.assertIsNotNone(self.gate.update(self.image, output(4, session_id=2), 1.09).solution)

    def test_new_puzzle_confirmation(self):
        self.start()
        self.assertTrue(self.gate.update(self.image, moving(search_status="CONFIRMING_NEW_PUZZLE"), 1.03).request_redetection)

    def test_t4_new_session_waits_for_fresh_solution(self):
        self.start()
        r = self.gate.update(self.image, output(2, session_id=2, new_puzzle=True), 1.03)
        self.assertIsNone(r.solution)
        self.assertFalse(r.request_redetection)
        self.assertIsNotNone(self.gate.update(self.image, output(3, session_id=2), 1.06).solution)

    def test_contradiction_suspends_until_fresh(self):
        self.start()
        raw = np.full((8,8), "B")
        self.assertIsNone(self.gate.update(self.image, moving(search_status="WAITING_FOR_STABILITY",
            reading_matrix=raw, recognition_status="RESULT_ACCEPTED"), 1.03).solution)
        self.assertIsNone(self.gate.update(self.image, moving(3), 1.06).solution)
        self.assertIsNotNone(self.gate.update(self.image, output(4), 1.09).solution)

    def test_unfinished_consensus_does_not_hide_verified_solution(self):
        self.start()
        for i in range(2, 12):
            o = moving(i, search_status="WAITING_FOR_STABILITY", recognition_status="WORKER_BUSY")
            self.assertEqual(self.gate.update(self.image, o, 1 + .03*i).status, "TRACKING_VERIFIED")

    def test_periodic_anchor_is_not_tracking_loss(self):
        self.start()
        r = self.gate.update(self.image, moving(full_detection=True, periodic_anchor_check=True), 1.03)
        self.assertIsNotNone(r.solution)
        self.assertFalse(r.request_redetection)
        r = self.gate.update(self.image, moving(3, full_detection=True), 1.06)
        self.assertIsNone(r.solution)
        self.assertTrue(r.request_redetection)

    def test_periodic_anchor_still_checks_same_paper(self):
        self.start()
        other = np.random.default_rng(99).integers(50,220,(128,128),dtype=np.uint8)
        r = self.gate.update(other, moving(full_detection=True, periodic_anchor_check=True), 1.03)
        self.assertTrue(r.request_redetection)
        self.assertIsNone(r.solution)

    def test_fresh_conflicting_solution_always_hidden(self):
        self.start()
        changed = solution()
        changed["matrix"][0,0] = "B"
        r = self.gate.update(self.image, output(2, solution=changed), 1.03)
        self.assertEqual(r.status, "MATRIX_CHANGED")
        self.assertTrue(r.request_redetection)

    def test_no_solution_at_startup(self):
        self.assertIsNone(self.gate.update(self.image, moving(1), 1).solution)

    def test_layout_change(self):
        self.start()
        g = geometry()
        g["row_centers"] = g["row_centers"]+1
        self.assertEqual(self.gate.update(self.image, moving(geometry=g), 1.03).status, "GRID_LAYOUT_CHANGED")

    def test_time_gap_and_stale_frame(self):
        self.start()
        self.assertEqual(self.gate.update(self.image, moving(), 2).status, "TRACKING_GAP")
        self.gate.reset()
        self.start()
        self.assertEqual(self.gate.update(self.image, moving(1), 1.03).status, "STALE_FRAME")

    def test_gap_with_independently_verified_identity(self):
        self.start()
        r = self.gate.update(self.image, moving(), 2., verify_identity=lambda: True)
        self.assertEqual(r.status, "TRACKING_VERIFIED")
        self.assertFalse(r.request_redetection)

    def test_noisy_reading_can_resume_without_full_ocr(self):
        self.start()
        raw = np.full((8, 8), "A")
        raw[0, :2] = "B"  # two noisy cells: not a confirmed new puzzle
        r = self.gate.update(self.image, moving(search_status="WAITING_FOR_STABILITY",
            reading_matrix=raw, recognition_status="RESULT_ACCEPTED"), 1.03)
        self.assertIsNone(r.solution)
        r = self.gate.update(self.image, moving(3), 1.06, verify_identity=lambda: True)
        self.assertEqual(r.status, "TRACKING_VERIFIED")

    def test_strong_contradiction_cannot_be_cleared_by_visual_callback(self):
        self.start()
        raw = np.full((8, 8), "B")
        r = self.gate.update(self.image, moving(search_status="WAITING_FOR_STABILITY",
            reading_matrix=raw, recognition_status="RESULT_ACCEPTED"), 1.03, verify_identity=lambda: True)
        self.assertIsNone(r.solution)
        self.assertIsNone(self.gate.update(self.image, moving(3), 1.06,
            verify_identity=lambda: True).solution)

    def test_partial_occlusion_and_blank(self):
        self.start()
        image = self.image.copy()
        image[:16] = 100
        self.assertIsNotNone(self.gate.update(image, moving(), 1.03).solution)
        self.assertTrue(self.gate.update(np.zeros_like(image), moving(3), 1.06).request_redetection)

    def test_real_t2_grid_visual_identity(self):
        from PIL import Image, ImageEnhance
        paths = sorted((ROOT/"outputs/t2/real_world_geometry").glob("T*/warped_color.png"))
        self.assertEqual(len(paths), 10)
        images = [Image.open(p).convert("L").resize((128,128), Image.Resampling.BILINEAR) for p in paths]
        first = np.asarray(images[0])
        self.assertIsNotNone(self.gate.update(first, output(), 1).solution)
        for i, image in enumerate(images[1:], 2):
            self.assertIsNotNone(self.gate.update(np.asarray(image), moving(i), 1+i*.03).solution)
        dark = np.asarray(ImageEnhance.Brightness(images[0]).enhance(.75))
        self.assertIsNotNone(self.gate.update(dark, moving(11), 1.33).solution)
        # Reorder 16x16 textured patches to simulate an unrelated layout.
        patches = first.reshape(8,16,8,16).transpose(0,2,1,3).reshape(64,16,16)
        perm = np.random.default_rng(42).permutation(64)
        different = patches[perm].reshape(8,8,16,16).transpose(0,2,1,3).reshape(128,128)
        self.assertTrue(self.gate.update(different, moving(12), 1.36).request_redetection)

    def test_invalid_pose(self):
        self.start()
        g = geometry()
        g["homography_matrix"] = np.zeros((3,3))
        self.assertEqual(self.gate.update(self.image, moving(geometry=g), 1.03).status, "INVALID_GEOMETRY")

    def test_cache_and_dynamic_render(self):
        self.start()
        builder, smoother = AROverlayBuilder(), PoseSmoother(backend="numpy")
        projector = ARProjector(backend="numpy")
        frame = np.full((170,180,3),200,np.uint8)
        first = output(2)
        second = moving(3, geometry=geometry(25))
        renders = []
        for o,t in ((first,1.03),(second,1.06)):
            decision = self.gate.update(self.image,o,t)
            overlay = builder.build(o.geometry,decision.solution,session_id=o.session_id)
            pose = smoother.update(o.geometry,t,session_id=o.session_id)
            renders.append(projector.render(frame,overlay,pose))
        self.assertEqual(builder.build_count,1)
        self.assertEqual(builder.cache_hits,1)
        self.assertFalse(np.array_equal(*renders))

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV unavailable")
    def test_opencv_alignment_translation(self):
        import cv2 as cv
        frame = cv.cvtColor(self.image, cv.COLOR_GRAY2BGR)
        shifted = np.zeros((128,148,3),np.uint8)
        shifted[:,10:138] = frame
        np.testing.assert_array_equal(aligned_grid(frame,geometry()), aligned_grid(shifted,geometry(10)))
        gate = ARSessionGate()
        self.assertIsNotNone(gate.update(frame,output(),1).solution)
        self.assertIsNotNone(gate.update(shifted,moving(),1.03).solution)


class PatchTests(unittest.TestCase):
    def test_patch_exact_and_idempotent(self):
        spec = importlib.util.spec_from_file_location("patch", ROOT/"tests/fixtures/legacy/apply_t5_tracking_patch.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        source = (ROOT / "tests/fixtures/legacy/t4_runtime_before_patches.txt").read_bytes()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"runtime.py"
            path.write_bytes(source)
            if module.NEW not in source.decode().replace("\r\n","\n"):
                self.assertIn("enabled",module.apply_patch(path))
                self.assertEqual(path.with_suffix(".py.t5-original").read_bytes(),source)
            self.assertEqual(module.apply_patch(path),"Already patched")
            self.assertIn(b"points=good_old[inlier_mask]",path.read_bytes())
            path.write_text("x = 1")
            with self.assertRaises(RuntimeError):
                module.apply_patch(path)
            self.assertEqual(path.read_text(),"x = 1")
