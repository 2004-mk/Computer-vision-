import unittest
from copy import deepcopy
import numpy as np

from src.T5.ar_state import ARSessionGate
from src.T5.integration import ARPipeline
from src.T5.overlay import AROverlayBuilder
from test_ar_state import geometry, output, moving, solution
from test_integration import FakeRuntime


def preview():
    p = solution()
    p["partial"] = True
    p["matrix"][-1, -1] = "?"
    p["confirmed_cells"] = 63
    p["results"].append(dict(word="BBB", found=False, status="pending", matches=[]))
    return p


def reading(i, partial):
    return output(i, state="READ", solution=None, solution_valid=False,
                  partial_solution=partial, search_status="WAITING_FOR_STABILITY",
                  recognition_status="RESULT_ACCEPTED", recognition_accepted=True)


class PartialGateTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(42).integers(50, 220, (128, 128), dtype=np.uint8)
        self.gate = ARSessionGate(align=lambda frame, _: frame)

    def test_partial_to_full_without_reset(self):
        first = self.gate.update(self.image, reading(1, preview()), 1.)
        self.assertEqual(first.status, "PARTIAL_VERIFIED")
        second = self.gate.update(self.image, output(2), 1.03)
        self.assertEqual(second.status, "VERIFIED")
        self.assertFalse(second.request_redetection)
        self.assertFalse(second.solution.get("partial", False))

    def test_changed_unknown_cells_do_not_reset(self):
        self.gate.update(self.image, reading(1, preview()), 1.)
        p = preview()
        p["matrix"][-1, -1] = "A"
        p["matrix"][-1, -2] = "?"
        r = self.gate.update(self.image, reading(2, p), 1.03)
        self.assertEqual(r.status, "PARTIAL_VERIFIED")
        self.assertFalse(r.request_redetection)

    def test_new_picture_is_not_accepted(self):
        self.gate.update(self.image, reading(1, preview()), 1.)
        other = np.random.default_rng(123).integers(50, 220, self.image.shape, dtype=np.uint8)
        self.assertIsNone(self.gate.update(other, reading(2, preview()), 1.03).solution)

    def test_revoked_evidence_is_hidden(self):
        self.gate.update(self.image, reading(1, preview()), 1.)
        r = self.gate.update(self.image, reading(2, None), 1.03)
        self.assertIsNone(r.solution)
        self.assertEqual(r.status, "WAIT_FRESH_READING")

    def test_preview_remains_during_good_motion(self):
        self.gate.update(self.image, reading(1, preview()), 1.)
        r = self.gate.update(self.image, moving(2), 1.03)
        self.assertEqual(r.status, "PARTIAL_TRACKING_VERIFIED")

    def test_rendered_paths_cannot_contain_unknown_cells(self):
        p = preview()
        p["matrix"][0, 0] = "?"
        with self.assertRaises(ValueError):
            AROverlayBuilder().build(geometry(), p, session_id=1)

    def test_partial_pipeline_draws_only_confirmed_words(self):
        runtime = FakeRuntime()
        pipeline = ARPipeline(["AAA", "BBB"], runtime=runtime, backend="numpy")
        frame = np.repeat(self.image[..., None], 3, axis=2)
        for i in range(1, 4):
            runtime.next = reading(i, preview())
            r = pipeline.update(frame, i*.033)
        self.assertEqual(r.status, "PARTIAL_VERIFIED")
        self.assertEqual(r.overlay_builds, 1)
        self.assertEqual([w.status for w in r.words], ["exact", "pending"])
        self.assertFalse(np.array_equal(r.image, frame))
        runtime.next = reading(4, preview())
        self.assertEqual(pipeline.update(frame, .132).overlay_builds, 1)
        pipeline.close()

    def test_periodic_identity_recheck_is_hidden_then_restored(self):
        self.gate.update(self.image, reading(1, preview()), 1.)
        changed = self.image.copy()
        changed[:32] = 100
        r = self.gate.update(changed, moving(2, periodic_anchor_check=True), 1.03)
        self.assertEqual(r.status, "ANCHOR_RECHECK")
        self.assertIsNone(r.solution)
        self.assertFalse(r.request_redetection)
        r = self.gate.update(self.image, moving(3), 1.06)
        self.assertEqual(r.status, "PARTIAL_TRACKING_VERIFIED")

    def test_periodic_recheck_cannot_hide_persistent_identity_failure(self):
        self.gate.update(self.image, reading(1, preview()), 1.)
        changed = self.image.copy()
        changed[:32] = 100
        r = self.gate.update(changed, moving(2, periodic_anchor_check=True), 1.03)
        self.assertEqual(r.status, "ANCHOR_RECHECK")
        r = self.gate.update(changed, moving(3), 1.06)
        self.assertTrue(r.request_redetection)
        self.assertIsNone(r.solution)
