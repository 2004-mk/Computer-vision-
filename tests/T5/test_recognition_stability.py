"""Pure NumPy checks plus optional actual T4 integration."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("recognition_stability", ROOT/"src/T4/recognition_stability.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cell_consensus, ShortGapVotes = module.cell_consensus, module.ShortGapVotes

class EvidenceTests(unittest.TestCase):
    def test_unknowns_abstain_but_support_required(self):
        self.assertEqual(cell_consensus(list("AAAA???"))[0], "A")
        self.assertEqual(cell_consensus(list("AAA????"))[0], "?")
        self.assertEqual(cell_consensus(list("AAAAB??"))[0], "A")
        self.assertEqual(cell_consensus(list("AAAABB?"))[0], "?")
        self.assertEqual(cell_consensus(list("???????"))[0], "?")

    def test_vote_window_needs_five_observations(self):
        self.assertEqual(cell_consensus(list("AAAA"))[0], "?")

    def setUp(self):
        self.image = np.random.default_rng(42).integers(50,220,(128,128),dtype=np.uint8)
        self.guard = ShortGapVotes()
        self.guard.remember(self.image, 1)

    def test_resume_same_grid(self):
        self.assertTrue(self.guard.pause(1.,1))
        self.assertTrue(self.guard.resume(self.image, 1.4,1))
        self.assertIsNone(self.guard.paused_at)

    def test_resume_lighting(self):
        self.guard.pause(1.,1)
        self.assertTrue(self.guard.resume((self.image*.7+40).astype(np.uint8),1.2,1))

    def test_replacement_drops_votes(self):
        self.guard.pause(1.,1)
        other = np.random.default_rng(43).integers(50,220,(128,128),dtype=np.uint8)
        self.assertFalse(self.guard.resume(other,1.3,1))
        self.assertIsNone(self.guard.reference)

    def test_expired_gap_drops_votes(self):
        self.guard.pause(1.,1)
        # Repeated unstable frames must not extend the allowed time.
        self.guard.pause(2.,1)
        self.assertFalse(self.guard.resume(self.image,2.6,1))

    def test_other_session_drops_votes(self):
        self.guard.pause(1.,1)
        self.assertFalse(self.guard.resume(self.image,1.3,2))

    def test_blank_reference_rejected(self):
        guard = ShortGapVotes()
        blank = np.zeros_like(self.image)
        guard.remember(blank,1)
        guard.pause(1.,1)
        self.assertFalse(guard.resume(blank,1.1,1))

    @unittest.skipUnless(importlib.util.find_spec("cv2"),"OpenCV unavailable")
    def test_actual_temporal_voter(self):
        from src.T4.runtime import TemporalVoter, MatrixStabilityMonitor
        voter = TemporalVoter()
        for letter in "AAAA???":
            matrix = np.full((10,10),"B")
            matrix[0,0] = letter
            self.assertTrue(voter.add_matrix(matrix))
        consensus, _ = voter.get_consensus()
        self.assertEqual(consensus[0,0],"A")
        monitor = MatrixStabilityMonitor()
        incomplete = consensus.copy()
        incomplete[0,0] = "?"
        for _ in range(3):
            self.assertFalse(monitor.update(incomplete))
        for _ in range(2):
            self.assertFalse(monitor.update(consensus))
        self.assertTrue(monitor.update(consensus))

    @unittest.skipUnless(importlib.util.find_spec("cv2"),"OpenCV unavailable")
    def test_actual_runtime_preserve_flag(self):
        from src.T4 import T4StatefulRuntime
        runtime = T4StatefulRuntime(["AAA"])
        try:
            runtime.temporal.voter.add_matrix(np.full((8,8),"A"))
            runtime.was_stable = True
            runtime.handle_instability(preserve_votes=True)
            self.assertEqual(runtime.temporal.voter.get_frame_count(),1)
            runtime.was_stable = True
            runtime.handle_instability()
            self.assertEqual(runtime.temporal.voter.get_frame_count(),0)
        finally:
            runtime.close()
