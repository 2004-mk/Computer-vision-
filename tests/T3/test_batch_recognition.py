import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.T3.recognition import LetterReader
from src.T3.orientation import detect_orientation
from src.T2.geometry import build_neighbor_map


class BatchTests(unittest.TestCase):
    def test_chamfer_batch_matches_scalar_formula(self):
        random = np.random.default_rng(42)
        reader = LetterReader.__new__(LetterReader)
        templates = random.random((26, 32, 32)) > .7
        distances = random.random((26, 32, 32)).astype(np.float32)
        glyphs = (random.random((4, 32, 32)) > .8).astype(np.uint8) * 255
        glyph_distances = random.random((4, 32, 32)).astype(np.float32)
        reader.template_areas = templates.sum(axis=(1, 2)).astype(np.float32)
        reader.distance_columns = np.ascontiguousarray(distances.reshape(26, -1).T)
        reader.ink_columns = np.ascontiguousarray(templates.reshape(26, -1).T, dtype=np.float32)
        cv = SimpleNamespace(gemm=lambda a, b, *_: a @ b)
        with patch.dict(sys.modules, {"cv2": cv}), patch("src.T3.recognition._distance_to_ink",
                                                     side_effect=list(glyph_distances)):
            actual = reader._chamfer_scores(glyphs)
        expected = []
        for glyph, distance in zip(glyphs, glyph_distances):
            forward = distances[:, glyph >= 128].mean(axis=1)
            reverse = (distance * templates).sum(axis=(1, 2)) / reader.template_areas
            expected.append(1 / (1 + (forward + reverse) / 2))
        np.testing.assert_allclose(actual, expected, rtol=2e-6)

    def test_orientation_isolates_once_and_cancels(self):
        from src.T3.recognition import Candidate
        reader = LetterReader.__new__(LetterReader)
        reader.threshold = "otsu"
        cells = np.zeros((2, 3, 5, 5), np.uint8)
        foregrounds = list(cells.reshape(6, 5, 5))
        with patch.object(reader, "foregrounds", return_value=foregrounds) as isolate, \
             patch.object(reader, "read_foregrounds", return_value=((Candidate("A", .9),),) * 6) as rank:
            result = detect_orientation(cells, ["AAA"], build_neighbor_map(2, 3), reader.read)
            self.assertIsNone(result.winner)
            self.assertEqual(isolate.call_count, 1)
            self.assertEqual(rank.call_count, 4)
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                detect_orientation(cells, ["AAA"], build_neighbor_map(2, 3), reader.read,
                                   cancelled=lambda: True)
