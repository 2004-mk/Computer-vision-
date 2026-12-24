"""Regression cases for short-crossbar G and off-centre glyph extraction."""
import unittest
from pathlib import Path
from string import ascii_uppercase

import cv2 as cv
import numpy as np

from src.T3.recognition import LetterReader, _disambiguate_round_letters, isolate_letter
from src.T3.templates import load_template_bank, normalize_glyph

DATA = Path(__file__).resolve().parents[2] / "data" / "T3"


class RoundLetterTests(unittest.TestCase):
    def setUp(self):
        self.bank = load_template_bank(DATA / "templates" / "letter_templates.npz")

    def test_short_terminal_g_preferred_only_with_visible_shape_evidence(self):
        # A geometric, open-right glyph, with a short horizontal terminal.
        g = np.zeros((128, 128), np.uint8)
        cv.ellipse(g, (64, 64), (45, 48), 0, 0, 320, 255, 18)
        cv.line(g, (109, 64), (101, 64), 255, 18)
        glyph = normalize_glyph(g)
        scores = np.full(26, .2, np.float32)
        scores[ascii_uppercase.index("C")] = .82
        scores[ascii_uppercase.index("O")] = .80
        scores[ascii_uppercase.index("G")] = .78
        adjusted = _disambiguate_round_letters(scores, glyph)
        self.assertEqual(ascii_uppercase[int(np.argmax(adjusted))], "G")
        # A weak template match cannot be invented from the shape cue alone.
        scores[ascii_uppercase.index("G")] = .5
        np.testing.assert_array_equal(_disambiguate_round_letters(scores, glyph), scores)

    def test_closed_o_and_open_c_stay_unchanged(self):
        scores = np.full(26, .2, np.float32)
        scores[ascii_uppercase.index("G")] = .78
        for letter in "CO":
            for bank in self.bank:
                row = scores.copy()
                row[ascii_uppercase.index(letter)] = .82
                np.testing.assert_array_equal(
                    _disambiguate_round_letters(row, bank[ascii_uppercase.index(letter)]), row)

    def test_off_center_letter_is_read_but_border_and_blank_are_not(self):
        reader = LetterReader(self.bank, method="chamfer")
        cell = np.full((48, 48), 255, np.uint8)
        glyph = self.bank[0, ascii_uppercase.index("D")]
        small = cv.resize(glyph, (25, 25), interpolation=cv.INTER_AREA)
        cell[11:36, 24:48] = 255 - small[:, :24]
        self.assertEqual(reader.read(cell)[0].letter, "D")
        line = np.full_like(cell, 255)
        line[:, :3] = 0
        self.assertIsNone(isolate_letter(line))
        self.assertEqual(reader.read(np.full_like(cell, 255)), ())

    def test_straight_left_stem_resolves_d_without_changing_o(self):
        scores = np.full(26, .2, np.float32)
        scores[ascii_uppercase.index("O")] = .82
        scores[ascii_uppercase.index("D")] = .78
        adjusted = _disambiguate_round_letters(scores, self.bank[0, ascii_uppercase.index("D")])
        self.assertEqual(ascii_uppercase[int(np.argmax(adjusted))], "D")
        for font in self.bank:
            np.testing.assert_array_equal(
                _disambiguate_round_letters(scores, font[ascii_uppercase.index("O")]), scores)
