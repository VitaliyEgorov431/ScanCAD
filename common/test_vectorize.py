import tempfile
import unittest
from pathlib import Path
import numpy as np
from pipeline import clip, maps
from solid import gaps, filled
from vectorize import vectorize


class Tests(unittest.TestCase):
    def test_blank(self):
        with tempfile.TemporaryDirectory() as name:
            outputs, base = vectorize(np.full((100, 120), 255, "uint8"), Path(name))
            self.assertEqual(len(base), 0)
            self.assertTrue(all(len(x) == 0 for x in outputs.values()))

    def test_door(self):
        im = np.full((120, 180), 255, "uint8")
        im[55:66, 0:60] = 0
        im[55:66, 113:] = 0
        edges, m = filled(im)
        self.assertEqual(len(edges), 8)
        self.assertEqual(gaps(im, m), [("gap", [60, 55, 113, 66])])

    def test_clip(self):
        line = np.array([[0.0, 0], [100.0, 0]])
        boxes = [("door", [20, -2, 40, 2]), ("door", [35, -2, 60, 2])]
        np.testing.assert_allclose(
            clip(line, boxes), [[[0, 0], [20, 0]], [[60, 0], [100, 0]]]
        )
        np.testing.assert_allclose(clip(line, [("window", [48, -30, 52, 30])]), [line])

    def test_early_direction(self):
        early, final, cl = maps(np.array([[0.94, 0.99]]), np.zeros((1, 2)), (2, 4))
        self.assertEqual(early[0].tolist(), [1, 1, 0, 0])
        self.assertFalse(final.any())
