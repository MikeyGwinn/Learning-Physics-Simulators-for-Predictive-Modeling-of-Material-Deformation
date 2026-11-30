"""Known answers for the pore image and the two-point autocorrelation."""

import math
import unittest

import numpy as np

from pore_stats.compare_generated import PIXEL_UM, autocorrelation, pore_image


class CompareGeneratedTests(unittest.TestCase):
    def test_pore_image_has_the_circle_area(self):
        sample = {"config": {"size_mm": 0.05}, "pores": [{"x_mm": 0.02, "y_mm": 0.03, "radius_mm": 0.008}]}
        image = pore_image(sample)
        self.assertEqual(image.shape, (200, 200))                     # 50 um at 0.25 um per pixel
        self.assertAlmostEqual(image.sum() * PIXEL_UM ** 2, math.pi * 8 ** 2, delta=2)
        rows, columns = np.nonzero(image)
        self.assertAlmostEqual((columns.mean() + 0.5) * PIXEL_UM, 20, delta=0.1)
        self.assertAlmostEqual((rows.mean() + 0.5) * PIXEL_UM, 30, delta=0.1)  # row 0 is y = 0

    def test_uncorrelated_pixels_have_zero_autocorrelation(self):
        image = np.random.default_rng(0).random((200, 200)) < 0.2
        curve = autocorrelation(image, np.array([0, 1, 2, 5]))
        self.assertAlmostEqual(curve[0], 1, delta=1e-9)
        for value in curve[1:]:
            self.assertAlmostEqual(value, 0, delta=0.02)


if __name__ == "__main__":
    unittest.main()
