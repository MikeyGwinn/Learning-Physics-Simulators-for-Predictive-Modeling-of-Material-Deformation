"""Known-answer test: dark pores of known size, shape and angle drawn on a noisy gray image."""

import unittest

import numpy as np

from pore_stats.measure import find_pores

PIXEL_UM = 0.5


def synthetic_image():
    """A 300 x 400 pixel image (150 x 200 um) with four dark spots, coordinates in um, y up:
    a circle of radius 5 at (40, 125), an ellipse 12 x 4 at 30 degrees centered at (120, 50),
    a circle cut by the left edge, and a 2 x 2 pixel speck (below the 9 pixel minimum)."""
    rows, columns = np.mgrid[0:300, 0:400]
    x, y = (columns + 0.5) * PIXEL_UM, (300 - rows - 0.5) * PIXEL_UM
    image = np.random.default_rng(0).normal(120, 5, (300, 400))
    u, v = x - 120, y - 50
    t = np.radians(30)
    along, across = u * np.cos(t) + v * np.sin(t), -u * np.sin(t) + v * np.cos(t)
    pores = (((x - 40) ** 2 + (y - 125) ** 2 <= 5 ** 2)
             | ((along / 6) ** 2 + (across / 2) ** 2 <= 1)
             | (x ** 2 + (y - 75) ** 2 <= 4 ** 2)
             | ((np.abs(x - 170) < 0.5) & (np.abs(y - 100) < 0.4)))
    image[pores] = 60
    return np.clip(image, 0, 255).astype(np.uint8)


class MeasureTests(unittest.TestCase):
    def test_known_pores(self):
        mask, pores = find_pores(synthetic_image(), PIXEL_UM)
        self.assertEqual(len(pores), 2)  # the edge-cut pore and the speck are dropped
        circle, ellipse = sorted(pores, key=lambda p: p["x_um"])
        self.assertAlmostEqual(circle["x_um"], 40, delta=0.5)
        self.assertAlmostEqual(circle["y_um"], 125, delta=0.5)  # y up: near the top of the image
        self.assertAlmostEqual(circle["radius_um"], 5, delta=0.5)
        self.assertAlmostEqual(circle["major_um"], 10, delta=1)
        self.assertAlmostEqual(circle["minor_um"], 10, delta=1)
        self.assertAlmostEqual(ellipse["x_um"], 120, delta=0.5)
        self.assertAlmostEqual(ellipse["y_um"], 50, delta=0.5)
        self.assertAlmostEqual(ellipse["major_um"], 12, delta=1)
        self.assertAlmostEqual(ellipse["minor_um"], 4, delta=1)
        self.assertAlmostEqual(ellipse["angle_deg"], 30, delta=3)  # counterclockwise, not 150


if __name__ == "__main__":
    unittest.main()
