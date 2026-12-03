"""Known answers for the 3D-to-2D conversion and the truncated log-normal fit."""

import math
import unittest

import numpy as np

from pore_stats.et10_reference import fit_truncated_lognormal, section_radii


class Et10ReferenceTests(unittest.TestCase):
    def test_equal_spheres_give_the_textbook_section_radius(self):
        # Random planes through spheres of radius R leave circles with mean radius pi R / 4.
        radii = section_radii(np.array([10.0]), np.array([1.0]))
        self.assertAlmostEqual(radii.mean(), math.pi * 5 / 4, delta=0.02)
        self.assertLessEqual(radii.max(), 5.0)

    def test_volume_is_converted_to_pore_counts(self):
        # Equal numbers of 2 um and 4 um pores hold volume 1 : 8. A plane cuts the larger ones
        # twice as often, so 2/3 of the cuts are of 4 um pores. On a 0.25 um grid the 2 um pores
        # have R <= 1.06 um, so only the 4 um pores leave circles with r > 1.1 um.
        diameters = np.arange(0.25, 6.0, 0.25)
        volumes = np.where(np.isin(diameters, [2.0, 4.0]), diameters ** 3, 0.0)
        radii = section_radii(diameters, volumes, count=400_000)
        R = np.linspace(4 - 0.125, 4 + 0.125, 1001) / 2   # the 4 um bin, as sampled
        p_large_above = np.sqrt(1 - (1.1 / R) ** 2).mean()  # P(r > 1.1) for a cut of radius R
        self.assertAlmostEqual((radii > 1.1).mean() / p_large_above, 2 / 3, delta=0.01)

    def test_fit_recovers_known_parameters(self):
        rng = np.random.default_rng(1)
        radii = np.exp(rng.normal(1.0, 0.4, 100_000))
        mu, sigma = fit_truncated_lognormal(radii[radii >= 2.0], 2.0)  # cut off part of the curve
        self.assertAlmostEqual(mu, 1.0, delta=0.02)
        self.assertAlmostEqual(sigma, 0.4, delta=0.02)
        mu, sigma = fit_truncated_lognormal(radii, 2.0, 4.0)            # cut off both ends
        self.assertAlmostEqual(mu, 1.0, delta=0.03)
        self.assertAlmostEqual(sigma, 0.4, delta=0.03)


if __name__ == "__main__":
    unittest.main()
