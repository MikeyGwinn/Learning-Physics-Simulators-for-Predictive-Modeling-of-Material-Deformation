"""Check generated samples against the ET-10 targets.

For each seed the generator config is run in memory (nothing is written) and compared with:
  - porosity: the config's target (ET-10: 22% from CT, 24% total from mercury porosimetry);
  - pore radii: the 2D section radii from the ETU-10 CT curve (et10_reference.py), cut to the
    config's [min_radius_um, max_radius_um]; percentiles and the KS distance (0 = identical);
  - clustering: Clark-Evans ratio of the pore centers (1 = random, < 1 = clustered; the SEM pits
    in summarize.py give 0.72-0.88);
  - two-point correlation: the normalized autocorrelation of the pore image at 0-15 um, against
    the ETU-10 CT curve. For a material without a preferred direction this curve is the same in
    any plane section as in 3D, so the 2D samples compare directly with the 3D CT.
All pores count, the explicit ones and the small ones the simulation smears out. Lengths in um.

Usage: python -m pore_stats.compare_generated CONFIG.json CT_VOLUME.csv CT_AUTOCORRELATION.csv [--seeds 1 2 3]
"""

import argparse
import json

import numpy as np
from scipy import stats

from pore_generator.generation import Config, generate
from pore_stats.et10_reference import section_radii
from pore_stats.summarize import clark_evans

PIXEL_UM = 0.25


def pore_image(sample):
    """Boolean image [rows, columns] of all pores at PIXEL_UM, row 0 at y = 0."""
    n = round(sample["config"]["size_mm"] * 1000 / PIXEL_UM)
    centers = (np.arange(n) + 0.5) * PIXEL_UM
    image = np.zeros((n, n), bool)
    for p in sample["pores"]:
        x, y, r = p["x_mm"] * 1000, p["y_mm"] * 1000, p["radius_mm"] * 1000
        i0, i1 = np.searchsorted(centers, [x - r, x + r])
        j0, j1 = np.searchsorted(centers, [y - r, y + r])
        image[j0:j1, i0:i1] |= ((centers[i0:i1][None] - x) ** 2 + (centers[j0:j1][:, None] - y) ** 2) <= r * r
    return image


def autocorrelation(image, distances):
    """Normalized two-point autocorrelation (1 at 0, 0 when uncorrelated) at the given distances (um).

    Uses a zero-padded FFT, divided by the overlap of the window with itself, so the image edges
    do not wrap around; each distance averages a ring 0.25 um wide.
    """
    n = image.shape[0]
    f = np.fft.rfft2(image.astype(float), s=(2 * n, 2 * n))
    w = np.fft.rfft2(np.ones_like(image, float), s=(2 * n, 2 * n))
    s2 = np.fft.irfft2(f * np.conj(f), s=(2 * n, 2 * n)) / np.maximum(np.fft.irfft2(w * np.conj(w), s=(2 * n, 2 * n)), 1)
    lag = np.fft.fftfreq(2 * n, 1 / (2 * n)) * PIXEL_UM
    radius = np.hypot(lag[:, None], lag[None, :])
    phi = image.mean()
    c = (s2 - phi ** 2) / (phi - phi ** 2)
    return np.array([c[np.abs(radius - d) <= PIXEL_UM / 2].mean() for d in distances])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check generated samples against ET-10 targets.")
    parser.add_argument("config")
    parser.add_argument("ct_volume", help="ETU-10 CT pore volume vs diameter CSV")
    parser.add_argument("ct_autocorrelation", help="ETU-10 CT autocorrelation vs distance CSV")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = parser.parse_args(argv)
    config = Config(**json.load(open(args.config)))
    diameters, volumes = np.loadtxt(args.ct_volume, delimiter=",", skiprows=1).T
    keep = diameters >= 2.5
    target = section_radii(diameters[keep], volumes[keep])
    target = target[(target >= config.min_radius_um) & (target <= config.max_radius_um)]
    distances, ct_curve = np.loadtxt(args.ct_autocorrelation, delimiter=",", skiprows=1).T
    radii, porosity, ce_all, ce_large, curves = [], [], [], [], []
    for seed in args.seeds:
        sample = generate(config, seed)
        size = config.size_mm * 1000
        r = np.array([p["radius_mm"] * 1000 for p in sample["pores"]])
        x = np.array([p["x_mm"] * 1000 for p in sample["pores"]])
        y = np.array([p["y_mm"] * 1000 for p in sample["pores"]])
        radii.append(r)
        porosity.append(sample["statistics"]["achieved_porosity"])
        ce_all.append(clark_evans(x, y, size, size))
        ce_large.append(clark_evans(x[r >= 2], y[r >= 2], size, size))
        curves.append(autocorrelation(pore_image(sample), distances))
    radii = np.concatenate(radii)
    curve = np.mean(curves, axis=0)
    print(f"{len(args.seeds)} samples of {config.size_mm} mm, {len(radii) / len(args.seeds):.0f} pores each")
    print(f"porosity: {np.mean(porosity):.2%} (target {config.target_porosity:.0%})")
    print("radius percentiles 10/50/90/99: generated", np.round(np.percentile(radii, [10, 50, 90, 99]), 2),
          " ET-10 CT", np.round(np.percentile(target, [10, 50, 90, 99]), 2), "um;",
          f"KS distance {stats.ks_2samp(radii, target).statistic:.3f}")
    print(f"Clark-Evans: all pores {np.mean(ce_all):.2f}, pores r >= 2 um {np.mean(ce_large):.2f} "
          "(SEM pits 0.72-0.88; 1 = random)")
    print("autocorrelation   distance:", " ".join(f"{d:5.0f}" for d in distances))
    print("                  generated:", " ".join(f"{v:5.2f}" for v in curve))
    print("                  ETU-10 CT:", " ".join(f"{v:5.2f}" for v in ct_curve))
    below = lambda c: np.interp(0.1, c[::-1], distances[::-1])
    print(f"distance where it falls to 0.1: generated {below(curve):.1f} um, ETU-10 CT {below(ct_curve):.1f} um")


if __name__ == "__main__":
    main()
