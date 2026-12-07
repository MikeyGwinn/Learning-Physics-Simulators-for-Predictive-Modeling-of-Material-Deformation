"""Shape, orientation and spacing of the pits visible in the S1 SEM images (a cross-check).

These are machined surfaces, so counts and porosity are not meaningful (see the README); the
pits that are found still show pore shape and orientation, which the CT data does not give.
For each threshold the script pools the pits from every crop in CROPS.csv and reports:
  - pit area fraction and the count- and area-weighted median radius (um), to show the drift;
  - shape: long axis / short axis of pits with radius >= SHAPE_MIN_UM (smaller pits are too
    few pixels for a shape);
  - orientation: angle histogram of elongated pits (axis ratio >= 1.5) and the mean resultant
    length of the doubled angles (0 = no preferred direction, 1 = all parallel) with the
    Rayleigh test p-value;
  - spacing: Clark-Evans ratio, the mean nearest-neighbor distance over that of a random
    layout with the same density (1 = random, < 1 = clustered, > 1 = evenly spread), with
    Donnelly's edge correction.
Objects longer than CRACK_UM are dropped as crack pieces.

Each result is printed next to a no-pore control: the same detector on random texture (white
noise blurred over CONTROL_SIGMA_PX pixels) cut to the same crops. Any statistic the control
reproduces says nothing about pores. On the S1 images the control gives the same axis ratio
(about 2) but no clustering (Clark-Evans about 1.07).

Usage: python -m pore_stats.summarize pore_stats/s1_crops.csv --root DATA_DIR [--out DIR]
CROPS.csv columns: image (relative to --root), left, top, width, height (pixels).
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import ndimage, spatial

from pore_stats.measure import find_pores, read_sem

THRESHOLDS = (1.5, 2.0, 2.5)
SHAPE_MIN_UM = 2.0
CRACK_UM = 40.0
CONTROL_SIGMA_PX = 1.5


def clark_evans(x, y, width, height):
    """Clark-Evans ratio with Donnelly's edge correction for a width x height rectangle (um)."""
    n = len(x)
    nearest = spatial.cKDTree(np.column_stack([x, y])).query(np.column_stack([x, y]), k=2)[0][:, 1]
    area, perimeter = width * height, 2 * (width + height)
    expected = 0.5 * np.sqrt(area / n) + (0.0514 + 0.041 / np.sqrt(n)) * perimeter / n
    return nearest.mean() / expected


def summarize(pores, area_um2):
    """Pooled statistics for one threshold; pores is a list of dicts from find_pores."""
    r = np.array([p["radius_um"] for p in pores])
    weights = r ** 2
    order = np.argsort(r)
    shaped = [p for p in pores if p["radius_um"] >= SHAPE_MIN_UM]
    ratio = np.array([p["major_um"] / p["minor_um"] for p in shaped])
    angles = np.radians([p["angle_deg"] for p, a in zip(shaped, ratio) if a >= 1.5])
    resultant = np.abs(np.exp(2j * angles).mean()) if len(angles) else np.nan
    return {
        "pits": len(r),
        "area_fraction": weights.sum() * np.pi / area_um2,
        "median_r_um": np.median(r),
        "area_weighted_median_r_um": r[order][np.searchsorted(np.cumsum(weights[order]) / weights.sum(), 0.5)],
        "shape_pits": len(ratio),
        "median_axis_ratio": np.median(ratio),
        "axis_ratio_p25_p75": np.percentile(ratio, [25, 75]),
        "angle_counts_0_30_60_90_120_150": np.histogram(np.degrees(angles), bins=6, range=(0, 180))[0],
        "orientation_strength": resultant,
        "rayleigh_p": np.exp(-len(angles) * resultant ** 2),
    }


def measure_crops(images, threshold):
    """Pits from (image [rows, columns], pixel_um, name) crops: (pits, area um2, Clark-Evans ratios, cracks)."""
    pores, area, ratios, cracks = [], 0.0, [], 0
    for image, pixel_um, name in images:
        _, found = find_pores(image, pixel_um, threshold)
        kept = [p for p in found if p["major_um"] <= CRACK_UM]
        cracks += len(found) - len(kept)
        for p in kept:
            p["image"] = name
        pores += kept
        height, width = image.shape
        area += width * height * pixel_um ** 2
        if len(kept) >= 10:
            ratios.append(clark_evans([p["x_um"] for p in kept], [p["y_um"] for p in kept],
                                      width * pixel_um, height * pixel_um))
    return pores, area, ratios, cracks


def report(label, pores, area, ratios):
    s = summarize(pores, area)
    print(f"  {label}: {s['pits']} pits, area fraction {s['area_fraction']:.2%}, median r {s['median_r_um']:.2f} um, "
          f"area-weighted median r {s['area_weighted_median_r_um']:.2f} um")
    print(f"    shape ({s['shape_pits']} pits, r >= {SHAPE_MIN_UM} um): long/short axis median "
          f"{s['median_axis_ratio']:.2f}, middle half {s['axis_ratio_p25_p75'].round(2)}")
    print(f"    orientation: angle counts {s['angle_counts_0_30_60_90_120_150']} (30 deg bins), "
          f"strength {s['orientation_strength']:.2f}, Rayleigh p {s['rayleigh_p']:.2g}")
    print(f"    spacing: Clark-Evans median {np.median(ratios):.2f} (range {min(ratios):.2f}-{max(ratios):.2f}, "
          f"{len(ratios)} crops)")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Shape, orientation and spacing of visible SEM pits.")
    parser.add_argument("crops")
    parser.add_argument("--root", required=True, help="folder the image paths in CROPS.csv start from")
    parser.add_argument("--out", help="write every pit to OUT/pits_<threshold>.csv")
    args = parser.parse_args(argv)
    images, controls = [], []
    rng = np.random.default_rng(0)
    for crop in csv.DictReader(open(args.crops, newline="")):
        image, pixel_um = read_sem(Path(args.root) / crop["image"])
        left, top, width, height = (int(crop[k]) for k in ("left", "top", "width", "height"))
        images.append((image[top:top + height, left:left + width], pixel_um, crop["image"]))
        noise = ndimage.gaussian_filter(rng.normal(0, 1, (height, width)), CONTROL_SIGMA_PX)
        controls.append((np.clip(100 + 25 * noise / noise.std(), 0, 255).astype(np.uint8), pixel_um, "control"))
    for threshold in THRESHOLDS:
        pores, area, ratios, cracks = measure_crops(images, threshold)
        print(f"threshold {threshold}: {len(images)} crops ({area / 1e6:.2f} mm2), {cracks} crack pieces dropped")
        report("SEM pits", pores, area, ratios)
        report("no-pore control", *measure_crops(controls, threshold)[:3])
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            with open(Path(args.out) / f"pits_{threshold}.csv", "w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(pores[0]))
                writer.writeheader()
                writer.writerows(pores)


if __name__ == "__main__":
    main()
