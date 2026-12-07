"""Measure the pores visible in one SEM image of graphite.

Pores show up as dark pits on the surface. A pixel counts as pore when it is darker than its
surroundings (a blur over about 15 um) by more than `threshold` standard deviations; a pore is
a connected group of at least MIN_PIXELS such pixels. Pores cut by the crop edge are dropped,
since their size is unknown. Choose a crop that leaves out the notch, cracks and bright debris.

Lengths are micrometers. Pore positions have the origin at the lower-left corner of the crop,
x right and y up. Angles are degrees counterclockwise from the x axis, in [0, 180).

Usage: python -m pore_stats.measure IMAGE.tif --out DIR [--crop LEFT TOP WIDTH HEIGHT] [--threshold 2]
Writes DIR/<image>_pores.csv (one row per pore), DIR/<image>_summary.json and
DIR/<image>_overlay.png (pores in red, to check by eye).
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import filters, measure, segmentation
import tifffile

BACKGROUND_UM = 15.0  # size of the blur that sets "surroundings"
MIN_PIXELS = 9        # smaller dark spots are noise (a 3 x 3 pixel square)


def read_sem(path):
    """Return the grayscale image without the info bar [rows, columns] and the pixel size in um."""
    with tifffile.TiffFile(path) as tif:
        image = tif.pages[0].asarray()
        fei = tif.fei_metadata or {}
    if "PixelWidth" not in fei.get("Scan", {}):
        raise ValueError(f"{path}: no pixel size in the metadata (not an SEM image, e.g. the IR camera)")
    if image.ndim == 3:
        image = image[..., 0]
    return image[:fei["Image"]["ResolutionY"]], fei["Scan"]["PixelWidth"] * 1e6


def find_pores(image, pixel_um, threshold=2.0):
    """Return a pore mask [rows, columns] and a list of pores, one dict per pore."""
    gray = image.astype(float)
    gray = np.minimum(gray, np.percentile(gray, 99))  # stop bright debris darkening its neighbors
    gray = ndimage.median_filter(gray, size=3)        # remove pixel noise without moving pore edges
    darker = filters.gaussian(gray, BACKGROUND_UM / pixel_um, preserve_range=True) - gray
    labels = measure.label(darker > threshold * darker.std())
    labels = segmentation.clear_border(labels)
    pores, mask = [], np.zeros(image.shape, bool)
    for region in measure.regionprops(labels):
        if region.area < MIN_PIXELS:
            continue
        mask[labels == region.label] = True
        rows, columns = region.coords.T
        x = (columns + 0.5) * pixel_um
        y = (image.shape[0] - rows - 0.5) * pixel_um
        # equivalent ellipse from the second moments of the pore's pixels
        variance, axes = np.linalg.eigh(np.cov(np.stack([x, y])) + pixel_um ** 2 / 12 * np.eye(2))
        angle = np.degrees(np.arctan2(axes[1, 1], axes[0, 1])) % 180
        pores.append({"x_um": x.mean(), "y_um": y.mean(),
                      "radius_um": np.sqrt(region.area / np.pi) * pixel_um,
                      "major_um": 4 * np.sqrt(variance[1]), "minor_um": 4 * np.sqrt(variance[0]),
                      "angle_deg": angle})
    return mask, pores


def main(argv=None):
    parser = argparse.ArgumentParser(description="Measure the pores visible in one SEM image.")
    parser.add_argument("image")
    parser.add_argument("--out", required=True)
    parser.add_argument("--crop", type=int, nargs=4, metavar=("LEFT", "TOP", "WIDTH", "HEIGHT"),
                        help="pixel region to measure (default: the whole image)")
    parser.add_argument("--threshold", type=float, default=2.0)
    args = parser.parse_args(argv)
    image, pixel_um = read_sem(args.image)
    if args.crop:
        left, top, width, height = args.crop
        image = image[top:top + height, left:left + width]
    mask, pores = find_pores(image, pixel_um, args.threshold)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    with open(out / f"{stem}_pores.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["x_um", "y_um", "radius_um", "major_um", "minor_um", "angle_deg"])
        writer.writeheader()
        writer.writerows({k: f"{v:.4g}" for k, v in pore.items()} for pore in pores)
    summary = {"image": str(args.image), "pixel_um": pixel_um, "crop": args.crop, "threshold": args.threshold,
               "background_um": BACKGROUND_UM, "min_pixels": MIN_PIXELS,
               "area_um2": image.size * pixel_um ** 2, "pore_count": len(pores),
               "pore_area_fraction": float(mask.mean())}
    (out / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    overlay = np.stack([image] * 3, -1)
    overlay[mask] = [255, 40, 40]
    Image.fromarray(np.concatenate([np.stack([image] * 3, -1), overlay], 1)).save(out / f"{stem}_overlay.png")
    print(f"{stem}: {len(pores)} pores, {summary['pore_area_fraction']:.2%} of the area, pixel {pixel_um:.3f} um")


if __name__ == "__main__":
    main()
