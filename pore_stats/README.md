# Pore statistics for ET-10 graphite

Tools for setting the pore generator from real ET-10 data. Lengths are micrometers.

## Setup and tests

```bash
python -m pip install -r pore_stats/requirements.txt
python -m unittest discover -s pore_stats/tests -v
```

## Why the size distribution comes from CT, not our SEM images

Dr. Chen's in-situ SEM images show machined, unpolished surfaces with the secondary-electron
detector. In these images brightness mostly follows surface tilt, so pores and shadows look alike,
and machining smears graphite dust into pores. Measured on S1 images (0.58 um/px), dark pits cover
only 1-4% of the area while ET-10's porosity is 22-24%, and pit counts change tenfold with the
threshold. Pore statistics need a polished section (backscatter or optical) or CT.

## `et10_reference.py`: size distribution from ETU-10 X-ray CT

Arregui-Mena et al. (ORNL, [OSTI 1874664](https://www.osti.gov/pages/servlets/purl/1874664),
Fig. 3) measured ETU-10 with ~1 um CT voxels and report pore volume against equivalent sphere
diameter. The script converts that curve to the circles a 2D section shows and fits the generator's
truncated log-normal (see its docstring for the method):

```bash
python -m pore_stats.et10_reference etu10_ct_pore_volume.csv
```

The curve was digitized from the paper's figure and is kept outside the repo. With CT pores of
2.5 um diameter and up and section radii of 1 um and up:

| | radius_mu | radius_sigma | max radius | median radius | 90th percentile |
|---|---|---|---|---|---|
| ET-10, `--max-radius 5.5` (used in `et10_config.json`) | 0.908 | 0.433 | 5.5 um | 2.5 um | 4.1 um |
| ET-10, no cap | 0.885 | 0.396 | none | 2.4 um | 4.0 um |
| Paper's H-451 (generator default) | 2.941 | 0.703 | none | 18.9 um | |

The fit moves by less than 0.03 when the smallest trusted CT diameter changes from 2 to 3 um. The sliced
distribution is flatter than a log-normal, so an uncapped fit puts 15% of the pore area in pores of
5 um and up where the data has 4%. Capping at 5.5 um (0.4% of the data lies above it) brings that to 7%
and matches the mean pore area (7.87 vs 7.82 um2), which sets the pore count at a given porosity. The
script prints these comparisons for any cap.

## `compare_generated.py`: generated samples against the ET-10 targets

Generates samples from a config in memory and compares porosity, pore radii (against the CT curve
sliced to 2D), the Clark-Evans ratio, and the two-point autocorrelation of the pore image (against
ETU-10's CT curve, Fig. 3 right of the same paper, also digitized and kept outside the repo). For a
material without a preferred direction the two-point correlation of any plane section equals the 3D
one, so 2D samples compare directly with 3D CT.

```bash
python -m pore_stats.compare_generated pore_generator/examples/et10_config.json etu10_ct_pore_volume.csv etu10_ct_autocorrelation.csv
```

Five seeds of `et10_config.json`:

| | Generated | ET-10 target |
|---|---|---|
| Porosity | 22.0% | 22% (CT), 24% (mercury) |
| Radius percentiles 10/50/90/99 | 1.5 / 2.5 / 4.1 / 5.2 um | 1.4 / 2.6 / 3.9 / 4.9 um (KS distance 0.05) |
| Clark-Evans ratio | 1.42 (more even than random) | 0.72-0.88 (SEM pits, clustered) |
| Autocorrelation falls to 0.1 at | 4.2 um | 7.8 um |

Sizes and porosity match; the arrangement does not. The generator places separate, non-touching
circles, while ET-10's pores are clustered and connected (the CT paper notes the open porosity is
highly interconnected). An experiment outside the repo that lets circles overlap and places half of
them overlapping or touching an existing pore reproduces the CT curve (0.63 / 0.35 / 0.17 / 0.07 at
2 / 4 / 6 / 8 um against 0.62 / 0.36 / 0.17 / 0.09). Merged circles also explain the roughly 2:1
pore shapes reported in the literature. Supporting that in the generator needs overlapping pores in
the meshing and in the small-pore porosity grid, so it is left for a later change.

## `measure.py`: pores visible in one SEM image

Finds dark pits in a calibrated FEI SEM image and writes one CSV row per pit (position, equivalent
radius, ellipse axes and angle) plus an overlay to check by eye. On machined surfaces use it only as
a cross-check of pit shape and orientation, not for counts or porosity.

```bash
python -m pore_stats.measure IMAGE.tif --out DIR --crop LEFT TOP WIDTH HEIGHT
```

## `summarize.py`: shape, orientation and spacing of the SEM pits

Runs `measure.py` on the crops in `s1_crops.csv` (left and right of the crack, above the notch, in the
S1 image of SS001-SS011 except SS003, 1.74 mm2 in total) at thresholds 1.5, 2 and 2.5, and prints each
result next to a no-pore control: the same detector on random texture. A statistic the control also
produces says nothing about pores.

```bash
python -m pore_stats.summarize pore_stats/s1_crops.csv --root graphite_data/00_raw/small_6X6X20mm
```

| | SEM pits (thresholds 1.5-2.5) | No-pore control | Conclusion |
|---|---|---|---|
| Long / short axis (median) | 1.98-2.02 | 1.68-2.06 | Not measurable here; use the literature (about 2, Kane et al. 2011) |
| Orientation strength (0 = none) | 0.05-0.09 | 0.03-0.50 | No preferred direction (consistent with isostatic pressing) |
| Clark-Evans ratio (1 = random) | 0.72-0.88 | 1.03-1.19 | Dark features are clustered |
| Area-weighted median radius | 2.0-2.5 um | 1.3-1.7 um | Pits are larger than texture; CT gives 3.3 um for a 2D section |
