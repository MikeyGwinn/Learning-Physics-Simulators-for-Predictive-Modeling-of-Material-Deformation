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

| | radius_mu | radius_sigma | median radius | 90th percentile |
|---|---|---|---|---|
| ET-10 (this script) | 0.885 | 0.396 | 2.4 um | 3.9 um |
| Paper's H-451 (current default) | 2.941 | 0.703 | 18.9 um | |

The fit moves by less than 0.03 when the smallest trusted CT diameter changes from 2 to 3 um.

## `measure.py`: pores visible in one SEM image

Finds dark pits in a calibrated FEI SEM image and writes one CSV row per pit (position, equivalent
radius, ellipse axes and angle) plus an overlay to check by eye. On machined surfaces use it only as
a cross-check of pit shape and orientation, not for counts or porosity.

```bash
python -m pore_stats.measure IMAGE.tif --out DIR --crop LEFT TOP WIDTH HEIGHT
```
