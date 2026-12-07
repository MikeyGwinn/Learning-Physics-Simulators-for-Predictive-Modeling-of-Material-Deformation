# Design

## Overview

The system turns porous graphite samples into fracture simulations, and those simulations into training data for a particle-based model that predicts how a sample deforms under load.

**Context.** The system depends on four things outside it:
- **Dr. Chen:** supplies the physics method (Chakraborty et al. 2016), signs off on validation, and provides the ET-10 in-situ SEM tests used as real data.
- **Dr. Kim:** supplies the baseline particle model.
- **The OSU HPC:** runs the simulations and training.
- **Box:** holds the large datasets.

```mermaid
flowchart LR
  A[Pore generator<br/>pore_generator/] -->|sample folder| M[Stiffness map<br/>gunnar_to_moose.py]
  M -->|efactor grid| B[MOOSE phase-field fracture<br/>validation/rve/]
  S[SEM image<br/>sem2msh/] -.->|mesh, not yet used in MOOSE| B
  B -->|Exodus + CSV| C[Exporter<br/>validation/export/]
  C -->|lps-npz-v1 frames| D[Particle model 3DPWM<br/>modeling/3dpwm/]
  V[Dr. Chen's SEM videos] -->|AllTracker tracks<br/>modeling/data-preprocessing/| D
  D --> E[Predicted displacements,<br/>position error]
```

Pore generation runs on any machine. Everything after it runs on the OSU HPC.

## Components

**Pore generator** (`pore_generator/`)
- Places circular pores in a square from a seed and a JSON config.
- Each radius is drawn from a truncated log-normal distribution, then placed at a random spot that doesn't overlap another pore or the edge. Generation stops the first time porosity reaches the target.
- If a pore can't be placed after 10,000 tries, the whole sample is rejected, so the size distribution isn't distorted.
- Pores at or above a cutoff radius become holes. Smaller ones are smeared into 50 µm cells as an effective porosity f, which lowers the stiffness to (1 − f)E.
- Two configurations, shown in the table under Material configurations:
  - the paper's H-451 graphite (the defaults);
  - ET-10 graphite (`examples/et10_config.json`). ET-10 adds a radius cap and `merge_share`, the share of pores placed touching an existing one, so pores cluster as in the CT data.
- Optional outputs:
  - Gmsh meshes, with pores as holes or as tagged regions;
  - a batch of samples with a train/test label that depends only on the seed.

**Pore statistics** (`pore_stats/`)
- Derives ET-10's pore statistics. Sizes come from published ETU-10 X-ray CT data, converted from 3D to 2D sections. Clustering is checked against Dr. Chen's SEM images.
- Compares generated samples with those targets: porosity, radius KS distance, Clark-Evans ratio, and the two-point correlation. Summary in `docs/et10-pore-statistics.md`.

**SEM mesher** (`sem2msh/`)
- Turns one SEM image into a calibrated 2D Gmsh mesh: threshold, crop, contours, then a triangle mesh in mm.

**Stiffness map** (`validation/rve/gunnar_to_moose.py`)
- Turns a sample folder into a grid of E/E0 that MOOSE reads: 1 in solid, 1 − f in small-pore cells, 1e-4 inside holes.
- MOOSE uses a uniform mesh, and pores are regions of very low stiffness, as in the paper.

**Simulation** (`validation/rve/*.i`, `scripts/moose_container.sbatch`)
- MOOSE's AT2 phase-field fracture model in 2D plane strain, following Chakraborty et al. (2016).
- The top edge is pulled in y, the left and bottom edges are on rollers, and the right edge is free. Pseudo-time equals the top displacement.
- Outputs: displacement and damage (c, 0 intact to 1 cracked) per node, and stress and strain per step.
- **Validation against the paper** (`validation/DETAILS.md`):
  - RVE peak over 11 pore layouts: 10.94 ± 1.36 MPa, against 10.71 MPa in the paper (+2.2%);
  - SENT benchmark: initial slope −0.2%, peak +7.5% when extrapolated to zero mesh size;
  - 8 µm and 4 µm meshes agree within about 3%, so the dataset uses 8 µm (under 1.5 h per run instead of more than 12 h).
  - Dr. Chen approved the method on Nov 20.

**Exporter** (`validation/export/export_npz.py`)
- Turns one MOOSE run into a fixed random set of 4096 solid points, the same points in every frame.
- Writes 60 frames evenly spaced in applied strain (not solver time), ending once stress falls below 20% of its peak.
- `check_npz.py` is the reference reader and format check.

**Model** (`modeling/3dpwm/`)
- Dr. Kim's 3DPWM, adapted to 2D: object assignments, robot actions and velocities are removed, and the model works on displacements.
- The loader takes `rollout_num + 1` consecutive frames. Point Transformer V3 gets the current positions and the last two displacements, and a per-point MLP predicts the next x-y displacement.
- Predictions are fed back for the next step (rollout), and the loss is a Huber loss summed over the rollout.
- Each run writes `metrics.jsonl` with `position_mae` on the test scenes. How to run it: `docs/Using the 3DPWM model.md`.

**Real-data preprocessing** (`modeling/data-preprocessing/`)
- Turns Dr. Chen's raw SEM frame sequences into videos, tracks points with AllTracker (a git submodule), and writes the tracks as per-frame `params_coarse.npz` files.
- Bad frame ranges are excluded in `config.yml`.
- In progress: `export_to_3DPWM.py` still writes an extra `gs/` folder level, which the updated model loader no longer expects.

## Material configurations

| | H-451 (paper replication, dataset v0) | ET-10 (dataset v2, exploratory) |
|---|---|---|
| Sample | 1 mm square | 0.25 mm square |
| Porosity | 20% | 22% |
| Pore radius | log-normal, median 18.9 µm | log-normal, median 2.5 µm, max 5.5 µm, clustered (`merge_share` 0.7) |
| Holes vs smeared | holes ≥ 20 µm | holes ≥ 3 µm (merged pores, by area) |
| Mesh | 8 µm for the dataset (4 µm in the paper) | 1 µm |
| E, ν | 7600 MPa, 0.18 (paper) | 21900 MPa, 0.18 (calibrated to ET-10's 10.8 GPa modulus) |
| g_c, ℓ | 10.68 MPa·µm, 10 µm (paper) | 5.0 MPa·µm, 2.5 µm (calibrated to a 25 MPa placeholder strength) |
| Input | `validation/rve/rve_paper.i` | `validation/rve/rve_et10.i` |

The ET-10 values are exploratory until there is a measured ET-10 strength (`validation/DETAILS.md`, "ET-10 calibration").

## Interfaces and data model

Units change between stages, so every interface states them.

| Interface | Producer → consumer | Contents |
|---|---|---|
| Sample folder | pore generator → stiffness map | `sample.json`: schema version, seed, config, units, coordinate convention, pore list, effective porosity grid, statistics. Plus `pores.csv` (`id, x_mm, y_mm, radius_mm, kind`) and `effective_porosity.csv` (`x_mm, y_mm, effective_porosity, modulus_factor`, one row per cell). Lengths in mm, origin bottom-left, y up |
| Batch folder | pore generator → dataset runs | `batch.json` (config, split rule), `samples.csv` (every seed tried, rejections with reason), `split.csv` (`seed, sample_directory, split`) |
| `efactor_<seed>.txt` | stiffness map → MOOSE | E/E0 on a regular µm grid |
| MOOSE output | MOOSE → exporter | Exodus file (`disp_x`, `disp_y`, `c` per node); CSV with strain and stress per step. Lengths in µm |
| `lps-npz-v1` run | exporter → model | `frame_NNNN.npz` per load step, `points.npz` (rest positions, node ids, edge flags, stiffness), `meta.json` (strain and stress per frame, peak frame). Spec: `validation/export/FORMAT.md` |
| Model dataset | data prep → model | `<data_dir>/<scenario>/{train,test}/<scene>/<frame>/params_coarse.npz` |

**Frame keys (`lps-npz-v1`):**

| Key | Shape | Meaning |
|---|---|---|
| `means3D` | (1, N, 3) float32 | Point positions in mm, z = 0. The only key the model needs |
| `disp` | (1, N, 3) float32 | Displacement from the rest position, mm |
| `damage` | (1, N, 1) float32 | Phase-field damage c, 0 intact to 1 cracked |
| `log_scales`, `logit_opacities`, `shs`, `unnorm_rotations` | | Zero placeholders, kept for compatibility with Dr. Kim's original loader |

The exporter writes `frame_NNNN.npz` files, while the model reads numbered folders that each contain `params_coarse.npz`. The repo has no script for this renaming step yet.

## Deployment

| Stage | Where it runs | How |
|---|---|---|
| Pore generation | Any machine with Python 3.12 | `python -m pore_generator generate ...` or `python -m pore_generator.generate_batch ...` |
| MOOSE runs | OSU HPC CPU nodes (`share`, `dgx2` partitions), 12 cores | `sbatch scripts/moose_container.sbatch input.i`, inside INL's MOOSE container (Apptainer). One run end to end: `validation/RUNBOOK.md` |
| Export | OSU HPC | `python3 validation/export/export_npz.py RUN_out.e --unit um --out dataset/RUN` |
| Training | OSU HPC GPU node (`dgxh` partition, `el9`), Python 3.11 | `python -m tools.train --config_path configs/config.yaml` from `modeling/3dpwm/` |

Data and outputs stay in `/nfs/hpc/share/<user>/` and on Box, not in Git.

## Testing and validation

- **CI** (`.github/workflows/ci.yml`) runs three test suites on every pull request: `pore-generator`, `pore-stats` and `sem2msh`.
- **HPC-only checks**, which can't run in CI:
  - simulation validation against the paper (`validation/DETAILS.md`);
  - `check_npz.py` on exported runs;
  - the model's `position_mae` on test scenes.

## Deferred decisions

- **Load conditioning.** The model has no load input yet; frames are evenly spaced in strain instead.
- **Real-data comparison.** The model is trained on simulations first; checking it against Dr. Chen's SEM videos comes after.
- **SEM meshes in MOOSE.** MOOSE reads generated samples through the stiffness map; `sem2msh` meshes are not used in MOOSE yet (issue #31).
- **ET-10 material values.** Exploratory until there is a measured ET-10 strength.

## Open questions

- How should displacements of about 0.03 µm per frame be normalized for training?
- How should the model use the damage field (0 to 1)?
- How many points per frame can the model handle (4096 now)?
- Should the pore size distribution be a truncated normal instead of a capped log-normal (issue #49)?
