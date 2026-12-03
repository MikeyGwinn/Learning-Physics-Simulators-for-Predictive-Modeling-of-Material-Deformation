# Synthetic pore generator

Generate reproducible circular pores in a square sample and export Gmsh geometry
as tagged material regions or a perforated specimen. Python 3.12 or newer is
required. Generation uses the standard library; meshing requires Gmsh 4.15.2.

## Directory contents

| Path | Purpose |
| --- | --- |
| `generation.py` | Configuration, radius sampling, placement, and porosity statistics |
| `export.py` | JSON/CSV output, Gmsh geometry, and SVG previews |
| `meshing.py` | Gmsh mesh generation, inspection, and solver metadata |
| `__main__.py` | Command-line interface |
| `generate_batch.py` | Generate complete samples using consecutive seeds and record rejected seeds |
| `mesh_batch.py` | Mesh successful batch samples and verify completed outputs before skipping them |
| `examples/` | Example JSON configuration |
| `tests/` | Generator and mesh correctness checks |
| `requirements-mesh.txt` | Optional meshing dependency |
| `results/` | Generated samples and meshes; ignored by Git |

## Usage

Run these commands from the repository root:

```bash
python3 -m venv pore_generator/.venv
source pore_generator/.venv/bin/activate
python -m pip install -r pore_generator/requirements-mesh.txt
python -m pore_generator generate --seed 42 --output pore_generator/results/seed-42
python -m pore_generator mesh --sample pore_generator/results/seed-42 --format both
```

Use `--format material` (the default) or `--format perforated` to mesh one
representation. Each selected mesh is generated in sequence. Existing samples,
mesh results, and modified geometry files are not overwritten. Some Linux
installations also require the system `libGLU` library.

To use a configuration file:

```bash
python -m pore_generator generate --seed 42 --config pore_generator/examples/pore_config.json --output pore_generator/results/config-seed-42
python -m pore_generator generate --help
```

Individual flags override JSON values, which override the defaults. Flags use
hyphens, for example `--target-porosity 0.15`.

`examples/et10_config.json` sets the pores for ET-10 graphite instead of the paper's H-451:
radii from ETU-10 X-ray CT converted to a 2D section (`pore_stats/README.md`), capped at 5.5 um,
and 22% porosity, with `merge_share` 0.7 so pores cluster and merge as measured by CT
(calibration in `pore_stats/README.md`). ET-10 pores are about 8 times smaller (median radius
2.5 um), so the config also proposes a 0.25 mm square with 1 um mesh and holes for merged pores
of 3 um equivalent radius and up (about 85% of the pore area). The element count stays that of a
1 mm square at 4 um. Because pores merge, these samples cannot be meshed with Gmsh yet; they go to
MOOSE through the stiffness map. Running it in MOOSE needs
matching changes to the simulation input (domain size, mesh, phase-field length) and a finer
stiffness-map grid in `validation/rve/gunnar_to_moose.py`; these are open questions for the
simulation team, not settled values.

## Batch generation

```bash
python -m pore_generator.generate_batch --count 500 --start-seed 0 --output pore_generator/results/batch-500
```

`--count` counts successful samples, not pores, and defaults to 500. Seeds start
at `--start-seed` (default 0) and advance after every attempt. Use `--config`
with the same JSON keys as single-sample generation. Gmsh is not required.

The output must be a new directory. Successful samples are saved as
`seed-000000/`, `seed-000001/`, and so on, each containing the standard sample
outputs and both `.geo` representations. Rejected seeds leave gaps in these
directory names. Parameters remain fixed across attempts.

`batch.json` records the configuration, Python version, requested count, starting
seed, test fraction, split rule, run status, and totals. `samples.csv` records every attempted seed, its
status, relative sample directory, pore counts, achieved porosity, and any error.
The CSV is flushed after each attempt. Filesystem and unexpected errors stop
generation and mark the batch failed.

The dataset contains successful placements; rejected seeds and their reasons
remain in the CSV. There is no limit on how many seeds are attempted, so a
configuration that cannot succeed will keep running until interrupted. Ctrl+C
retains completed samples and records, marks the batch interrupted, and exits
with status 130. Existing batches cannot be resumed.

`split.csv` labels each saved sample `train` or `test` (`seed,sample_directory,split`).
A sample is `test` when `random.Random(f"split-{seed}").random()` is below
`--test-fraction` (default 0.2), so its label depends only on its seed: growing a
batch with the same seeds keeps every existing label, and no test sample becomes
training data. The test share is approximate for small batches (for example 7 of
50 at the default).

## Stiffness maps for MOOSE

The MOOSE graphite input (`validation/rve/rve_paper.i`) reads pores from a
stiffness map, `efactor_<seed>.txt`, rather than from a Gmsh mesh. To make one
for every sample in a batch, run from the repository root with numpy and
matplotlib installed:

```bash
mkdir pore_generator/results/batch-500/efactor
cd pore_generator/results/batch-500/efactor
python ../../../../validation/rve/gunnar_to_moose.py ../seed-*
```

The script writes into the current directory and does not modify the samples.
For each sample it writes `efactor_<seed>.txt` (E/E0 on a 2 μm grid: 1 in matrix,
`modulus_factor` in each effective porosity cell, 1e-4 inside explicit pores) and
`rve_<seed>.png`, then `fig_pore_cdf.png` for all samples. The seed is not
zero-padded: `seed-000007/` gives `efactor_7.txt`, which `rve_paper.i` loads with
`seed = 7`.

For ET-10 samples (`et10_config.json`, dataset-v2) use a grid of half the 1 μm
mesh and the ET-10 input, `validation/rve/rve_et10.i`:

```bash
python ../../../../validation/rve/gunnar_to_moose.py --grid-um 0.5 ../seed-*
```

## Batch meshing

```bash
python -m pore_generator.mesh_batch --batch pore_generator/results/batch-500 --format perforated
```

Gmsh 4.15.2 must be installed in the active environment. `--format` accepts
`perforated` (the default), `material`, or `both`. The script reads successful
entries from `samples.csv`, including samples retained after interrupted
generation, and meshes the selected representations sequentially.

Rerunning skips completed outputs after checking the saved geometry, geometry
hash, mesh inspection results, summary, and perforated compatibility metadata.
Incomplete or inconsistent outputs are preserved and recorded as failures that
require manual inspection and cleanup. Mesh summaries created without a geometry
hash cannot be skipped. No existing mesh is deleted or overwritten.

`meshing.csv` contains the latest invocation's seed, relative sample directory,
representation, status (`generated`, `skipped`, or `failed`), and error. Rows are
flushed after each representation. Individual mesh failures are recorded while
processing continues; missing dependencies and filesystem errors stop the run.
Any mesh failure produces a nonzero exit status. Ctrl+C exits with status 130
and retains existing outputs and CSV rows.

## Parameters and modeling assumptions

| JSON key | Default | Meaning |
| --- | --- | --- |
| `size_mm` | 1.0 | Side length of the square |
| `radius_mu` | 2.941 | Mean of the natural logarithm of radius in micrometers |
| `radius_sigma` | 0.703 | Standard deviation of that logarithm |
| `min_radius_um` | 1.0 | Lower radius cutoff; smaller draws are resampled |
| `max_radius_um` | 1000.0 | Upper radius cutoff; larger draws are resampled (the default is no cap in practice) |
| `geometric_radius_um` | 20.0 | Minimum radius represented geometrically |
| `target_porosity` | 0.20 | Target area fraction, including small pores |
| `clearance_um` | 0.0 | Minimum pore-to-pore and pore-to-boundary gap |
| `mesh_size_um` | 4.0 | Target triangle size |
| `effective_cell_um` | 50.0 | Side length of the small-pore effective porosity cells; must divide `size_mm` evenly |
| `merge_share` | 0.0 | Share of pores placed overlapping or touching an existing pore, forming merged pores (see below); 0 keeps all pores separate |

Defaults use the radius distribution in Chakraborty, Sabharwall, and Carroll
(2016), *A phase-field approach to model multi-axial and microstructure dependent
fracture in nuclear grade graphite*, Section 3, Figure 2, and Table 2:
[doi:10.1016/j.jnucmat.2016.04.006](https://doi.org/10.1016/j.jnucmat.2016.04.006).
The distribution is `ln(radius / micrometer) ~ N(2.941, 0.703²)`, truncated below
1 micrometer. These parameters describe radius, not diameter.

Output coordinates and radii are in **millimeters**, with a bottom-left origin,
x pointing right, and y pointing up. The SVG previews flip y for display.

Pore centers are sampled uniformly within the permitted interior. Circles stay
strictly inside the square and do not overlap or touch. Each radius gets up to
10,000 placement attempts; an unplaceable radius aborts generation rather than
being replaced or resized. Sampling above the lower cutoff also has a
10,000-draw limit. Some seeds can fail even at the default porosity.

Generation stops when total pore area first reaches or exceeds the target.
Actual porosity and overshoot are recorded. These placement and stopping rules
can affect the empirical radius distribution and are documented modeling choices.
A seed reproduces a sample for the same configuration and Python implementation
and version, recorded in `sample.json`.

Pores below the geometric cutoff are saved and counted in total porosity, but
occupy matrix material in both meshes. Following Chakraborty et al. (2016),
Section 3, they are instead recorded as an effective porosity `f_eff` on a grid
of 50 μm square cells, for the solver to apply as `E_eff = (1 - f_eff) E`. Each
small pore's area is split between cells by exact circle–square overlap and
divided by the full cell area. Material-region meshes contain tagged pore cells;
perforated meshes remove those cells as holes. The exporter assigns no material
properties.

**Merged pores (`merge_share` > 0).** Real ET-10 pores are clustered and
connected, which separate circles cannot reproduce (`pore_stats/README.md`). With
`merge_share` > 0, each pore after the first is, with that probability, placed
with its center within the sum of its radius and that of a randomly chosen
existing pore, so the two overlap or touch; it may overlap any pore. The other
pores keep the rules above. Overlapping circles form one merged pore, recorded
as a shared `cluster` id. Porosity and the effective porosity grid then use the
area of the union, measured on a 0.25 μm pixel grid so overlaps are not counted
twice, and a merged pore is explicit when its area is at least that of a circle
of `geometric_radius_um`; all its circles then share that kind. `pore_count` and
the explicit and small counts count circles; `merged_pore_count` counts merged
pores. Gmsh meshing does not support overlapping circles yet, so merged samples
get no `.geo` files and `mesh` refuses them. The stiffness-map route
(`validation/rve/gunnar_to_moose.py`) handles them unchanged. With
`merge_share` = 0 none of this applies and seeds reproduce the samples made
before the option existed.

## Outputs

Each sample directory contains:

- `sample.json`: configuration, seed, coordinate conventions, pore table, effective porosity grid (rows from the bottom), and statistics.
- `pores.csv`: `id,x_mm,y_mm,radius_mm,kind`, with kind `explicit` or `small`, plus `cluster` (merged pore id) when `merge_share` > 0.
- `effective_porosity.csv`: `x_mm,y_mm,effective_porosity,modulus_factor`, one row per cell center, with `modulus_factor = 1 - effective_porosity`.
- `preview.svg`: all pores, with explicit pores blue and small pores orange.
- `material_mesh/specimen.geo`: matrix and pore regions sharing circle boundaries (not written for merged samples).
- `perforated_mesh/specimen.geo`: the same explicit pores represented as holes (not written for merged samples).

Meshing adds `specimen.msh`, `mesh_summary.json`, and `mesh_preview.svg` to each
selected mesh directory. Meshes use ASCII MSH 4.1 and first-order triangles.
The summary records the geometry hash and reports cell counts, areas, quality,
connectivity, boundary counts, and pore-area error from approximating circles
with straight edges.

| Representation | Surface tags | Curve tags |
| --- | --- | --- |
| Material regions | matrix=1, pores=2 | left=1, right=2, bottom=3, top=4, interfaces=5 |
| Perforated | matrix=1 | left=1, right=2, bottom=3, top=4, hole edges=5 |

Pore-related groups are omitted when there are no explicit pores. Inspection
checks triangle areas and quality, tags, grip locations, matrix connectivity,
area coverage, and pore-edge adjacency, both before and after saving the mesh.

## Solver handoff

`perforated_mesh/geometry.json` contains the dimensions, geometry hash, porosity
fractions, mesh size, and readiness flag expected by John's SEMtoMesh solver.
`porosity` is the meshed hole fraction; analytic explicit, small, and total sample
porosities are recorded separately. The geometry hash is SHA256 of the `.geo`
file, including mesh settings. Readiness indicates that mesh checks passed.

From a SEMtoMesh checkout with its DOLFINx environment active:

```bash
python simulate_fracture.py --image-mesh /absolute/path/to/perforated_mesh --config /absolute/path/to/fracture_config.json --output results/synthetic-fracture --backend cpu
```

Set `geometry.width` and `geometry.height` in the solver configuration to the
sample size (1.0 mm by default), and `mesh.size` to the requested mesh size
(0.004 mm by default). Material parameters, thickness, fracture length scale,
and loading are supplied by the solver configuration.

## Correctness checks

```bash
python -m unittest discover -s pore_generator/tests -v
git diff --check
```

Generator checks use the standard library. The mesh check covers both
representations, a solid square, compatibility metadata, and overwrite
protection. It is skipped when Gmsh is unavailable.
