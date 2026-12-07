# Requirements

## Problem

Phase-field fracture simulations of porous graphite take hours of HPC time per run. We want a learned particle simulator that predicts how a sample deforms under load much faster. It is trained on those simulations and later checked against Dr. Chen's in-situ SEM tests of ET-10 graphite.

**Research question:** can a particle-based neural simulator trained on phase-field fracture simulations predict how a porous graphite sample deforms 10 load steps ahead, more accurately than simple extrapolation baselines?

## Functional requirements

| ID | Requirement | Acceptance criterion | Status |
|---|---|---|---|
| FR-1 | Generate synthetic porous samples the way Chakraborty et al. (2016) describe: log-normal pore radii, 20% porosity, 1 mm square, reproducible from a seed | CI job `pore-generator`: `test_reproducibility`, `test_geometry_and_porosity`, `test_truncated_log_radius_distribution_and_units` | Done |
| FR-2 | Represent pores under the 20 µm cutoff as effective porosity on 50 µm cells (E_eff = (1 − f)E) | CI job `pore-generator`: `test_circle_rectangle_area`, `test_effective_porosity_grid` | Done |
| FR-3 | Generate a dataset with one command, with a train/test label that depends only on the seed | CI job `pore-generator`: `test_batch_split_labels` | Done |
| FR-4 | Generate samples whose pores match ET-10 graphite | CI job `pore-stats`. `pore_stats.compare_generated` on 8 seeds gives porosity 22.0%, radius KS distance 0.036 and a correlation curve within 0.034 of the ETU-10 CT data (`docs/et10-pore-statistics.md`) | Done |
| FR-5 | Turn an SEM image into a calibrated 2D Gmsh mesh (`sem2msh`) | CI job `sem2msh` (`tests/test_api.py`) | Done |
| FR-6 | Run the Chakraborty phase-field fracture model in MOOSE on the OSU HPC and reproduce the paper | Peak stress within 15% of the paper, and the two finest meshes within 5% of each other. Result: RVE peak 10.94 vs 10.71 MPa (+2.2%); SENT +7.5%, finest meshes 1.7% apart (`validation/DETAILS.md`) | Done |
| FR-7 | Export each MOOSE run as the same set of points in every frame, with frames evenly spaced in applied strain (format `lps-npz-v1`) | `validation/export/check_npz.py` passes on sample set v1 (6 runs) | Done |
| FR-8 | Train the particle model on exported simulation data and report test error | A training run on an HPC GPU node writes `metrics.jsonl` with `position_mae` on the test scenes | Done |
| FR-9 | Turn Dr. Chen's SEM videos into point tracks the model can read (AllTracker) | `modeling/data-preprocessing` writes the model's dataset layout for one video | In progress |
| FR-10 | Predict point displacements 10 load steps ahead on held-out samples | Beats all three baselines on the success metric | Not started |

## Non-functional requirements

| ID | Requirement | How it is checked |
|---|---|---|
| NFR-1 | Every sample and run can be reproduced | `sample.json` and `batch.json` record the seed, config and Python version; each MOOSE run keeps its input file (`test_reproducibility`) |
| NFR-2 | Confidential SiC/SiC data never enters the repo or an external AI tool | Rules in `AGENTS.md`; reviewers check every PR |
| NFR-3 | A dataset fits the HPC time we have | One H-451 dataset run takes about 1 h on 12 cores (`validation/RUNBOOK.md`) |

## Constraints

Limits we did not choose:

- **C-1** All simulation and training runs on the OSU HPC (Slurm, shared allocation). We have no other compute.
- **C-2** MOOSE comes as INL's container image, run with Apptainer through `scripts/moose_container.sbatch`.
- **C-3** The physics model is the phase-field method of Chakraborty et al. (2016), the paper Dr. Chen supplied.
- **C-4** The model starts from Dr. Kim's particle dynamics model (3DPWM). Its dependencies require Python 3.11, PyTorch 2.8 and a CUDA GPU node.
- **C-5** Real data is limited to Dr. Chen's existing in-situ SEM tests of ET-10 (machined, unpolished surfaces; frames about 5 ms apart, some 6 ms). We cannot run new experiments.
- **C-6** The repo is public. ET-10 data is approved for it; the partner company's SiC/SiC data must stay private.

## Success metric

Mean position error 10 load steps ahead on samples the model has never seen, compared with three baselines:

- zero motion
- constant increment (repeat the last step's motion)
- load-scaled increment

## Non-goals

- Stress or force as a model output
- 3D simulation
- Fatigue, temperature or irradiation effects
- Building a new point tracker or physics model
- Running new experiments
- Real-time deployment or a full digital twin

## Open questions

- How should the model be conditioned on the load?
- How should the very small displacements (about 0.03 µm per frame) be normalized?
- What tensile strength should the ET-10 simulations be calibrated to? (25 MPa is a placeholder.)
- When will the SiC data arrive?
