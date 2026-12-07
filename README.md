# Learning Physics Simulators for Predictive Modeling of Material Deformation

[![CI](https://github.com/MikeyGwinn/Learning-Physics-Simulators-for-Predictive-Modeling-of-Material-Deformation/actions/workflows/ci.yml/badge.svg)](https://github.com/MikeyGwinn/Learning-Physics-Simulators-for-Predictive-Modeling-of-Material-Deformation/actions/workflows/ci.yml)

An Oregon State University capstone research project, supervised by Dr. Tianyi Chen and Dr. Chanho Kim.

Phase-field fracture simulations of porous graphite take hours per run. This project trains a particle-based neural simulator on those simulations to predict how a sample deforms, and checks it against Dr. Chen's SEM tests of ET-10 graphite.

| Stage | Path | Status |
|---|---|---|
| Synthetic pore samples (H-451 and ET-10) | `pore_generator/`, `pore_stats/` | Done |
| SEM image to mesh | `sem2msh/` | Done |
| Phase-field fracture in MOOSE (OSU HPC) | `validation/`, `scripts/` | Validated against Chakraborty et al. (2016) |
| Export to particle trajectories | `validation/export/` | Done |
| Particle model (3DPWM) | `modeling/3dpwm/` | Trains on exported simulations |
| Real SEM videos to point tracks | `modeling/data-preprocessing/` | In progress |

Requirements: [docs/requirements.md](docs/requirements.md). Design: [docs/design.md](docs/design.md). Risks: [docs/risks.md](docs/risks.md).

## Quickstart

You need Git and Python 3.12 or newer. On Linux, Gmsh also needs `libGLU` (Ubuntu: `sudo apt-get install libglu1-mesa`).

```bash
git clone https://github.com/MikeyGwinn/Learning-Physics-Simulators-for-Predictive-Modeling-of-Material-Deformation.git
cd Learning-Physics-Simulators-for-Predictive-Modeling-of-Material-Deformation
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r pore_generator/requirements-mesh.txt
python -m unittest discover -s pore_generator/tests -v
```

All tests should pass. Then generate and mesh one sample:

```bash
python -m pore_generator generate --seed 0 --config pore_generator/examples/datasetv0_config.json --output pore_generator/results/seed-0
python -m pore_generator mesh --sample pore_generator/results/seed-0 --format perforated
```

`pore_generator/results/seed-0/` now holds the sample (`sample.json`, `pores.csv`, `effective_porosity.csv`, `preview.svg`) and its mesh.

To run the other test suites, as CI does:

```bash
python -m pip install -r pore_stats/requirements.txt
python -m unittest discover -s pore_stats/tests -v
python -m pip install .
python -m unittest discover -s tests -v
```

## Running on the OSU HPC

- **One simulation run** (pore sample → MOOSE → exported frames): [validation/RUNBOOK.md](validation/RUNBOOK.md)
- **Training the model**: [docs/Using the 3DPWM model.md](docs/Using%20the%203DPWM%20model.md)

## Repository layout

| Path | Contents |
|---|---|
| `pore_generator/` | Synthetic pore samples, Gmsh export, batch generation |
| `pore_stats/` | ET-10 pore statistics and checks of generated samples |
| `sem2msh/`, `benchmark/`, `tests/` | SEM image to mesh ([sem2msh/README.md](sem2msh/README.md)), its HPC benchmark, and its tests |
| `validation/` | MOOSE inputs, validation against the paper, and the exporter |
| `scripts/` | HPC job scripts |
| `modeling/` | The particle model (`3dpwm/`), the original baseline (`gs-particle-dynamics/`), and real-data preprocessing |
| `docs/` | Requirements, design, risks, and RFCs (`docs/rfcs/`) |

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md). AI coding agents should read [AGENTS.md](AGENTS.md).
