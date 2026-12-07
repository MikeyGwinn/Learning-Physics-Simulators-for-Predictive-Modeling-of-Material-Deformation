# MOOSE validation: replicating Chakraborty, Sabharwall & Carroll (2016)

Phase-field fracture runs in MOOSE that reproduce the benchmarks in
P. Chakraborty, P. Sabharwall, M. C. Carroll, "A phase-field approach to model multi-axial and
microstructure dependent fracture in nuclear grade graphite," J. Nucl. Mater. 475 (2016).

Everything runs on the OSU HPC through INL's MOOSE container (`scripts/moose_container.sbatch`).

## What is here

| Path | What it does |
|---|---|
| `sent/sent_paper.i` | SENT benchmark (paper Sec. 2, Fig. 1, Table 1): 1 x 1 mm notched plate, half model by symmetry. Parameters `h` (element size at the crack plane) and `bias` (mesh grading) at the top of the file |
| `sent/viz_sent.py` | Stress-strain vs the paper's Fig. 1b, damage profile across the crack vs Eq. 1, damage maps, crack-tip position, GIF |
| `sent/compare_sent.py` | Mesh study (Check 2): peak stress vs h/l for several runs, extrapolated to h -> 0 |
| `rve/rve_paper.i` | H-451 graphite RVE (paper Sec. 3-4.1, Figs. 3-5, Table 2): 1 x 1 mm, porosity 0.20, pores as very low stiffness regions |
| `rve/gunnar_to_moose.py` | Turns a sample from the team's pore generator (`pore_generator/`, PR #24) into the stiffness map the RVE input reads. Does not modify the generator's outputs |
| `rve/rve_et10.i` | ET-10 RVE for the dataset-v2 pore layouts: 250 um square, 1 um mesh, calibrated E and g_c, snapshots with displacements every 0.01 um for the trajectory exporter (see "ET-10 calibration") |
| `rve/calibration_summary.py` | Reads the calibration runs, prints RVE modulus, peak stress and mesh/size checks, and suggests round-2 values of E and g_c |
| `../scripts/et10_calibration.sh` | Sets up and submits the round-1 calibration jobs on the HPC (`--dry-run` to preview) |
| `rve/viz_rve.py` | Stress-strain vs the paper's Fig. 4, damage maps with pores (Fig. 5), GIF |
| `exo_anim.py` | Animation of any run from its Exodus file, every saved step; options for pores, mirrored half models, magnified deformation, zoom with mesh edges, dark mode |
| `paper_digitized/` | Curves digitized from the accepted manuscript (Fig. 1b, Fig. 4), used as comparison targets |

## How to run (RVE example)

```bash
# 1. microstructure from the pore generator (PR #24 branch)
python3 -m pore_generator generate --seed 1 --clearance-um 4 --output samples/seed-1
# 2. stiffness map for MOOSE
python3 gunnar_to_moose.py samples/seed-1            # writes efactor_1.txt
# 3. check the input without the queue, then submit
combined-opt -i rve_paper.i --check-input           # inside the container
sbatch -p share,dgx2 -c 16 -t 12:00:00 scripts/moose_container.sbatch $PWD/rve_paper.i
# 4. figures and animation
python3 viz_rve.py rve_paper 1
python3 ../exo_anim.py rve_paper_out.e --pores --curve rve_paper_out.csv --paper rve --warp 20 --dark
```

## ET-10 calibration (`rve/rve_et10.i`)

`rve_paper.i` stays the validated replication of the paper (H-451). `rve_et10.i` is the same model for
the ET-10 pore layouts of dataset-v2 (`docs/et10-pore-statistics.md`), whose pores are about 8 times
smaller. Changes from `rve_paper.i`, all physical choices to be confirmed by the calibration:

| Setting | `rve_paper.i` | `rve_et10.i` | Reason |
|---|---|---|---|
| Square, mesh | 1000 um, h 4 um | 250 um, h 1 um | Same 62,500 elements; pores of 3 um and up resolved as holes |
| l | 10 um | 2.5 um | ET-10 pores (median radius 2.5 um) are smaller than 10 um; keeps h/2l = 0.2, the same mesh bias as the validated runs |
| g_c | 10.68 MPa um | 5.0 MPa um (calibrated, round 2) | RVE peak stress ~25 MPa, a placeholder strength until an ET-10 value is available |
| E | 7600 MPa | 21900 MPa (calibrated, round 2) | Solid modulus that gives an RVE modulus of ET-10's 10.8 GPa |
| Loading | 4 um, at most 0.02 um per step | 1 um, at most 0.005 um per step | Same strain (0.004) and strain per step |
| Snapshots | `c` every 10 steps | `c disp_x disp_y` every 0.01 um (100 frames) | Equally spaced positions for `trajectory_export/` |
| Stiffness map | 2 um grid | 0.5 um grid: `gunnar_to_moose.py --grid-um 0.5` | Half an element |

Round 1 (`scripts/et10_calibration.sh`, 8 jobs): E0-E2 elastic runs to strain 2e-4 (seeds 0-2), F0-F2 full
runs (seeds 0-2), M0 with h = 0.5 um and S0 on a 0.5 mm square (mesh and size checks, seed 0). On the HPC:

```bash
combined-opt -i rve_et10.i --check-input                          # inside the container, in a folder with efactor_0.txt
bash scripts/et10_calibration.sh DATASET_V2 SIZE_CHECK RUNS --dry-run
bash scripts/et10_calibration.sh DATASET_V2 SIZE_CHECK RUNS
python3 validation/rve/calibration_summary.py RUNS --strength-target-mpa X
```

Round 2: set E from the E runs (the elastic response is linear in E) and g_c from the F runs against an
ET-10 strength target (peak ~ sqrt(g_c)), confirm with one run, and check that M0 and S0 are within 5% of
the F runs before running the dataset. Later rounds go in a new RUNS folder:

```bash
SET="E=21900 gc=5.0" JOBS="E F" bash scripts/et10_calibration.sh DATASET_V2 SIZE_CHECK RUNS_ROUND2
```

Round 1 (E 18500, g_c 2.67): RVE modulus 9.13 GPa (plane strain corrected), so E = 21,900 MPa for 10.8 GPa;
peaks 15.1-19.1 MPa over seeds 0-2. Round 2 uses g_c 5.0 MPa um for a placeholder RVE strength of 25 MPa
(IG-110's listed tensile strength, a similar fine-grained grade) until an ET-10 value is available.

Round 2 (E 21900, g_c 5.0), now the defaults in `rve_et10.i`:

| Seed | RVE modulus | Peak stress | Strain at peak |
|---|---|---|---|
| 0 | 11.03 GPa | 28.23 MPa | 0.00294 |
| 1 | 10.57 GPa | >= 22.71 MPa (not past its peak at strain 0.00267) | |
| 2 | 10.81 GPa | 22.33 MPa | 0.00232 |
| Mean | 10.80 GPa (target 10.8) | 25.3 MPa (seeds 0, 2; target 25) | |

- The scaling rule holds: from round 1 to round 2 the peaks rose by 1.475 (seed 0) and 1.470 (seed 2),
  against sqrt(E2 gc2 / E1 gc1) = 1.489 predicted, so a new strength target S only needs gc = 5.0 (S / 25)^2.
- Seed-to-seed scatter of the peak (22-28 MPa, about +-12%) is larger than the remaining calibration error.
- The highest peak is at strain 0.0029 (top displacement 0.74 um), so `u_end` stays 1 um (strain 0.004),
  which leaves room for crack growth after the peak in every seed.
- Seed 0 stalls after its peak in rounds 1 and 2: the time step stays at 1e-5 to 2e-6 um for hours. Seed 2
  gets through, slowly (dt 1.6e-4 um).

Round 3, damage viscosity `visco` (the damage lags the load by about visco x l of top displacement):

| visco | Seed 2 peak | Seeds 0, 1 | Steps after the peak |
|---|---|---|---|
| 1e-3 (round 2) | 22.33 MPa | 28.23, >= 22.71 | seed 0 stalls |
| 1e-2 | 23.78 MPa (+6%) | >= 28.32, >= 23.14 (running) | seed 2 at 3.9e-5 um, slower than round 2 |
| 1e-1 | 30.89 MPa (+38%) | >= 34.74, failed at t = 0.83 | rejected: inflates the peak |

Viscosity raises the peak without speeding up the steps after it, so the stall is the Newton solve, not
the physics. The seed-1 failure was a rounding gap before a snapshot time (fixed with `timestep_tolerance`).
Round 4 keeps visco 1e-3 and lets each step take more Newton iterations (`nl_its`, `opt_its`):

```bash
SET="E=21900 gc=5.0 visco=1e-3 nl_its=30 opt_its=15" JOBS="F" bash scripts/et10_calibration.sh DATASET_V2 SIZE_CHECK RUNS_ROUND4
```

Round 4 (visco 1e-3, nl_its 30, opt_its 15): peaks identical to round 2 (seed 0 28.23, seed 2 22.33 MPa), as
expected for a solver-only change, and seed 1 peaks at 23.56 MPa, so the three-seed mean is **24.71 MPa**
(placeholder target 25; g_c stays 5.0). Every seed now gets past its peak and the round-2 stall point, but
all three slow to dt 1e-5 to 1e-7 um at 0.85-0.89 um and none reaches 1 um in 12 hours.

Wall time (12 cores) to each stress level after the peak, from the snapshot file times:

| Seed | Peak | 75% of peak | 50% | 33% | 20% | At 12 h |
|---|---|---|---|---|---|---|
| 0 | 2.9 h (0.735 um) | 3.4 h | 3.7 h (0.840 um) | 7.5 h | 7.5 h | 19% of peak, 0.850 um |
| 1 | 5.7 h (0.685 um) | 6.3 h | 6.9 h (0.845 um) | not in 12 h | not reached | 33% of peak, 0.862 um |
| 2 | 1.9 h (0.580 um) | 2.7 h | 3.6 h (0.810 um) | 4.0 h | 4.2 h | 12% of peak, 0.886 um |

Past half the peak the main crack has formed and the runs crawl through the last ligaments (5 to 8 hours
for a few hundredths of a um). So `rve_et10.i` now stops each run once the stress falls below
`stop_frac` = 0.5 of its peak (a `Terminator` on a `TimeExtremeValue` of the stress), and round 4's solver
settings (`nl_its` 30, `opt_its` 15) are the defaults. Each run then takes about 4-7 hours on 12 cores and
keeps the peak and the main crack; `stop_frac = 0` runs to `u_end` as before.

## Model: paper vs this input

| Setting | Paper | Here | Status |
|---|---|---|---|
| Energy | AT2, spectral split (Eqs. 5, 8) | `strain_spectral`, `c^2 g_c / 2l` | match |
| Damage law | eta dc/dt = <l lap c + 2(1-c) psi+/g_c - c/l>+ (Eq. 9) | Same terms; `visco` = eta | match |
| Irreversibility | Macaulay bracket on dc/dt | History variable (max psi+) | differs |
| SENT material | E 207 GPa, nu 0.3, g_c 0.0027 GPa mm, l 0.0075 mm, k 1e-6 | Same | match |
| RVE material | E 7.6 GPa, nu 0.18, g_c 10.68 MPa um, l 10 um, eta 1e-3, h 4 um | Same | match |
| Pores | log-normal radii (mu 2.941, sigma 0.703); r >= 20 um explicit, smaller smeared in 50 um cells | Team pore generator; pore stiffness 1e-4 E | match / assumed |
| Solver | Monolithic, backward Euler, PJFNK, ASM + LU | Same | match |
| Loading rate, plane strain/stress | Not stated | 1 (length unit)/s, plane strain | assumed |

## Results so far (Nov 12, 2026)

| Check | Paper | Ours | Note |
|---|---|---|---|
| SENT initial slope | 139.3 GPa | 139.0 GPa | -0.2% |
| SENT peak, h = l/2 | 0.70 GPa | 0.82 GPa (+17.6%) | about 0.74 GPa (+6%) after the AT2 mesh correction; finer meshes rerunning with a direct solver |
| RVE initial slope, 4 um, mean of pore seeds 1-3 | 4256 MPa | 4255 MPa | 0.0% |
| RVE peak, 4 um, mean of pore seeds 1-3 | 10.71 MPa | 10.40 MPa | -2.9%; seeds give 11.78 / 9.80 / 9.62 (about +/-11%) |
| RVE strain at peak, mean of seeds 1-3 | 0.00294 | 0.00276 | -6% |
| RVE mesh, 8 vs 4 um (same seeds) | | peaks change by -3.3%, -1.6%, +1.1% | 8 um is about 12x cheaper |
| RVE viscosity eta x 0.1 (seed 1, 4 um) | | 11.72 vs 11.78 MPa | no effect on the peak; keep the paper's 1e-3 |
| RVE crack pattern | cracks link pores, roughly normal to the load (Fig. 5) | same qualitative pattern | see `results/` |

The first seed-1 run (+14% at 8 um) was a strong pore layout, not a model error: the spread between random
pore layouts (about +/-11%) is larger than the remaining difference from the paper. The paper's 10.71 MPa is a single RVE.
On a mesh of size h the AT2 model behaves as if g_c were about g_c (1 + h/2l); this explains most of the SENT
offset at h = l/2, but changes the RVE peak by only a few percent between 8 and 4 um.

## Final validation results (Nov 16 - Dec 1, 2026)

| Check | Paper | Ours | Note |
|---|---|---|---|
| SENT peak, 3 meshes (h = l/2, l/4, l/8) | 0.700 GPa | 0.824 / 0.801 / 0.787 GPa | extrapolated to h -> 0: 0.753 GPa (+7.5%), the known AT2 mesh effect; the two finest meshes differ by 1.7% |
| SENT initial slope | 139.3 GPa | 139.0 GPa | -0.2% |
| RVE peak, 8 um, 11 pore layouts | 10.71 MPa (one RVE) | 10.94 +/- 1.36 MPa | +2.2%; range 9.32 (seed 13) to 13.98 (seed 5) |
| RVE 8 um vs 4 um, seeds 1-3 | | 12.18 / 9.97 / 9.52 vs 11.78 / 9.80 / 9.62 MPa | +3.4% / +1.7% / -1.0%; 8 um takes 45-80 min on 12 cores, 4 um over 12 h, so the dataset uses 8 um |
| Repeatability, seed 1 at 8 um | | 12.18 MPa twice (Nov 16, Nov 28) | identical |

Per-seed peaks at 8 um (MPa): 1: 12.18, 2: 9.97, 3: 9.52, 4: 11.08, 5: 13.98, 6: 11.39, 8: 10.54, 11: 11.81,
12: 10.49, 13: 9.32, 14: 10.10. Seeds 7, 9 and 10 failed in the pore generator (a large pore could not be placed
at 4 um clearance) and were skipped, not retried with other settings. The method was presented to and approved
by Dr. Chen on Nov 20.

### Energy outputs (tested; added to the inputs with the dataset runner)

Elastic energy (integral of 0.5 sigma:eps with the damaged stress) and fracture energy (integral of
g_c (c^2/2l + l/2 |grad c|^2)), both per um of thickness in MPa um^2, logged every step for the energy
"fingerprints" Dr. Chen asked for. They only read the solution. Check on seed 1 at 8 um (Dec 1):

| Check | Result |
|---|---|
| Peak with vs without the energy outputs | 12.18 vs 12.18 MPa (-0.014%) |
| Before damage: elastic energy / work done by the top boundary | 0.993 |
| End of run: (elastic + fracture energy) / work done | 0.781; the rest is dissipated by the viscous damage law and the history-variable irreversibility, which neither output counts |
| Crack length estimate (fracture energy / g_c) | about 1100 um across a 1000 um sample |

## Next

- ET-10 dataset (dataset-v2 pores, `rve/rve_et10.i` from PR #48) with the energy outputs: 20-run pilot, then about 1000 runs.
- Same RVE with pores as holes, meshed by SEMtoMesh, against pores as soft regions (RFC check 3, multi-pore).
