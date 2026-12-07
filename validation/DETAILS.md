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
