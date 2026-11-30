# ET-10 Pore Statistics for the Pore Generator

Gunnar Larsen, 2026-11-30. Code: `pore_stats/` and `pore_generator/examples/et10_config.json`.

## The question

The pore generator used the H-451 pore distribution from Chakraborty et al. (2016). Dr. Chen's
samples are ET-10, so the team asked for ET-10's porosity, pore size distribution, pore shape and
orientation, spacing and clustering, plus a literature check for other microstructure features that
drive fracture, and a generator that produces pores like ET-10's.

## Answers

| Statistic | Value used | Source | Confidence |
|---|---|---|---|
| Porosity | 22% | ETU-10 pore content 22% [1]; ET-10 total 24.1% by mercury porosimetry, bulk density 1.725 g/cm3 [2] | Good |
| Pore size (2D section radius) | Log-normal, mu 0.908, sigma 0.433 (median 2.5 um), 1-5.5 um | ETU-10 X-ray CT, ~1 um voxels [1], sliced to 2D (`pore_stats/et10_reference.py`) | Good above ~2 um |
| Arrangement | Clustered and merged pores, `merge_share` 0.7 | Matches the ETU-10 two-point correlation [1] within 0.034; Clark-Evans 0.72 vs 0.72-0.88 for the SEM pits | Good |
| Shape | Long/short axis about 2 | Literature [3, 4]; merged circles reproduce it | Fair |
| Orientation | No preferred direction | SEM pits (strength 0.05-0.09 of 1); ET-10 is isostatically pressed | Fair |

For comparison, H-451 pores have a median radius of 18.9 um, about 8 times larger.

## Why not from Dr. Chen's SEM images

The images show machined, unpolished surfaces taken with the secondary-electron detector, where
brightness follows surface tilt and machining smears graphite dust into pores. Across 1.74 mm2 of S1
images, dark pits cover 0.4-2.8% of the area depending on the threshold, against 22-24% porosity. Run
next to a no-pore control (random texture), the pits show the same axis ratio as noise (about 2), so
shape is not measurable from them, but they cluster where noise does not (Clark-Evans 0.72-0.88 vs
1.03-1.19). Pore sizes therefore come from CT, and the images are used only for clustering and
orientation.

## Method

1. Digitize the ETU-10 pore volume vs equivalent sphere diameter curve [1, Fig. 3].
2. Convert volume per size bin to pore counts, then slice the spheres with random planes: a plane
   hits a sphere with probability proportional to its size, at a random height. The result is the
   circle radii a 2D section shows.
3. Fit the generator's truncated log-normal. A plain fit puts 15% of the pore area in pores of 5 um
   and up where the data has 4%, so the radius is capped at 5.5 um (new `max_radius_um`), which also
   matches the mean pore area.
4. Separate circles match sizes and porosity but not the arrangement (correlation falls to 0.1 at
   4.2 um vs 7.8 um for ET-10). With the new `merge_share`, a share of pores is placed overlapping
   or touching an existing pore; 0.7 reproduces the CT correlation curve. The CT paper also split
   ET-10's connected pore network into fragments to size it, which is what the circles represent.

Validation over 8 seeds of `et10_config.json`: porosity 22.0%, radius KS distance 0.036,
correlation 0.62 / 0.33 / 0.15 / 0.07 at 2 / 4 / 6 / 8 um vs 0.62 / 0.36 / 0.17 / 0.09 for ET-10.

## Literature check: other features that drive fracture

- Filler grain size: about 15 um for ETU-10 [1], about 20 um for fine-grained grades [2].
- Binder: about 15-20% of ET-10's mass [2].
- Closed porosity: 5.5-7.3% of ET-10's volume is closed pores [2]; open porosity above 0.6 um is
  about 15%.
- Micro-cracks (thin cracks inside filler particles): about 3% porosity in IG-110 [4], below our
  resolution and not modeled.
- Pores carry most of the porosity in a few large pores, and pore area follows a roughly
  logarithmic distribution [3].

## Open questions for the simulation team

- **Domain and mesh.** ET-10 pores are much smaller than the 4 um elements of `rve_paper.i`. The
  config proposes a 0.25 mm square with 1 um elements (same element count as now) and holes for
  merged pores of 3 um equivalent radius and up, which is 85% of the pore area.
- **Phase-field length.** The current 10 um is larger than almost all ET-10 pores and would need to
  shrink with the mesh, which changes the simulated strength.
- **Stiffness map grid.** `gunnar_to_moose.py` uses a 2 um grid; 1 um elements need a finer one.
- **Meshing merged pores.** Gmsh export does not support overlapping circles yet; merged samples go
  to MOOSE through the stiffness map only.
- **Hole rule.** A merged pore becomes a hole by area (equivalent radius); a thickness-based rule is
  an alternative if thin chains of small pores cause trouble.

## Limits

- ETU-10 is the high-purity version of ET-10; purification removes impurities, not pores, but this
  should be confirmed with Dr. Chen.
- The CT resolves pores above about 2 um; finer porosity is folded into the 22% target.
- The CT curves were digitized from a figure (accurate to a few percent) and are not in the repo.
- Pores are circles in 2D; merging gives irregular shapes, but there are no elongated single pores.

## Next steps

1. A polished, resin-impregnated section of a broken ET-10 sample from Dr. Chen (backscatter or
   optical, about 0.5 um per pixel, several mm2), which `pore_stats/measure.py` can measure directly.
2. Ask the authors of [1] or [2] for their ET-10 CT volumes, to slice into true 2D sections.
3. Gmsh meshing of merged pores (OpenCASCADE boolean union).
4. Run the ET-10 config through MOOSE once the questions above are settled.

## References

1. J. D. Arregui-Mena et al., "Using porous random fields to predict the elastic modulus of
   unoxidized and oxidized superfine graphite," ORNL accepted manuscript, OSTI 1874664.
   https://www.osti.gov/pages/servlets/purl/1874664
2. Zhao et al., "Study of the Oxidation Behavior of Fine-Grained Graphite ET-10 by Combining X-ray
   uCT with Mercury Porosimetry," Nanomaterials 12 (2022) 4354. https://doi.org/10.3390/nano12244354
3. J. Kane et al., "Microstructural characterization and pore structure analysis of nuclear
   graphite," J. Nucl. Mater. 415 (2011) 189-197. https://doi.org/10.1016/j.jnucmat.2011.05.053
4. Huang and Tang, "A statistical analysis of pores and micro-cracks in nuclear graphite,"
   arXiv:2106.02321 (2021). https://arxiv.org/abs/2106.02321
5. A. K. Chakraborty, P. Sabharwall, M. C. Carroll, "A phase-field approach to model multi-axial
   and microstructure dependent fracture in nuclear grade graphite," J. Nucl. Mater. (2016).
   https://doi.org/10.1016/j.jnucmat.2016.04.006
