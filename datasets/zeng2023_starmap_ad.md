# Zeng 2023, STARmap PLUS, TauPS2APP Alzheimer's model

Zeng et al. 2023, *Nature Neuroscience*, doi:10.1038/s41593-022-01251-x (author manuscript
PMC11332722). Data: Zenodo 10.5281/zenodo.7332091. Download and conversion commands:
`docs/runbook.md`. Output: `datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad`.

Why it is on the list: the niche label (distance to the nearest amyloid plaque) comes from a
protein stain, so it is independent of expression, and 2,766 genes is a large panel.

Counted by us, 2026-11-28:

- 72,165 cells x 2,766 genes, raw integer counts. Median 175 counts and 142 genes per cell,
  so single cells are sparse.
- 8 samples = 8 mice: disease and control, at 8 and 13 months, 2 each. 8,034–10,372 cells per sample.
- `top_level_cell_type`: 13. `sub_level_cell_type`: 33 (e.g. Micro1–3, Astro1–3, Oligo1–3).
  The sub-level labels already encode the disease states (Micro3 = disease-associated microglia).
- `region`: Cortex 33,006, Hippocampus 32,640, Corpus Callosum 4,677, Alveus 1,842.
- Plaque files exist for the 4 disease samples only: 88, 99, 136 and 192 plaques.
- `plaque_ring` (disease samples, 36,394 cells): 0–10 um 1,054; 10–20 um 1,557; 20–30 um 1,812;
  30–40 um 2,082; 40–50 um 2,241; >50 um 27,648.

**Units.** Distances are in microns with 0.3167 um per scaled coordinate unit (95 nm voxel,
coordinates scaled by 0.3). The paper's Methods agree: plaques ">400 pixels (~40 um^2)" were
kept, and 400 x 0.3167^2 = 40.1 um^2. Sanity check: microglia are 56% of cells within 10 um of
a plaque, against 7% overall. One approximation remains: the paper dilates the plaque mask,
we use centroid distance minus the plaque's mean radius, so rings differ for irregular plaques.

Limits: 4 diseased animals, 2 per age. Rare glial states have few cells near plaques per
sample (e.g. 18 microglia within 10 um in one 8-month sample).

Table format note: every CSV has a second header row (`TYPE`, Single Cell Portal format).

## Environment (conversion, Mac Studio, 2026-11-28)

Python 3.11.18, anndata 0.12.19, pandas 2.3.3, numpy 2.4.6, scipy 1.17.1 (conda env `scproto-spatial`).
