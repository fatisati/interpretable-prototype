# Pentimalli 2025, CosMx NSCLC in 3D (development set for the spatial task)

Pentimalli et al. 2025, *Cell Systems*, doi:10.1016/j.cels.2025.101261. Data: Zenodo
10.5281/zenodo.15240431. Download: `docs/runbook.md` (section 1, tier-1 script). This is the
"NSCLC_3D" dataset used in the earlier spatial experiments (`ss28nsc` = its section 28).

Role: **development set only**. scProto's loss was tuned on one section of it.

File used: `datasets/raw/pentimalli2025_nsclc3d/preprocessed_objects/preprocessed_objects/cosmx.h5ad`
(the zip also holds `cosmx.rds`, `tumor.rds`, `fibroblasts.rds`). Counted by us, 2026-11-28:

- 340,644 cells x 960 genes. `X` and `layers['counts']` are raw integer counts; `layers['SCT']` is normalized.
- **One tumor, one patient.** 6 serial sections (`section_4` … `section_34`), 55k–58k cells each.
- `celltypes`: 18 types. Largest: Fibroblasts 89,550, Tumor cells 59,999, Macrophages 52,745.
- `niches_3D`: 10 niches + `Excluded`. **Sections 4 and 34 are entirely `Excluded`** (the 3D
  neighbourhood needs a section on both sides), so only 4 sections carry niche labels
  (218,378 cells). `niches_2D`: 9 niches + `Excluded`, same pattern.
- Niches were defined from the cell-type composition of each cell's neighbourhood, so they are
  independent of the cell's own expression but not of the cell-type labels.
- Also: `fibroblast_subclusters` (6), `EMT_niche` (24,496 cells inside), `tumor_pseudotime_rank`,
  `obsm['spatial']`.

Limits: no patient replication. Sections are 4 slices of the same tissue, so agreement across
sections shows a difference is repeatable in this tumor, nothing more.

Paper text: the published version is not open access. The bioRxiv preprint (2023,
doi:10.1101/2023.05.10.539644) is saved next to the data (git-ignored).

## Environment (audit, Mac Studio, 2026-11-28)

Python 3.11.18, anndata 0.12.19, pandas 2.3.3, numpy 2.4.6, scipy 1.17.1 (conda env `scproto-spatial`).
