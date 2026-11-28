# Sun 2025, MERFISH aging mouse brain (coronal cohort)

Sun et al. 2025, *Nature*, doi:10.1038/s41586-024-08334-8 (open access; PDF saved next to the
data, git-ignored). Data: Zenodo 10.5281/zenodo.13883177. Download and conversion commands:
`docs/runbook.md`. Output: `datasets/processed/sun2025_merfish_aging/sun2025_aging_coronal.h5ad`.

Why it is on the list: the paper's "proximity effects" (cells near T cells or near neural stem
cells differ from matched cells far away) are positive controls of a hard kind: small effects,
many animals.

Downloaded 2026-11-28: `aging_coronal.h5ad` only (4,227,749,424 bytes, sha256
`fd8952a6e5cbbc4a1d3f421a06e2ba765f2129ef8afdb8902223ab014b9bfad1`). Not downloaded:
`aging_sagittal.h5ad` (2.5 GB), `reprogramming.h5ad` (3.2 GB), `exercise.h5ad` (2.6 GB).

Counted by us, 2026-11-28:

- 1,453,144 cells x 300 genes, 20 mice, one coronal section each, ages 3.4 to 34.5 months,
  10 slides (2 mice per slide), 2 batches. 49,634-86,801 cells per mouse.
- `X` is float32 holding whole numbers (row sums equal `barcodeCount`); the converter rounds to
  integers. Median 541 counts per cell.
- `celltype`: 18. Rare ones: T cell 1,042 (7 to 102 per mouse), B cell 740, Neutrophil 1,175,
  NSC 2,582, Neuroblast 3,823.
- `region`: CTX 689,726; STR 625,955; CC/ACO 117,875; VEN 19,588. `subregion`: 7.
- Coordinates are centroids in microns, centred on the section.
- Added by the converter: `dist_T_cell`, `dist_NSC` (microns to the nearest T cell / NSC in the
  same section) and ring columns (0-30, 30-60, 60-100, >100 um). 6,436 cells lie within 30 um
  of a T cell, 11,843 within 30 um of an NSC.

Things to keep in mind:
- **"Near an NSC" is mostly anatomy.** NSCs sit at the ventricle (1,764 of 2,582 in `VEN`), so
  an unmatched near-vs-far comparison compares the subventricular zone with the rest of the
  brain. Always match on `subregion` (`--stratify subregion`).
- The paper's own near cutoff differs by subregion (17.9 to 27.2 um) and its "far" cells are the
  farthest matched cells of the same type, subregion and animal; details in
  `discovery/controls/sun2025_merfish_aging.md`. Our fixed 30 um ring is a simplification.
- The T-cell effect is small: about 0.01 to 0.07 log units per gene. It is consistent across
  mice (15 to 19 of 20), so it needs an across-animal test with a small effect floor.

## Environment (conversion, Mac Studio, 2026-11-28)

Python 3.11.18, anndata 0.12.19, pandas 2.3.3, numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1
(conda env `scproto-spatial`).
