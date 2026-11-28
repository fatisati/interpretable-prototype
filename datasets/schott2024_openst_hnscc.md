# Schott 2024, Open-ST, metastatic lymph node of a head and neck cancer (3D)

Schott et al. 2024, *Cell*, doi:10.1016/j.cell.2024.05.055 (not open access; the bioRxiv
preprint 10.1101/2023.12.22.572554 could not be fetched by script on 2026-11-28, so no paper
text is saved and no control list exists yet). Data: GEO GSE251926. Download and conversion
commands: `docs/runbook.md`. Output:
`datasets/processed/schott2024_openst_hnscc/schott2024_lymph_node_3d.h5ad`.

Why it is on the list: whole transcriptome at single-cell resolution, so new marker genes can
be found, which the 300-1,000-gene panels do not allow.

Downloaded 2026-11-28: `GSE251926_metastatic_lymph_node_3d.h5ad.gz` (2,309,204,446 bytes,
sha256 `e9ef3b5f8aa27d9db7c96272b84ba6723bd6af138b978e4c5922586baed28925`). Not downloaded:
`GSE251926_RAW.tar` (35 GB; the other samples and raw output).

Counted by us, 2026-11-28:

- 1,097,769 cells x 28,943 genes. **One patient, one lymph node**, 19 serial sections
  (27,542-82,583 cells each).
- The authors' `X` is log-normalized; raw integer counts are in `layers['raw']` (the converter
  keeps those). Median 594 counts and 394 genes per cell: sparse.
- `annotation`: 17 labels. Tumor 278,558; Plasma_IgG 212,324; unknown 126,317; M1_macrophages
  124,925; Germinal_Center_Plasma_IgM_B_cell 92,834; T_cell 62,736; CAF 53,649;
  High_Endothelial_Venules 50,704; Fibroblasts 31,669; Plasma_IgA 27,009; Tumor_Keratin_Pearl
  17,907; CAM 13,907; then five labels under 2,500 cells.
- No niche or region labels are deposited. `obsm['spatial']` (2D, per section) and
  `obsm['spatial_3d_aligned']`.

Things to keep in mind:
- No replication across patients. Sections are slices of the same tissue: agreement across
  sections shows a difference is repeatable in this node, nothing more.
- The cell-type labels are coarse (e.g. one `T_cell` label, a merged germinal-centre / IgM
  plasma / B-cell label), so differences inside a label will often be known subtypes.
- Open-ST captures transcripts on a 0.6 um grid and assigns them to segmented cells; neighbour
  transcript spillover should be expected.

## Environment (conversion, Mac Studio, 2026-11-28)

Python 3.11.18, anndata 0.12.19, pandas 2.3.3, numpy 2.4.6, scipy 1.17.1 (conda env `scproto-spatial`).
