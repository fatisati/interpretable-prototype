# Vannan 2025, Xenium lung fibrosis (spatial pick 3)

Vannan, Lyu et al. 2025, *Nature Genetics* 57:647–658, doi:10.1038/s41588-025-02080-x.
Data: GEO GSE250346. Download: `datasets/lung_fibrosis.md`. Conversion (R `.rds` → `.h5ad`):
`docs/runbook.md`, section 1. Output: `datasets/processed/vannan2025_xenium/vannan2025_xenium.h5ad`.

Role: **test set with many patients** for the spatial task (`tasks/spatial_metacells.md`).
Picked 2026-11-29, see `docs/dataset-options.md`.

## Context in short

- **Disease:** pulmonary fibrosis (PF, mostly IPF). The lung slowly turns into scar tissue.
- **Tissue:** small round tissue cores. Some come from control lungs, the rest from PF lungs, sampled from less and more scarred areas.
- **Measurement:** each cell is measured in place, keeping its position (Xenium, 343 chosen genes).
- **Main story of the paper:** scarring follows a timeline. Healthy air sacs first lose some cell types (capillary cells, AT1 cells). Then the lining cells take on a "transitional", airway-like look, activated fibroblasts appear, and macrophages pile up in the air spaces.
- **Main claim relevant to us:** some cell states sit almost only in one niche.
  - **Aberrant basaloid cells** (label `KRT5-/KRT17+`): 96% are in transcript niche T3, at the front where scarring meets healthy lining.
  - **Activated fibroblasts** (CTHRC1, FAP, POSTN): concentrated under remodeled lining and in fibroblastic foci (small active scar spots).

## Labels in the file

All labels are per cell.

| Column | What it is | Values | Independent of the cell's own expression? |
|---|---|---|---|
| `final_CT` | cell type, from the authors | 47 types (e.g. AT2, Alveolar FBs, Activated Fibrotic FBs, KRT5-/KRT17+, CD8+ T-cells, SPP1+ Macrophages) | no (clustering) |
| `final_lineage` | broad lineage | 4 (epithelial, endothelial, immune, mesenchymal) | no |
| `path_region` | **pathologist region**, drawn on the tissue image (H&E stain) | 25 region types, e.g. Fibrosis, Fibroblastic Focus, Normal Alveoli, Small Airway, Epithelial Detachment, Granuloma; `''` = in no drawn region; `multiple` = in more than one region type | **yes: the label to trust** |
| `path_instance` | which drawn region, e.g. `<sample>_fibroblastic_focus_3` | | yes |
| `CNiche` | authors' niche from which cell types are nearby | C1–C12 | partly (uses cell-type labels) |
| `TNiche` | authors' niche from nearby transcripts | T1–T12 | **no**: carries neighbors' RNA ("spillover") |
| `patient`, `sample` | 35 patients, 45 tissue cores | | |
| `obsm['spatial']` | cell centre x, y (per sample) | | |
| `obsm['niche_composition']` | 47 numbers per cell: the cell-type mix around it | | |

Use `path_region` as the niche label. On `TNiche`, Mahmoud's screen found 161 of 181
"niche-dependent" pairs, and many were spillover, e.g. collagen "up" in T cells in
scar niches. On `path_region` it found 38 of 162.

## Counts

Counted by Mahmoud on the Mac Studio, 2026-11-28, from the same GEO file. They will be
rechecked on our own conversion.

- **Size:** 1,630,319 cells × 343 genes; 35 patients, 45 samples (10 control samples, 225,137 cells).
- **`X`:** raw counts, whole numbers, **nucleus only** (RNA inside the nucleus, not the whole cell). No normalization, no gene filtering.
- **Pathologist regions:** 770,092 cells (47%) sit in one. 5,967 are `multiple`.
  - Largest: Fibrosis 197k, Minimally Remodeled Alveoli 128k, Normal Alveoli 83k.
  - Fibroblastic Focus: only 2,102 cells.
- **Size per sample:** ~36k cells on average. For quick work, take 3–4 PF samples (~100–150k cells).

## What the paper claims (niche-related)

Full list with ids and genes, written from the paper before looking at any of our output:
`discovery/controls/vannan2025_xenium.md` on branch `spatial-discovery` (33 claims). The
main ones:

| Cell type | Niche | Claim |
|---|---|---|
| KRT5-/KRT17+ (aberrant basaloid) | T3 / C3 / Epithelial Detachment | 96% of them in T3. Express COL1A1, MMP7, SOX4, SOX9. |
| Activated Fibrotic FBs | under remodeled lining; fibroblastic foci; T6 | Marked by CTHRC1, FAP, POSTN. |
| Alveolar vs SPP1+ macrophages | air spaces (C11) | FABP4+ inside air sacs, SPP1+ in the tissue between them. SPP1+ rise with severity. |
| AT2 and other lining cells | along the scarring timeline | Expression changes within the cell type. Genes are only in a supplement table we haven't seen. |

**The gap the paper leaves open**, which is what we need: it **never tests one cell type
across niches**. That is, it never asks whether cell type X in region A expresses gene Y
more than X in region B. It only reports niche-specific states that it gave their own
cell-type label (basaloid, activated fibroblasts, SPP1+ macrophages).

## Why it fits the spatial task

- **Need 1, spatial data with cell-type and niche labels:** ✓. The niche labels from pathologists don't come from expression at all.
- **Need 2, a cell type that changes with niche:** ✓.
  - Known biology: activated fibroblasts under a broad "fibroblast" label.
  - Mahmoud's screen, within one cell type, across pathologist regions. These are known states from other papers, recovered here:
    - CD8 T cells in small airways: ITGAE up, GZMK and KLRG1 down. These are tissue-resident memory T cells (T cells that settle in the tissue). The signal survives the spillover check at 95–100%.
    - Alveolar fibroblasts in fibroblastic foci: CTHRC1, POSTN and collagens up.
    - Venous endothelium near small airways: COL15A1 and PLVAP up.
- **Need 3, baselines don't separate these niches:** partly. Mahmoud measured "lift" = how much more often same-type, same-niche cells share a group than chance; 1 means the grouping ignores niches.
  - Expression-only grouping: lift about 1.8–1.9 on two samples. So it mixes niches, but not completely.
  - BANKSY (a method that adds each cell's neighbors to its expression) at lambda 0.2: lift 3.4–4.0. Lambda sets how much weight the neighbors get.
  - So there is room for a spatially guided method to do better.
- **Need 4, several slides or donors:** ✓. 35 patients, so a result can be checked across people.

## Cautions

- **343 genes only.** A niche program is visible only if its genes are on the panel.
- **Nucleus-only counts:** less RNA per cell, so small changes are harder to see.
- **Spillover:** a neighbor's RNA can be counted in the wrong cell. The paper says this contamination "is nonrandom". Check every hit with Mahmoud's `discovery/spillover_check.py`.
- **Fibroblastic foci are rare:** 2,102 cells in total, so per patient and per cell type they get small.
- **Sample names:** the pathologist table uses old, pre-publication sample names. The converter joins on cell barcode + position instead, which matches every annotated row. Never join on `full_cell_id`: that matches only the 10 control samples.

## Environment

Mahmoud's conversion (Mac Studio, 2026-11-28): R 4.5.3, SeuratObject 5.4.0, Matrix 1.7.6
(the object was built with Seurat 3.1.5.9900); Python 3.11.18, anndata 0.12.19, pandas 2.3.3,
numpy 2.4.6, scipy 1.17.1.

Our conversion (Windows): to be filled in after the run. The versions also go into
`vannan2025_xenium.json` automatically.
