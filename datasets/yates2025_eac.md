# Yates 2025 (Van Allen lab), Xenium 5K + snRNA-seq, esophageal adenocarcinoma

Yates et al. 2025, *Cell Reports Medicine* 6(6):102188, doi:10.1016/j.xcrm.2025.102188 (open
access, PMC12208317). Senior author Eliezer Van Allen (Dana-Farber), whom Mahmoud knows; a
possible collaborator for experimental follow-up. Download and conversion commands:
`docs/runbook.md`. Output: `datasets/processed/yates2025_eac/yates2025_eac_xenium.h5ad`.

Why it is on the list: a 5,000-gene Xenium panel at single-cell resolution with
whole-transcriptome single-nucleus RNA-seq from the same cohort. That is the pairing the
"assign dissociated cells to niche states" test needs.

## Data

| Part | Where | Access | State on the Mac Studio |
|---|---|---|---|
| Xenium and Visium, raw and processed | Zenodo 10.5281/zenodo.15341263, `Zenodo_upload.zip` (4,719,775,708 bytes with the README; md5 `96d0a52c88157b5a9179a25154f8b3f1`, matches Zenodo), CC-BY-4.0 | open | downloaded 2026-11-29, converted |
| snRNA-seq, processed | Broad Single Cell Portal SCP3028, `scp-portal-h5ad-transcriptomic.h5ad` (5.2 GB; portal reports 72,552 nuclei, 21,444 genes) | public study; download needs a portal sign-in | **not downloaded** |
| snATAC-seq, processed | Single Cell Portal SCP3029 (33,966 nuclei) | same | not downloaded |
| Raw reads | dbGaP phs003438.v1 | controlled | not requested |
| H&E / morphology images | not deposited; on request with IRB and a data use agreement | | |

Per the paper: Xenium was run on 6 samples from 3 patients that also have other data and on 10
samples from 3 further patients profiled by Xenium only. The deposited processed file holds
one entry per patient (6). Which Xenium patients also have snRNA-seq is not checked yet (needs
the SCP file and Table S1).

## Counted by us, 2026-11-29 (processed/Xenium.h5ad)

- 558,318 cells x 4,999 genes; 6 patients, all primary tumors of the gastroesophageal junction
  (`sample_info.csv`): P8 175,476; P11 141,505; P10 90,855; P12 69,853; P13 58,231; P4 22,398.
- The authors' `X` is log1p(CP10K); raw integer counts are in `layers['counts']` (the converter
  keeps those). **Median 115 counts and 97 genes per cell**: sparse, like the Zeng data.
- `Cell_type`: 17 labels. Carcinoma 163,304; Inflammatory CAF 76,672; TAM2 62,154; Epithelial
  47,410; B 43,294; TAM1 41,170; Muscle 32,741; Endothelial 19,957; T 18,414; DC 15,173;
  Adipose CAF 8,537; Treg 8,093; Fibroblast 8,075; Epithelial (Pre-cancerous) 7,904;
  Nerve/adrenal 2,546; Adipocyte 2,468; Mast 406.
- Niche label: `cluster_cellcharter`, 8 CellCharter clusters shared across samples (the
  converter names them `CC1`..`CC8`). They are built from expression of neighbouring cells, so
  they are not independent of expression (compare Vannan's transcript niches).
  Several are nearly patient-specific: CC6 is 99.8% P8, CC7 is 82% P8, CC8 is absent from three patients.
- `cNMF_1..5`: the authors' five malignant program scores, carcinoma cells only.
- Segmentation is the authors' Cellpose run; the deposited `cell_boundaries.parquet` is the
  instrument's own segmentation, not the one used.
- Visium (5 samples, 3 patients, one liver metastasis) is spot-level and not used here.

## First screen (single-cell niche ground truth)

`results/spatial_discovery/yates2025_eac/`:
- Across-patient rule (default): 12 pairs testable, 0 with a change. Six patients and
  patient-specific niches leave too few shared pairs.
- Combined-samples rule, at least 3 patients, effect floor 0.1: 45 pairs testable, 37 with a
  change. Clearest pattern: an inflammatory myeloid niche (CC5), where TAM1 and DC raise IL1B,
  PLAUR, PTGS2, OSM, SOCS3, PFKFB3 and the same genes fall in the other niches; B cells lose
  plasma-cell genes (XBP1, MZB1, DERL3) outside their main niche, which is likely label
  granularity (B and plasma cells under one label). No spillover check run yet. SOX2-OT, SOST,
  SNHG15 and EEF1G recur across unrelated cell types and look technical.

## Things to keep in mind

- Six patients: the smallest possible across-patient p-value is coarse; use the combined rule.
- Niche labels are expression-derived and partly patient-specific.
- No control list of the paper's findings is written yet.

## Environment (conversion and screen, Mac Studio, 2026-11-29)

Python 3.11.18, anndata 0.12.19, pandas 2.3.3, numpy 2.4.6, scipy 1.17.1 (conda env `scproto-spatial`).
