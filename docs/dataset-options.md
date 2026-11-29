# Dataset options

Every dataset we have considered, split into **spatial** and **non-spatial** and sorted
from smallest to largest. Reorganized 2026-11-29. Numbers marked "(lit.)" come from
papers and haven't been checked by us. Everything else was counted by us.

**Where each one came from:**
- **Ours:** our own literature search (2026-11-22/23), including the Islander/scGraph paper.
- **Mahmoud review:** his critical review, `feedback/clean-v2-critical-review.html` (PR #5).
- **Mahmoud branch:** downloaded and audited by Mahmoud on branch `spatial-discovery`.
  The dataset docs there (`datasets/*.md`) are not merged into `clean-v2` yet.

## Picked for the spatial task (2026-11-29)

Task: `tasks/spatial_metacells.md`. What we want: a cell type that turns on a few
genes in one niche (its spatial neighborhood), while standard metacell methods
(SEACells; Leiden on scVI) mix those cells together.

| Order | Dataset | Role | Why |
|---|---|---|---|
| 1 | **Zeng 2023 STARmap, Alzheimer's mouse** | Fast first check | Small (72k cells). The niche (distance to an amyloid plaque) comes from a protein stain, not from expression. Known biology: microglia change near plaques. |
| 2 | **CosMx lung cancer, NanoString (He 2022)** | Headline dataset | The standard dataset for niche methods (CellCharter, NicheCompass). Per-cell niche labels already published. |
| 3 | **Vannan 2025 Xenium lung fibrosis** | Many-patient test | New (Nat Genet 2025). Pathologist-drawn niche labels and 35 lungs, so results can be repeated across people. |

Main risks:
- **Zeng:** the plaque state may be strong enough that the baselines already find it.
- **CosMx:** the NicheCompass niche labels are built from neighbor cell-type mix, not the cell's own genes. This is OK, but the paper must say so. Public availability of the label file is not confirmed yet.
- **Vannan:** only 343 genes.

Note: our old development set (Pentimalli, below) is also CosMx lung cancer, but it's a
different study and patient. Never tune scProto on the NanoString data.

## Spatial datasets (smallest first)

"Fits?" = fits the spatial task above. "Used by" = well-known papers that use the
dataset; "checked" means we confirmed it by a web search on 2026-11-29.

| Dataset | Size | Source | What it is (simple) | Used by | Fits? | Use? |
|---|---|---|---|---|---|---|
| **Zeng 2023**, STARmap PLUS, Alzheimer's mouse model (Zenodo 7332091) | 72k cells, 2,766 genes, 8 mice (4 diseased) | Mahmoud branch | Mouse brains with amyloid plaques. Distance to plaque is measured from a protein stain. | CAST, SMNN (preprints) (checked). Not yet a standard niche benchmark. | ✓ | **Yes, pick 1** |
| **Pentimalli 2025**, CosMx lung cancer in 3D (Zenodo 15240431) | 341k cells (218k with niche labels), 960 genes, **1 patient** | Ours (the "NSCLC" set used before), re-audited in Mahmoud branch | One lung tumor cut into 6 slices. 18 cell types, 10 niches. | Its own paper | ✓ | Development only (scProto was tuned on it) |
| **He 2022**, CosMx lung cancer, NanoString | ~770k cells, 960 genes, 8 slices, 5 patients | Ours (was a backup) | Public company dataset. Tumor, immune, stroma and lymphoid niches. | CellCharter (Nat Genet 2023), NicheCompass (Nat Genet 2025), NicheDECODE (checked) | ✓ | **Yes, pick 2** |
| Moffitt 2018, MERFISH mouse hypothalamus (Dryad) | ~1.1M cells, ~155 genes (lit.) | Ours | Brain region with ~70 neuron subtypes. | Many spatial benchmarks (STAligner, iSTBench) | ✗ | No: no niche story; values are not raw counts; labels come from clustering the same data |
| Schott 2024, Open-ST metastatic lymph node (GSE251926) | 1.1M cells, whole transcriptome, **1 patient** | Mahmoud branch | Head and neck cancer spread to a lymph node; 19 slices. | Its own paper | ✗ weak | No: no niche labels, coarse types, 1 patient |
| Cadinu 2024, MERFISH mouse colitis (Dryad rjdfn2zh3) | 1.35M cells, 940 genes, 15 mice | Mahmoud branch | Inflamed gut over time. Fibroblasts near inflammation change state. 25 neighborhood labels. | Its own paper | ✓ | Later: 18 GB file; fine labels come from clustering the same data |
| Sun 2025, MERFISH aging mouse brain (Zenodo 13883177) | 1.45M cells, 300 genes, 20 mice | Mahmoud branch | Cells next to T cells change slightly with age. | Its own paper | ~ | No for now: effect is tiny (0.01–0.07 log units) |
| **Vannan 2025**, Xenium lung fibrosis (GSE250346) | 1.6M cells, 343 genes, 35 lungs / 45 cores | Mahmoud review + branch | Scarred lungs (IPF). Pathologists marked regions on tissue images. Some cells (aberrant basaloid) sit almost only in scar niches. | Too new for much reuse (not checked) | ✓ | **Yes, pick 3** (use a few cores, ~35k cells each) |
| SEA-AD MERFISH, human Alzheimer's brain | not counted, 140 genes, 27 donors (lit.) | Mahmoud review | Neuron subtypes lost in Alzheimer's. | SEA-AD papers | ✗ | No: rare-cell story, not a niche story; few genes |
| Allen whole mouse brain MERFISH | ~4M cells, ~500 genes (lit.) | Ours | Atlas of the whole brain. | Brain atlas papers | ✗ | No: too big; one animal (Yao) |

Also considered and dropped:
- **Janesick 2023 Xenium breast cancer:** well known (NicheCompass uses it), but 1 donor.
- **DLPFC Visium:** the most common spatial benchmark, but spots hold several cells and are labeled only by brain layer.
- **MOSAIC cancer cohort, Visium HD colorectal, Xenium 5K previews, aging mouse brain MERFISH (Harmony/BBKNN labels):** spot data, single donor, or labels built with our baselines.
- **Restricted access, so not usable now:** Seo 2025, Mebane 2025, Zhang 2026 CosMx.

## Non-spatial datasets (smallest first)

No coordinates, so none fits the spatial task. These are for Task 1 (keeping rare cells
during batch correction, `tasks/rare_cell_preservation.md`).

| Dataset | Size | Source | What it is (simple) | Task 1 verdict |
|---|---|---|---|---|
| Haber 2017 mouse intestine (GSE92332) | 7,216 + 9,842 cells, 10 batches | Ours | Gut lining cell types; rare tuft cells. | Only if fine labels are found (see below) |
| pancreas (scIB) | 16,382 cells, 9 technologies | Ours | Classic integration benchmark. | No: counts not raw (43% non-integer) |
| Heart Cell Atlas, subsampled (scvi-tools) | ~18,641 cells, 14 donors | Ours | Heart cells. Rare vCM5 cardiomyocytes. | Broad labels: negative case. Fine labels: disputed (see below) |
| lung (scIB) | 32,472 cells, 16 batches | Ours | Lung benchmark. | No: counts not raw (92% non-integer) |
| pbmc_immune (scIB) | 33,506 cells, 5 studies | Ours | Blood immune cells. | No: rare types separate or in one batch |
| HLCA, our capped subsample | 50,819 cells, 14 studies | Ours | Lung atlas, each type capped at 1,000 cells. | Weakened: the cap makes rare types ~10× less rare |
| NeurIPS 2021 bone marrow, CITE-seq (GSE194122) | 90,261 cells, 12 batches (4 sites) | Ours | Bone marrow; protein-backed labels. | **Best Task 1 candidate we have** |
| Habermann 2020 lung fibrosis (GSE135893) | 114,396 cells, 30 lungs | Mahmoud review | Scarred lungs; KRT5−/KRT17+ cells. | With Adams: second lab |
| PBMC Seurat v4 CITE-seq (scvi-tools) | 161,764 cells, 24 batches | Ours | Blood; 3 label levels. | Maybe: weak batch effect |
| Adams 2020 lung fibrosis (GSE136831) | 312,928 cells, 78 lungs | Mahmoud review | Scarred lungs; 483 aberrant basaloid cells. | Yes (Mahmoud's #1, with Habermann + Vannan) |
| HLCA core, full | 584,944 cells, 14 studies | Mahmoud review | Full lung atlas. | Yes: published failure of Harmony and Seurat RPCA (lit.) |
| Islander/scGraph atlases: fetal lung donor, breast, fetal lung organoid, fetal gut, COVID PBMC | not counted | Ours | Atlases from Wang/Leskovec/Regev 2025. | Fetal lung donor best (9 fibroblast subtypes); others need a cheap check |
| Tabula Sapiens (10x part) | ~500k (lit.) | Ours | Whole-body human atlas. | Backup |
| Zhang 2024 bone marrow, pan-GI atlas (Oliver 2024) | not counted | Mahmoud review | | No: rare state in too few donors |

Download links for the Islander atlases: Islander repo README (github.com/Genentech/Islander).

## Fit for the Task 1 claim

Scored 2026-11-22 against the 7 items in `tasks/rare_cell_preservation.md`, section
"What a dataset needs in order to test this claim". ✓ meets it, ✗ fails, ? not checked.

| dataset | 1 sub-state? | 2 rare per batch | 3 marker kept | 4 batch effect | 5 labels independent | 6 raw counts | 7 published loss |
|---|---|---|---|---|---|---|---|
| Heart, broad labels | ✗ rare types are separate lineages | ✓ | ? | moderate | ? | ✓ | ✗ |
| Heart, fine `cell_states` | ✓ vCM5: 32 cells in 5,307 vCMs | ✓ ~3 per donor | ? | moderate | ? | ✓ | ✗ |
| HLCA, capped | partial | weakened by cap | ? | ✓ strong | ✗ scANVI-built | ✓ | ✓ Harmony, Seurat RPCA (lit.) |
| HLCA core, full | partial: AT0, pre-TB secretory are sub-states | ? | ? | ✓ strong | ✗ scANVI-built | ✓ | ✓ (lit.) |
| NeurIPS 2021 bone marrow | ✓ several | ✓ in all 12 batches | ? | ✓ strong | partial (protein-defined) | ✓ | ✗ |
| Haber 2017 | ✗ with coarse labels | ✓ | ? | moderate | ✓ | ✓ | ✗ |
| PBMC Seurat v4 | ✓ L3 subtypes | probably | ? | weak | ✓ | ✓ | ✗ |
| pancreas / lung / pbmc_immune (scIB) | ✗ or partial | mixed | ? | ✓ | ? | ✗ | ✗ |
| Adams + Habermann (fibrosis) | ✓ aberrant basaloid (lit.) | partial: ~14 per IPF lung, 0 in controls | ? | ✓ two labs | ✓ checked by staining (lit.) | ✓ probably | ✗ |
| Fetal lung donor (Islander) | ✓ 9 fibroblast subtypes (lit.) | ? 29 batches | ? | ✓ probably | ✗ for BBKNN | ? | partial (scGraph) |
| Zhang 2024 BM, pan-GI | ✓ | ✗ too few donors | ? | ? | mixed | ? | ✗ |

Open disagreement: Mahmoud says to drop heart fine labels, because uncorrected PCA
can't separate vCM5 either (rare F1 ~0.10), so no method "loses" it. Not decided.

## Counted by us: detail kept for later

**NeurIPS 2021 bone marrow** (setup: `datasets/neurips_bmmc.md`). 90,261 cells, 12 batches
(site × donor), 45 types. Useful rare groups, cells per batch as median (range):
- Plasma cell IGKC+: 15 (6–60), all 12 batches
- Plasmablast IGKC−: 5.5 (0–37), 7 batches
- ILC1: 32 (14–99), all 12
- MK/E prog: 37 (8–168), all 12
- CD8+ T CD49f+: 53 (15–226), all 12
- CD4+ T activated integrinB7+: 94 (0–141), 11 batches

Too rare to use (only 1–3 batches): cDC1 18, T prog cycling 24, dnT 56, and two fine CD4/CD8 labels.

**Haber 2017** (`datasets/raw/haber2017_intestine/`). Label and batch are in each cell
name, e.g. `B1_AAACCGTGCCAAGT_Tuft`.
- **Atlas file:** 15 labels, all in all 10 batches. Rarest: Tuft 166 (2–46 per batch).
- **SalmHelm file:** mixes infection conditions with batch.
- Both files hold raw UMI counts.
- **Open question:** the fine labels (Tuft-1/2, enteroendocrine subtypes) may be in `GSE92332_EEC_UMIcounts` or `LargeCellSort_UMIcounts`. Not checked yet.

Environment for these counts: anndata 0.13.2, pandas 3.0.5, miniconda Python (one-off script).

## Where candidates came from: what similar papers use

| Kind of paper | Datasets |
|---|---|
| Integration benchmarks (scIB, Open Problems) | pancreas, lung, immune, HLCA, NeurIPS 2021 bone marrow, Tabula Sapiens |
| Rare-cell detection (FiRE, GiniClust, scCAD) | Jurkat/293T mixes, mouse intestine, Zheng 68k PBMC |
| Metacells (SEACells, MetaQ) | 10x Multiome PBMC / bone marrow, CD34+ bone marrow, mouse gastrulation |
| Spatial niche methods (CellCharter, NicheCompass, BANKSY) | CosMx NSCLC, Xenium breast, Moffitt MERFISH, STARmap |
| Spatial integration (STAligner, iSTBench) | DLPFC Visium, Moffitt MERFISH, STARmap |
