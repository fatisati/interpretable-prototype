# Zeng 2023: Alzheimer's mouse brains (spatial, STARmap PLUS)

Spatial pick 1 for `tasks/spatial_metacells.md`. Commands: `docs/runbook.md` (search "Zeng").
**Done** (2026-11-29): niche genes, batch effect, PCA check, SEACells. **Not done:** Leiden-on-scVI, scProto.

## Summary

Brain cells switch genes on when they sit next to an Alzheimer's plaque. We know where every
plaque is from a stain, not from the genes, so the niche label is independent of expression.

| Question | Answer | Section |
|---|---|---|
| Do cells change genes near plaques? | **Yes.** Microglia at a plaque switch on attack genes (Cst7, Gpnmb, Apoe, Trem2 up about 2–5×; P2ry12 down) in every mouse. Astrocytes 10–30 µm out switch on Gfap and Vim | 3 |
| Does part of it hide inside the authors' clusters? | **Yes.** Microglia the clustering called "normal" (Micro1, Micro2) still switch on attack genes at a plaque | 3 |
| Does PCA (genes only) separate near from far cells? | **Mostly no**, although the genes do differ per cell | 4 |
| Does SEACells keep them apart? | **No.** 97% of near-plaque astrocytes land in metacells dominated by far astrocytes | 5 |
| Batch effect between mice? | **Strong** (score 0.72 of 1). Good for scProto's story | 6 |

**So the gap scProto must close exists:** niche genes are real, and standard metacells mix
the cells that carry them. The main limits: few cells near plaques, 4 diseased mice, and
near cells sit more often in the cortex (section 7).

---

## 1. Biology in short

- **Amyloid plaques:** protein clumps between brain cells in Alzheimer's disease, about one
  cell wide (10–15 µm).
- **Mice:** 8 mice: diseased ("TauPS2APP", they grow plaques) and control, 8 and 13 months
  old, 2 per group. One thin brain slice per mouse.
- **Data per cell:** counts of 2,766 genes plus x/y position. A stain on the same slice shows
  the plaques.

| Cell type | Job | What the paper reports near plaques |
|---|---|---|
| **Microglia** | Immune cleaners | Wrap the plaque (0–10 µm), switch to "attack" mode (DAM) |
| **Astrocytes** | Support cells | Turn "reactive" one ring out (10–30 µm) |
| Oligodendrocytes, OPC | Make nerve insulation | Gather 10–40 µm out; weak gene changes |
| Neurons | Signalling | Fewer right at the plaque |

The paper calls this a "core–shell": microglia form the core, astrocytes the shell. Other
labs found the same states: Keren-Shaul 2017 and Chen 2020 for microglia, Habib 2020 for
astrocytes. Those three citations are from memory and not re-checked.

## 2. The labels (one row = one cell)

| Column | Meaning |
|---|---|
| `label` | **The mouse**, e.g. `13months-disease-replicate_1`. 1 mouse = 1 slice. `donor_id` is the same as a code |
| `group`, `time`, `replicate` | disease/control; 8/13 months; which of the 2 mice |
| `batch` | Lab run. The 2 mice of one age and group were always in **different** batches |
| `region` | Cortex, Hippocampus, Corpus Callosum, Alveus (the last two are nerve-fiber bundles) |
| `top_level_cell_type` | **Cell type**, 13 values (Micro, Astro, Oligo, OPC, CTX-Ex, CA1–3, DG, Inh, Endo, SMC, LHb) |
| `sub_level_cell_type` | 33 finer clusters. Micro1/2 = normal microglia, **Micro3 = attack mode (DAM)**; Astro3 = reactive |
| `plaque_dist_um` | Distance to the nearest plaque edge, in µm. Added by us; empty in control mice |
| `plaque_ring` | That distance in 10 µm rings: 0-10, 10-20, … >50. **Our niche label** |

Both cell-type levels come from the authors clustering expression. So never give scProto the
sub-level labels; use them only to check results.

## 3. Niche genes: what changes near plaques

### Cells available (diseased mice)

Total over 4 mice, with the **smallest single mouse** in brackets:

| Cell type | 0–10 µm | 10–20 | 20–30 | 30–40 | 40–50 | >50 (far) |
|---|---|---|---|---|---|---|
| Micro | **593 (18)** | 262 (48) | 138 (16) | 139 (9) | 130 (17) | 1,320 (281) |
| Astro | 48 (4) | **143 (23)** | 179 (27) | 224 (35) | 214 (43) | 2,727 (622) |
| Oligo | 87 (10) | 242 (36) | 344 (49) | 367 (53) | 442 (71) | 4,441 (989) |
| CTX-Ex (cortex neurons) | 180 (7) | 530 (88) | 659 (129) | 721 (140) | 786 (183) | 5,891 (1,105) |
| Hippocampus neurons | ≤ 29, some mice 0 | | | | | |

Microglia pile up at the plaque; astrocytes sit one ring out. Hippocampus neurons can't be tested.

### How we find niche genes (microglia as the example)

1. Take microglia at **0–10 µm** ("near") and at **>50 µm** ("far").
2. **In each mouse**, add up the raw counts of all its near cells into one profile and all its
   far cells into another. This is called **pseudobulk**.
3. Per gene, compute the fold change near vs far **in that mouse**. Mice with fewer than 10
   cells in a group are skipped; at least 3 mice are needed.
4. A gene is a **niche gene** if:
   - it changes ≥ 1.4-fold on average;
   - it goes the **same direction in every mouse**;
   - it has ≥ 20 counts;
   - a per-cell test agrees at FDR < 0.05. FDR is the expected share of false alarms among the
     genes we keep. This test treats cells as independent, so it is only an extra filter.

**Why per mouse:** the batch effect (section 6) shifts all cells of a mouse equally, so
comparing near vs far inside one mouse cancels it. "Every mouse agrees" then rules out one
mouse's quirk.

**Example, Cst7 in microglia.** CPM is the gene's share of all counts in the profile, per million.

| Mouse | Cells added up, near / far | Cst7 CPM, near / far | log2 fold change | Cells with ≥ 1 count, near / far |
|---|---|---|---|---|
| 13 mo, rep 1 | 310 / 364 | 13,217 / 2,790 | +2.24 | 76% / 20% |
| 13 mo, rep 2 | 188 / 370 | 16,389 / 2,748 | +2.58 | 65% / 17% |
| 8 mo, rep 1 | 18 / 305 | 10,847 / 2,499 | +2.12 | 56% / 18% |
| 8 mo, rep 2 | 77 / 281 | 8,959 / 2,469 | +1.86 | 53% / 19% |

So Cst7 is about 4× higher near plaques in every mouse.

![log2 fold change per mouse](../results/spatial_metacells/zeng2023_starmap_ad/niche_examples/fig_lfc_per_mouse.png)

*Each dot is one mouse, the bar is the mean. A gene counts only if all dots are on the same side of 0.*

![counts per cell](../results/spatial_metacells/zeng2023_starmap_ad/niche_examples/fig_counts_per_cell.png)

*One cell holds only 0–4 counts of a gene, so a single cell is a weak signal. Adding cells up
makes it clear.*

### Results

| Cells compared (near vs >50 µm) | Niche genes | Cortex cells only | Main genes (↑ near plaque, ↓) |
|---|---|---|---|
| **Micro, 0–10 µm** | 78 | 29 | ↑ Cst7, Gpnmb, Apoe, Trem2, Cd9, Ctsb; ↓ P2ry12 (the "calm microglia" gene) |
| **Astro, 10–30 µm** | 12 | 2 | ↑ Gfap, Vim |
| **Inside Micro1** ("normal"), 0–10 µm | 7 | — | ↑ Cst7, Apoe, Ctsb, Cd9 (about 80 near cells) |
| **Inside Micro2** ("normal"), 0–10 µm | 11 | — | ↑ Cst7, Ccl3, Trem2, Apoe, Clec7a, Cd63 (76 near cells) |
| Inside Micro3 (DAM), 0–10 µm | 2 | — | ↑ Gpnmb, Apoe |

- **Checks passed:**
  - With rings shuffled within each mouse, the test finds 11 genes in total (0 in microglia), vs 264 on real rings.
  - We recover 10 of the paper's 11 microglia genes and 2 of its 3 astrocyte genes; none of its 7 oligodendrocyte genes.
- **"Cortex cells only" column:** near cells sit more often in the cortex (section 7). Using
  cortex cells only removes that difference. The core genes survive; many lost ones are
  brain-area or neuron markers (Bcl11b, Isl1, Hpca). **Trust the core genes; the full lists
  are inflated.**
- **Why the "inside Micro1/2" rows matter:** clustering treated all Micro1 cells as the same.
  Genes that still differ near vs far inside Micro1 are a niche program that clustering
  missed. That is exactly the task's idea.

## 4. Can PCA separate near from far cells?

**How:** the same PCA the SEACells baseline uses (all cells, all genes, 50 PCs). Inside one
mouse and one cell type, take each near cell's 15 most similar cells.
- **Enrichment** = share of those that are also near ÷ share expected by chance.
  1 = PCA mixes near and far; above about 3 = PCA separates them.
- **Niche-score AUC:** one score per cell from its niche genes. It is the chance that a random
  near cell scores higher than a random far cell (0.5 = no difference). Somewhat optimistic,
  because the genes were picked with these labels.

| Cells compared | Enrichment in PCA | Noise level (shuffled) | Niche-score AUC |
|---|---|---|---|
| Micro 0–10 µm | 1.38 | 1.12 | 0.88 |
| Micro1 0–10 µm | 1.24 | 1.43 | 0.73 |
| Micro2 0–10 µm | 1.58 | 1.25 | 0.82 |
| Micro3 0–10 µm | 1.00 | 1.08 | 0.64 |
| Astro 10–30 µm | 1.15 | 1.25 | 0.72 |

- **PCA mostly mixes them:** 1.0–1.6 everywhere; Micro1 and astrocytes are within noise.
- **Yet single cells do differ** on the niche genes (AUC 0.72–0.88). The small niche program is
  drowned out by the big cell-type and noise directions in PCA, which is the task's claim.
- **Near "normal" microglia lean towards Micro3 but aren't absorbed:** 55–62% of near Micro2's
  PCA neighbours are Micro3, vs about 40% for far Micro2.

## 5. Does SEACells keep near and far cells apart?

**How:** SEACells with the repo's baseline settings, run in each diseased mouse separately
(12 min). About 75 cells per metacell, 109–138 metacells per mouse.
- **Near cells in a near-majority metacell:** the share of near cells whose metacell holds
  mostly near cells of their type. High = kept together.
- **Enrichment:** as in section 4, but "similar cells" = the cells of the same type in the same metacell.

| Cells compared | Near cells | In a near-majority metacell | Enrichment (best possible) |
|---|---|---|---|
| **Astro 10–30 µm** | 322 | **3%** | 1.25 (9.6) |
| **Micro1 0–10 µm** | 81 | **17%** | 1.44 (11.6) |
| **Micro2 0–10 µm** | 76 | **26%** | 1.20 (4.2) |
| Micro 0–10 µm | 593 | 55%* | 1.24 (3.3) |
| Micro3 0–10 µm | 434 | 85%* | 1.00 (1.6) |

\* Inflated by chance: near cells are about half of all microglia in 13-month mice.

- **SEACells mixes near and far cells.** Near astrocytes and near "normal" microglia are
  averaged with far ones, so their niche genes get diluted.
- It keeps cell type fairly well: 77–84% of a metacell's cells are one type.
- Same picture as PCA, as expected, since SEACells is built on PCA neighbours.

## 6. Batch effect between mice

**How:** the 2 mice of one age and group are biologically alike but were processed in
different lab runs. For each cell, take its 30 most similar cells of the same type in those
two mice. **Batch score:** 0 = the two mice mix perfectly; 1 = all similar cells come from its own mouse.

| Cell type | 13 mo disease | 13 mo control | 8 mo disease | 8 mo control |
|---|---|---|---|---|
| Micro | 0.72 | 0.43 | 0.30 | 0.68 |
| Astro | 0.83 | 0.58 | 0.35 | 0.73 |
| CTX-Ex | 0.92 | 0.67 | 0.73 | 0.89 |
| CA1 | 0.98 | 0.87 | 0.86 | 0.98 |

The median over all types is **0.72**; with mouse labels shuffled it is 0.00. So the batch
effect is strong: standard methods would partly group cells by mouse. **Limit:** lab run,
individual mouse and slice position can't be told apart.

## 7. Caveats

- **Brain region:** near-plaque microglia are 51–100% in cortex, far ones 24–51%. Part of
  "near vs far" is "cortex vs hippocampus". The core genes survive a cortex-only test
  (section 3). The proper fix is a model with region in it (section 9).
- **Other cells' RNA ("spillover"):** RNA from a neighbour's thin arms can land on a cell. Our
  check for it is too weak (it kept 263 of 264 genes). Distrust another type's markers:
  Gfap or Vim in non-astrocytes; C1qa, Cst7 or Cd68 in non-microglia. Genes in their own
  type are fine.
- **"Far" isn't "healthy":** far microglia in diseased mice are already more activated than in
  controls. Plaques above or below the slice are invisible. So near vs far *underestimates* the effect.
- **Few cells and mice:** 4 diseased mice; near-plaque groups of 18–310 cells per mouse.

## 8. Other ways to find niche genes

### The paper's method (from their code, not their Methods text)

- **Their steps:** for each gene, find the distance ring where it is highest. Test cells in
  that ring against all other cells of the type (Wilcoxon), 4 mice pooled, P < 0.05, with no
  correction for testing ~2,700 genes.
- **Problem:** picking each gene's highest ring first and then testing whether it is high
  always finds something. On shuffled distances it finds as many genes as on real ones.

| Their list | Paper reports | We reproduce | Found on shuffled distances (false alarms) |
|---|---|---|---|
| All cells, 13 months | 76 | 68 | 5 |
| All cells, 8 months | 49 | 24 | 0 |
| Microglia, genes in their figures | — | 38 | 7 |
| Each cell type, full list | — | 430–530 | 390–560 |

- **Their main all-cells list reproduces and is real.** But it mostly says "more microglia
  near plaques", a change in cell mix rather than inside a cell type.
- **8 months half-reproduces because of how rings are drawn.** They trace each plaque's real
  outline; we treat plaques as circles. Shifting distances by ±5 µm moves the 8-month count
  from 21 to 34. K-means seeds or other settings change it by only 1. Fixing it fully needs
  the plaque images (14.8 GB, not downloaded).
- Their per-cell-type lists are mostly noise. Only their figure subsets (stricter cutoffs)
  are mostly real. **We use our test as ground truth.**

### Single-cell test in each mouse, keeping genes found in all mice

| | Micro 0–10 µm | Astro 10–30 µm |
|---|---|---|
| Genes found per mouse | 54, 35, 50, 9 | 15, 16, 15, 12 |
| Found in every mouse | **1** | **1** |

Not standard:
- **The weakest mouse decides:** the mouse with 18 near cells lets almost nothing through.
- **Each test still treats cells as independent:** the 18-cell mouse, all cortex, gives 50 "significant" genes.
- **There's no combined effect size or error rate.**

### Standard methods

| Method | What it does | Fit |
|---|---|---|
| **Pseudobulk + DESeq2 / edgeR** ([Squair 2021](https://www.nature.com/articles/s41467-021-25960-2), [Crowell 2020](https://doi.org/10.1038/s41467-020-19894-4)) | One profile per mouse and group, then a negative-binomial test with mouse as the replicate. The accepted best practice | **Ours is a simple version.** DESeq2 with `~ mouse + region + niche` would make it standard and fix the region caveat |
| **C-SIDE** ([Cable 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC10463137/)) | Cell-type change along a covariate such as distance to a landmark, corrected for other cells' RNA. Includes an Alzheimer's dataset | **Good fit:** would fix the spillover caveat |
| **niche-DE** ([2024](https://link.springer.com/article/10.1186/s13059-023-03159-6)) | Change with *which cell types surround a cell* | Less direct; our niche is a distance |

**Our preprocessing vs the standard:**
- **Matches the standard:** cells were quality-filtered by the authors; we add up raw counts, drop small groups and drop rare genes.
- **Simpler:** we correct for profile size with CPM, where DESeq2 and edgeR use size factors.
- **Not standard:** the test itself, and the missing brain region in the model.

## 9. Next

1. **DESeq2 with `~ mouse + region + niche`** as the standard gene test (needs `pydeseq2`).
2. **Signal lost in metacells:** how much of each niche gene's near-vs-far difference survives SEACells averaging.
3. **Leiden on scVI**, then **scProto** (spatial graph vs expression-only graph), scored the same way.

## 10. Reference

- **Paper:** Zeng et al. 2023, *Nat Neurosci* 26:430–446, doi:10.1038/s41593-022-01251-x
  (free: PMC11332722). **Data:** Zenodo 10.5281/zenodo.7332091. **Authors' code:**
  github.com/wanglab-broad/mAD-analysis (commit 4948a99).
- **Data:** 72,165 cells × 2,766 genes, raw counts; 8–10k cells per mouse; 88/99/136/192
  plaques in the 4 diseased mice; 0.3167 µm per coordinate unit. Distance = to plaque center
  minus plaque radius. Raw CSVs have a second header row (`TYPE`).
- **Scripts** in `spatial/`; results in `results/spatial_metacells/zeng2023_starmap_ad/<folder>/`.
  Every folder has a `summary.json` with the command, commit and package versions.

| Script | Section | Output folder |
|---|---|---|
| `datasets/scripts/convert_zeng.py` | data | `datasets/processed/zeng2023_starmap_ad/` |
| `zeng_niche_genes.py` (`--shuffle`, `--region Cortex`) | 3 | `niche_genes/`, `_shuffled/`, `_cortex/` |
| `zeng_niche_examples.py` | 3, 8 | `niche_examples/` |
| `zeng_pca_check.py` | 4 | `pca_check/` |
| `zeng_seacells.py` | 5 | `seacells/` |
| `zeng_batch_check.py` | 6 | `batch_check/` |
| `zeng_paper_code_sdeg.py` (`--shuffle`, `--seed`, `--dist-shift-um`) | 8 | `paper_code_sdeg*/` |
| `zeng_paper_sdeg.py`, `zeng_compare_tests.py` | superseded first attempt | `paper_sdeg*/` |

- **Environment** (Windows laptop, 2026-11-29): Python 3.13.11, anndata 0.13.2, pandas 3.0.5,
  numpy 2.4.6, scipy 1.18.0, scikit-learn 1.9.0, scanpy 1.12.4, matplotlib 3.11.1,
  SEACells 0.3.3.
