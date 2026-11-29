# 0003 — How we decide which genes are "niche genes" (spatial task)

Date: 2026-11-29. Status: accepted. Code: `spatial/zeng_deseq2.py`.
Applies first to Zeng 2023 (`datasets/zeng2023_starmap_ad.md`); reuse for later spatial datasets.

## Context

The spatial task (`tasks/spatial_metacells.md`) needs a ground truth: genes that change in
**one cell type** in one niche vs another. Example: microglia within 10 µm of a plaque vs
microglia more than 50 µm away. Every metacell method is then scored on whether it keeps
those cells apart and how much of that gene signal survives averaging.

So the gene list must be trustworthy. The data make this hard:
- **Few biological samples:** 4 diseased mice.
- **Few cells near the niche:** 18–310 per mouse.
- **Sparse cells:** about 175 counts per cell.
- **A strong batch effect** between mice.
- **A confounder:** near-plaque cells sit more often in the cortex.

## Options considered

### 1. The paper's own test (Zeng 2023, from their code)

For each gene, pick the distance ring where it is highest. Test cells in that ring against all
other cells of the type (Wilcoxon), 4 mice pooled, P < 0.05, with no correction for testing
about 2,700 genes.

**Pros:** it is what the dataset's authors did.
**Cons:** on distances shuffled within each mouse, it finds as many genes as on real ones:
526 vs 556 in microglia. Most of the list is false alarms. Cells count as independent samples.

### 2. Single-cell test in each mouse, keep genes found in every mouse

**Pros:** respects mice.
**Cons:** the weakest mouse decides, so only 1 microglia gene passes. Each test still treats
cells as independent: one mouse with 18 near cells gives 50 "significant" genes. No combined
effect size or error rate.

### 3. Our first simple pseudobulk test

Add up counts per mouse and group. Keep a gene if it changes ≥ 1.4-fold, goes the same
direction in every mouse, and a per-cell test agrees.

**Pros:** respects mice; few false alarms (11 vs 264 on shuffled rings).
**Cons:** not a standard method; it gives no proper p-value. It has no way to add brain
region, so the list was inflated: 78 microglia genes, 29 when using cortex only.

### 4. Pseudobulk + DESeq2 with `~ mouse + region + niche` (chosen)

Add up raw counts per mouse × brain region × niche (≥ 10 cells), drop rare genes with an
edgeR-style filter, and fit DESeq2. A gene counts with adjusted P < 0.05 and ≥ 1.4-fold.

**Pros:**
- It's the accepted best practice for multi-sample single-cell comparisons (Squair 2021, *Nat Commun*; Crowell 2020, *Nat Commun*).
- It pairs near and far within each mouse, which cancels the batch effect.
- Brain region enters the model.
- It gives proper adjusted p-values.
- 0 false alarms on shuffled rings in every group.

**Cons:**
- Only 112–550 of 2,766 genes pass the expression filter in the small near-plaque profiles.
- Small groups can't be tested at all: Micro2 has only 2 mice with both near and far profiles.

### 5. C-SIDE (Cable 2022, *Nat Methods*)

Cell-type change along a covariate, corrected for RNA from neighbouring cells (spillover).

**Pros:** handles spillover, which none of the others do.
**Cons:** needs R (not installed), a reference and a long fit, about half a day. Spillover matters little for
microglia and astrocyte genes in their own cell type.

## Decision

**Option 4, pseudobulk + DESeq2 with `~ mouse + region + niche`, is the ground truth** for niche
genes. PCA and SEACells scoring (and later scVI and scProto) use its gene lists and score
within mouse × region strata.

## Evidence

- **Microglia 0–10 µm:** 42 genes, e.g. Cst7, Apoe, Ctsl, Trem2 up and P2ry12 down.
  **Astrocytes 10–30 µm:** 7 genes, e.g. Vim, Gfap.
- **Shuffled rings:** 0 genes in every group.
- **Agreement with another lab:** the C-SIDE paper used a different Alzheimer's mouse (J20,
  Slide-seq). Of its 8 genes testable here, all 8 go the same direction and 6 are significant
  (Gfap, Ctsb, Ctsd, Ctsl, P2ry12, Apoe).
- **Agreement with the dataset's own paper:** its key genes are among our hits.

## Consequences

- The "hidden program inside normal microglia" rests on few genes: Apoe and Ctsb in Micro1.
  Astrocytes and all microglia are the more solid test cases.
- Spillover is still not corrected. Treat another type's marker genes with caution, e.g. Gfap
  in non-astrocytes. Revisit C-SIDE if a claim depends on such genes.
- PyDESeq2 version is pinned in the run record (`deseq2/summary.json`; 0.7.0 at decision time).
