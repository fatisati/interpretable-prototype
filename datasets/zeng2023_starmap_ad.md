# Zeng 2023: Alzheimer's mouse brains (spatial, STARmap PLUS)

Spatial pick 1 for `tasks/spatial_metacells.md`. Commands: `docs/runbook.md` (search "Zeng").
How niche genes are chosen: `docs/decisions/0003-niche-gene-test.md`.
**Done** (2026-11-29): niche genes (DESeq2), batch effect, PCA check, SEACells, Leiden on scVI. **Not done:** scProto.

## Summary

Brain cells switch genes on when they sit next to an Alzheimer's plaque. We know where every
plaque is from a stain, not from the genes, so the niche label is independent of expression.

| Question | Answer | Section |
|---|---|---|
| Do cells change genes near plaques? | **Yes** (standard test, DESeq2). Microglia within 10 µm: 42 genes (Cst7, Apoe, Ctsl, Trem2 up; P2ry12 down). Astrocytes 10–30 µm: 7 genes (Vim, Gfap up). Another lab's Alzheimer's mouse shows the same genes | 3, 8 |
| Does part of it hide inside the authors' clusters? | **Partly.** "Normal" microglia (Micro1) at a plaque switch on Apoe and Ctsb, but on few cells | 3 |
| Does PCA (genes only) separate near from far cells? | **Mostly no** (enrichment 1.0–1.4, where 1 = fully mixed), though single cells do differ on the niche genes | 4 |
| Does SEACells keep them apart? | **No.** Only 8% of near-plaque astrocytes sit in a mostly-near metacell. Metacells keep only **14–32%** of the niche signal | 5 |
| Does Leiden on scVI keep them apart? | **Somewhat better than SEACells, still mostly no.** Keeps 29% of the astrocyte signal (SEACells 17%), 11% for normal microglia (Micro1). Only 6% of near astrocytes sit in a mostly-near cluster | 5b |
| Batch effect between mice? | **Strong** (score 0.72; 0 = mixed, 1 = fully separated). scVI removes most of it (0.11) | 6, 5b |

**So the gap scProto must close exists:** niche genes are real, and standard metacells average
most of them away, with or without scVI. All scores are computed within one mouse and one brain region.

---

## 1. Biology in short

- **Amyloid plaques:** protein clumps between brain cells in Alzheimer's disease, about one cell wide (10–15 µm).
- **Mice:** 8 mice: diseased ("TauPS2APP", they grow plaques) and control, 8 and 13 months
  old, 2 per group. One thin brain slice per mouse.
- **Data per cell:** counts of 2,766 genes plus x/y position. A stain on the same slice shows the plaques.

| Cell type | Job | What the paper reports near plaques |
|---|---|---|
| **Microglia** | Immune cleaners | Wrap the plaque (0–10 µm), switch to "attack" mode (DAM) |
| **Astrocytes** | Support cells | Turn "reactive" one ring out (10–30 µm) |
| Oligodendrocytes, OPC | Make nerve insulation | Gather 10–40 µm out; weak gene changes |
| Neurons | Signalling | Fewer right at the plaque |

The paper calls this a "core–shell": microglia form the core, astrocytes the shell.

## 2. The labels (one row = one cell)

| Column | Meaning |
|---|---|
| `label` | **The mouse**, e.g. `13months-disease-replicate_1`. 1 mouse = 1 slice. `donor_id` is the same as a code |
| `group`, `time`, `replicate` | disease/control; 8/13 months; which of the 2 mice |
| `batch` | Lab run. The 2 mice of one age and group were always in **different** batches |
| `region`, `region_merged` | Brain area: Cortex, Hippocampus, Corpus Callosum (+ Alveus, merged into Hippocampus) |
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

Microglia pile up at the plaque; astrocytes sit one ring out.

### The test: pseudobulk + DESeq2 (why this one: ADR 0003)

Example: microglia at 0–10 µm ("near") vs at >50 µm ("far").
1. **Add up raw counts** of all near microglia in one mouse and one brain region into one
   profile; same for far microglia. This adding-up is called **pseudobulk**. A profile needs
   ≥ 10 cells.
2. **Drop rare genes** that have too few counts to test (an edgeR-style filter).
3. **DESeq2** with design `~ mouse + region + niche`. It compares near vs far *within* each
   mouse, which cancels the batch effect, and it accounts for brain region, because near cells
   sit more often in the cortex.
4. **Niche gene** = adjusted P < 0.05 and ≥ 1.4-fold.

**What adding up looks like, for Cst7 in microglia** (one profile per mouse, regions pooled;
CPM = the gene's share of all counts in the profile, per million):

| Mouse | Cells added up, near / far | Cst7 CPM, near / far | log2 fold change | Cells with ≥ 1 count, near / far |
|---|---|---|---|---|
| 13 mo, rep 1 | 310 / 364 | 13,217 / 2,790 | +2.24 | 76% / 20% |
| 13 mo, rep 2 | 188 / 370 | 16,389 / 2,748 | +2.58 | 65% / 17% |
| 8 mo, rep 1 | 18 / 305 | 10,847 / 2,499 | +2.12 | 56% / 18% |
| 8 mo, rep 2 | 77 / 281 | 8,959 / 2,469 | +1.86 | 53% / 19% |

So Cst7 is about 4× higher near plaques in every mouse.

![log2 fold change per mouse](../results/spatial_metacells/zeng2023_starmap_ad/niche_examples/fig_lfc_per_mouse.png)

*Each dot is one mouse, the bar is the mean.*

![counts per cell](../results/spatial_metacells/zeng2023_starmap_ad/niche_examples/fig_counts_per_cell.png)

*One cell holds only 0–4 counts of a gene, so a single cell is a weak signal; adding cells up makes it clear.*

### Results

| Cells compared (near vs >50 µm) | Niche genes (genes tested) | Main genes (↑ near plaque, ↓) |
|---|---|---|
| **Micro 0–10 µm** | **42** (236) | ↑ Cst7, Apoe, Clec7a, Lyz2, Ctsl, Ccl6, Trem2, Ctsb, Ctsd; ↓ P2ry12 |
| Micro 10–30 µm | 18 (248) | weaker version of the same |
| **Astro 10–30 µm** | **7** (280) | ↑ Vim, Gfap, Cd9, Aqp4, Pfkp; ↓ Mfge8, Nrgn |
| Oligo, Endo, CTX-Ex 10–30 µm | 1–4 | Vim, Gfap, C1qa: most likely other cells' RNA (section 7) |
| **Inside Micro1** ("normal"), 0–10 µm | **2** (112) | ↑ Apoe, Ctsb |
| Inside Micro3, Astro1–3 | 0–1 | — |
| Inside Micro2 | not testable | only 2 mice have both near and far profiles |

- **False alarms:** with rings shuffled within each mouse and region, DESeq2 finds **0** genes in every group.
- **Only 112–550 of 2,766 genes can be tested:** the rest have too few counts in the small near-plaque profiles.
- **Agrees with other studies:** see section 8.

## 4. Can PCA separate near from far cells?

**How:** the same PCA the SEACells baseline uses (all cells, all genes, 50 PCs). Inside one
mouse and one brain region, take each near cell's 15 most similar cells of the same type.
- **Enrichment** = the share of those that are also near ÷ the share expected by chance.
  1 = PCA mixes near and far; above about 3 = PCA separates them.
- **Niche-score AUC:** one score per cell from the DESeq2 niche genes (up genes minus down
  genes). It's the chance that a random near cell scores higher than a random far cell
  (0.5 = no difference, 1 = perfect). Somewhat optimistic, because the genes were picked with these labels.

| Cells compared | Near cells | Enrichment in PCA | Noise level (shuffled, 95%) | Niche-score AUC |
|---|---|---|---|---|
| Micro 0–10 µm | 589 | 1.37 | 1.14 | 0.85 |
| Micro1 0–10 µm | 78 | 1.17 | 1.45 | 0.79 |
| Micro2 0–10 µm | 57 | 1.43 | 1.35 | 0.84 |
| Micro3 0–10 µm | 403 | 1.02 | 1.09 | 0.67 |
| Astro 10–30 µm | 314 | 1.18 | 1.34 | 0.70 |

- **PCA mostly mixes them:** Micro1 and astrocytes are within noise; all microglia and Micro2
  are only slightly above it.
- **Yet single cells do differ** on the niche genes (AUC 0.70–0.85). The small niche program is
  drowned out by bigger cell-type and noise directions, which is the task's claim.
- **Near "normal" microglia lean towards Micro3 but aren't absorbed:** 55–62% of near Micro2's
  PCA neighbours are Micro3, vs about 40% for far Micro2.

## 5. Does SEACells keep near and far cells apart?

**How:** SEACells with the repo's baseline settings, run in each diseased mouse separately
(12 min). About 75 cells per metacell, 109–138 metacells per mouse. Scored within one mouse and one brain region:
- **In a mostly-near metacell:** the share of near cells whose metacell's cells of that type are mostly near.
- **Enrichment:** as in section 4, with "similar cells" = cells of the same type in the same metacell.
- **Signal kept:** replace each cell by its metacell's average, redo the near-vs-far comparison
  on the DESeq2 niche genes, and compare with the cells themselves. 100% = no signal lost.

| Cells compared | Near cells | In a mostly-near metacell | Enrichment (best possible) | **Signal kept** |
|---|---|---|---|---|
| **Astro 10–30 µm** | 314 | **8%** | 1.17 (9.6) | **17%** |
| **Micro1 0–10 µm** | 78 | 26% | 1.19 (9.0) | **16%** |
| **Micro2 0–10 µm** | 57 | 40% | 1.32 (4.3) | **16%** |
| Micro 0–10 µm | 589 | 62%* | 1.27 (3.0) | 32% |
| Micro3 0–10 µm | 403 | 90%* | 1.01 (1.5) | 14% |

\* Inflated by chance: near cells are about half of all microglia in 13-month mice.

- **SEACells mixes near and far cells, and most of the niche signal is lost.** For astrocytes,
  83% of the near-vs-far difference disappears after averaging.
- It keeps cell type fairly well: 77–84% of a metacell's cells are one type.
- Same picture as PCA, as expected, since SEACells is built on PCA neighbours.

## 5b. Does Leiden on scVI keep near and far cells apart?

**How:** one scVI model on all 8 mice, with each mouse as a batch (so scVI removes mouse
differences). Repo baseline settings: raw counts, 10 latent dimensions, 100 epochs (63 min on
CPU). Then, per diseased mouse, Leiden clustering on the scVI embedding, with resolution tuned
so the cluster count equals SEACells' metacell count (about 75 cells per cluster; sizes vary
6–212). Scored by exactly the same code as section 5 (`spatial/zeng_metacell_score.py`).

| Cells compared | Near cells | In a mostly-near cluster (SEACells) | Enrichment (best possible) (SEACells) | **Signal kept** (SEACells) |
|---|---|---|---|---|
| **Astro 10–30 µm** | 314 | **6%** (8%) | 1.35 (9.6) (1.17) | **29%** (17%) |
| **Micro1 0–10 µm** | 78 | 17% (26%) | 1.63 (9.0) (1.19) | **11%** (16%) |
| **Micro2 0–10 µm** | 57 | 53% (40%) | 1.66 (4.3) (1.32) | **33%** (16%) |
| Micro 0–10 µm | 589 | 59%* (62%) | 1.54 (3.0) (1.27) | 55% (32%) |
| Micro3 0–10 µm | 403 | 92%* (90%) | 1.03 (1.5) (1.01) | 19% (14%) |

\* Inflated by chance, as in section 5.

- **scVI is a stronger baseline than SEACells, but still loses most of the niche signal.**
  Astrocytes keep 29% (vs 17%), all microglia 55% (vs 32%). Normal microglia (Micro1) are no
  better: 11%. Enrichment stays far below the best possible.
- **So scProto must beat scVI, not only SEACells:** the target is clearly above 29% signal kept
  for astrocytes and above 11–33% for normal microglia.
- Cell type is kept better than SEACells: 88–92% of a cluster's cells are one type (77–84%).

**Checks of scVI itself** (all 8 mice, scVI embedding vs the 30-PC PCA of section 6):
- **Batch effect removed:** median batch score 0.72 in PCA → **0.11** in scVI (0 = mixed).
- **Disease states not erased:** a risk of batch correction is that it pushes disease-only cells
  (attack-mode microglia) onto control cells. For near-plaque microglia, the share of their 30
  most similar microglia that come from control mice rises only from 4% (PCA) to 8% (scVI), at
  13 months, vs 25% if fully mixed. At 8 months: 6% → 16%, vs 39%. So they stay distinct;
  scVI's weak niche result is not caused by batch correction.

## 6. Batch effect between mice

**How:** the 2 mice of one age and group are biologically alike but were processed in
different lab runs. For each cell, take its 30 most similar cells of the same type in those two
mice. **Batch score:** 0 = the two mice mix perfectly; 1 = all similar cells come from its own mouse.

| Cell type | 13 mo disease | 13 mo control | 8 mo disease | 8 mo control |
|---|---|---|---|---|
| Micro | 0.72 | 0.43 | 0.30 | 0.68 |
| Astro | 0.83 | 0.58 | 0.35 | 0.73 |
| CTX-Ex | 0.92 | 0.67 | 0.73 | 0.89 |
| CA1 | 0.98 | 0.87 | 0.86 | 0.98 |

The median over all types is **0.72**; with mouse labels shuffled it is 0.00. So standard methods
would partly group cells by mouse. **Limit:** lab run, individual mouse and slice position can't be told apart.

## 7. Caveats

- **Other cells' RNA ("spillover"):** RNA from a neighbour's thin arms can land on a cell, so
  another type's marker shows up (Gfap or Vim in oligodendrocytes or blood-vessel cells). Not
  corrected. It matters little for microglia and astrocyte genes in their own type.
- **"Far" isn't "healthy":** far microglia in diseased mice are already more activated than in
  controls, partly because plaques above or below the slice are invisible. So near vs far *underestimates* the effect.
- **Few cells and mice:** 4 diseased mice; near groups of 18–310 cells per mouse. The
  "inside normal microglia" case rests on 2 genes.
- **Brain region:** handled. DESeq2 has region in its model, and PCA and SEACells are scored within one region.

## 8. Checks against other analyses

**The C-SIDE paper** (Cable 2022, *Nat Methods*) studied a *different* Alzheimer's mouse (J20,
Slide-seq) with a spillover-aware method. Its reported genes vs our DESeq2:

| Cell type | Gene | C-SIDE log2FC | Our log2FC (adjusted P) |
|---|---|---|---|
| Astro | Gfap | +1.35 | +1.16 (3e-14) ✓ |
| Micro | Ctsb / Ctsd / Ctsl | +1.65 / +1.30 / +1.96 | +1.02 / +0.98 / +1.48 (all ≤ 2e-05) ✓ |
| Micro | P2ry12 | −1.33 | −1.42 (2e-06) ✓ |
| Micro | Apoe | +1.58 | +1.79 (6e-13) ✓ |
| Micro | Grn / Cx3cr1 | +0.79 / −0.68 | +0.48 / −0.24, same direction, not significant |
| Astro / Micro | C4b / Ctsz | +0.85 / +1.11 | not tested (too few counts) |

**All 8 testable genes go the same direction, and 6 are significant.**

**The Zeng paper's own method** (from the authors' code, github.com/wanglab-broad/mAD-analysis):
- **How it works:** for each gene, take the ring where it is highest and test it against all other cells (Wilcoxon, cells pooled, no correction for testing many genes).
- **Main list reproduces:** their all-cells list at 13 months gives 68 genes here vs 76 in the paper, with 5 false alarms. It mostly reflects "more microglia near plaques", a change in which cells are there rather than inside one cell type.
- **Per-cell-type lists are mostly false alarms:** shuffled distances give as many genes (556 vs 526 for microglia).
- **8-month gap:** their 8-month list half-reproduces because of how rings are drawn. They trace each plaque's outline; we use circles.

Other options we tried and rejected are in ADR 0003: a single-cell test in each mouse, and our first simple pseudobulk test.

## 9. Next

1. **scProto**: the spatial (BANKSY) graph vs the expression-only graph, scored the same way. Goal: beat both baselines' signal kept: astrocytes above 29% (scVI; SEACells 17%), normal microglia (Micro1) above 16%.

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
| `zeng_deseq2.py` (`--shuffle`) | 3 (main test) | `deseq2/`, `deseq2_shuffled/` |
| `zeng_niche_genes.py` (`--shuffle`, `--region`) | 3 (cell counts); first simple test (ADR 0003) | `niche_genes*/` |
| `zeng_niche_examples.py` | 3 (Cst7 example, plots); ADR 0003 option 2 | `niche_examples/` |
| `zeng_pca_check.py` | 4 | `pca_check/` |
| `zeng_seacells.py` (`--score-only`) | 5 | `seacells/` (metacells in `runs/…/seacells/assignments.csv`) |
| `zeng_scvi.py` (`--skip-train`) | 5b | `scvi/` (embedding and clusters in `runs/…/scvi/`) |
| `zeng_metacell_score.py` | 5, 5b (shared scoring, imported) | — |
| `zeng_batch_check.py` | 6 | `batch_check/` |
| `zeng_paper_code_sdeg.py` (`--shuffle`, `--seed`, `--dist-shift-um`) | 8 | `paper_code_sdeg*/` |
| `zeng_paper_sdeg.py`, `zeng_compare_tests.py` | superseded first attempt | `paper_sdeg*/` |

- **Environment** (Windows laptop, 2026-11-29): Python 3.13.11, anndata 0.13.2, pandas 3.0.5,
  numpy 2.4.6, scipy 1.18.0, scikit-learn 1.9.0, scanpy 1.12.4, matplotlib 3.11.1,
  SEACells 0.3.3, pydeseq2 0.7.0, formulaic 1.2.2. Section 5b also: scvi-tools 1.5.0.post1,
  torch 2.13.0+cpu (CPU only), leidenalg 0.12.0, igraph 1.0.0.
