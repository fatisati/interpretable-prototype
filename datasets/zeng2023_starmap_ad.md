# Zeng 2023: Alzheimer's mouse brains (spatial, STARmap PLUS)

Spatial pick 1 for `tasks/spatial_metacells.md`. Commands: `docs/runbook.md` (search "Zeng").
Why DESeq2 picks the niche genes: `docs/decisions/0003-niche-gene-test.md`.
**Done** (2026-11-29): niche genes, PCA check, SEACells, Leiden on scVI, batch effect. **Not done:** scProto.

## Summary

Brain cells switch genes on when they sit next to an Alzheimer's plaque. We know where every
plaque is from a stain, not from the genes, so the niche label is independent of expression.

| Question | Answer | Section |
|---|---|---|
| Do cells change genes near plaques? | **Yes.** Microglia within 10 µm: 42 genes (Cst7, Apoe, Trem2 up; P2ry12 down). Astrocytes 10–30 µm away: 7 genes (Vim, Gfap up). Another lab's Alzheimer's mouse shows the same genes | 3 |
| Can one cell show it? | **Weakly.** Near cells score higher on these genes, but near and far overlap a lot | 4 |
| Does gene similarity (PCA) group near cells together? | **Mostly no.** Near cells are spread among far cells | 4 |
| Do standard metacells keep the niche signal? | **No.** SEACells keeps 16–17% of it for astrocytes and "normal" microglia; Leiden on scVI keeps 11–33% | 5 |
| Batch effect between mice? | **Strong** (0.72 on a 0–1 scale); scVI removes most of it (0.11) | 6 |

**So the gap scProto must close exists:** the niche genes are real, and standard metacells
average most of them away. **Target for scProto:** keep clearly more than 29% of the astrocyte
signal and more than 16% for "normal" microglia.

---

## 1. Biology in short

- **Amyloid plaques:** lumps of sticky protein (amyloid-beta) between brain cells in Alzheimer's
  disease, about one cell wide (10–15 µm). The brain fails to clear the protein, so it piles up.
  Nearby cells react to it like to a splinter, so cells close to a plaque use different genes.
- **Mice:** 8 mice: diseased ("TauPS2APP", they grow plaques) and control, 8 and 13 months
  old, 2 per group. One thin brain slice per mouse.
- **Data per cell:** counts of 2,766 genes plus x/y position.
- **Stain:** a dye that binds only plaques, added to the same slice after the gene readout, so
  plaques show up in the image at known positions. Plaque distance therefore comes from the
  image, not the genes. A label built from genes would make the test circular: grading methods
  with an answer key made from the same data they see.

| Cell type | Job | What the paper reports near plaques |
|---|---|---|
| **Microglia** | Immune cleaners | Wrap the plaque (0–10 µm), switch to "attack" mode (DAM) |
| **Astrocytes** | Support cells | Turn "reactive" one ring out (10–30 µm) |
| Oligodendrocytes, OPC | Make nerve insulation | Gather 10–40 µm out; weak gene changes |
| Neurons | Signalling | Fewer right at the plaque |

## 2. The labels (one row = one cell)

| Column | Meaning |
|---|---|
| `label` | **The mouse**, e.g. `13months-disease-replicate_1`. 1 mouse = 1 slice. `donor_id` is the same as a code |
| `group`, `time`, `replicate` | disease/control; 8/13 months; which of the 2 mice |
| `batch` | Lab run. The 2 mice of one age and group were always in **different** batches |
| `region`, `region_merged` | Brain area: Cortex, Hippocampus, Corpus Callosum (+ Alveus, merged into Hippocampus) |
| `top_level_cell_type` | **Cell type**, 13 values (Micro, Astro, Oligo, OPC, CTX-Ex, CA1–3, DG, Inh, Endo, SMC, LHb) |
| `sub_level_cell_type` | 33 finer clusters. Micro1/2 = "normal" microglia, **Micro3 = attack mode**; Astro3 = reactive |
| `plaque_dist_um` | Distance to the nearest plaque edge, in µm. Added by us; empty in control mice |
| `plaque_ring` | That distance in 10 µm rings: 0-10, 10-20, … >50. **Our niche label** |

Both cell-type levels come from the authors clustering expression. So never give scProto the
sub-level labels; use them only to check results.

## 3. Niche genes: which genes change near plaques?

**What we did.**
1. **Defined near and far** from the stain (Figure 1):
   - **Microglia:** near = within 10 µm of a plaque edge.
   - **Astrocytes:** near = 10–30 µm, where the paper says they react.
   - **Far** = more than 50 µm. The rings in between are left out, so the two groups are clearly different.
2. **Added up counts:** in each mouse and brain region, the raw counts of all near cells of one
   type into one profile, and all far cells into another. This adding-up is called **pseudobulk**.
   One cell has only 0–4 counts of a gene, too few to judge; a profile of dozens of cells is clear.
3. **Tested with DESeq2**, the standard tool for comparing such profiles, with design
   `~ mouse + region + niche`:
   - Near vs far is compared *within* each mouse, which cancels the batch effect.
   - Brain region is accounted for, because near cells sit more often in the cortex.
   - A **niche gene** must have adjusted P < 0.05 and be ≥ 1.4-fold higher or lower.
4. **Checked for false alarms:** reran everything with distances shuffled among cells of the
   same mouse and region. Any gene found then is noise.

![tissue map](../results/spatial_metacells/zeng2023_starmap_ad/figures/fig1_tissue_map.png)

*Figure 1. What "near" and "far" mean. Grey discs are plaques; dashed rings are 10 and 30 µm
from their edge. Microglia (left) cluster right on the plaques; astrocytes (right) sit further out.*

**What we saw.**

![volcano](../results/spatial_metacells/zeng2023_starmap_ad/figures/fig2_volcano.png)

*Figure 2. Each dot is one gene. Right = higher near plaques, up = stronger evidence. Coloured
dots are niche genes; grey dots are the same test with shuffled distances.*

| Cells compared | Niche genes | Main genes (↑ higher near plaque, ↓ lower) |
|---|---|---|
| **Microglia 0–10 µm** | **42** | ↑ Cst7 (5×), Apoe, Trem2, Ctsl, Cd9, Clec7a; ↓ P2ry12 (the "calm microglia" gene) |
| **Astrocytes 10–30 µm** | **7** | ↑ Vim (3×), Gfap (2×), Cd9, Aqp4 |
| Inside Micro1 ("normal" microglia) | 2 | ↑ Apoe, Ctsb |
| Oligodendrocytes, blood-vessel cells, neurons | 0–4 | Vim, Gfap, C1qa: probably other cells' RNA (section 7) |

**What it means.**
- **The niche genes are real:**
  - Shuffled distances give **0** genes; the grey dots in Figure 2 all stay at the bottom.
  - The genes match the paper and another lab's Alzheimer's mouse (section 8).
- **This is the attack program the paper describes:** microglia turn on genes for eating debris (Cst7, Ctsl, Apoe, Trem2) and turn off their "calm" gene. Astrocytes turn on reactive genes (Gfap, Vim).
- **A small part hides inside the authors' own clusters:** even "normal" microglia (Micro1) at a plaque switch on Apoe and Ctsb. Few cells carry this, so it's a weaker case than astrocytes.
- **Limit:** only 112–550 of the 2,766 genes have enough counts to be tested in these small groups.

## 4. Can one cell show it, and does PCA group near cells together?

**What we did.**
1. **Niche score per cell:** for each cell, the average of its up niche genes minus the average of
   its down niche genes. Then we asked how well this score tells near from far cells. That is
   measured by the **AUC**: the chance that a random near cell scores higher than a random far
   cell. 0.5 = no difference, 1 = perfect split.
2. **PCA neighbours:** with the same PCA that SEACells uses (all cells, all genes), we took each
   near cell's 15 most similar cells of the same type, in the same mouse and brain region.
   - **Enrichment** = the share of those that are also near, divided by the share expected by chance.
   - 1 = near cells are fully mixed with far cells; above about 3 = they form their own group.
3. **Picture:** a UMAP of the same PCA, i.e. a 2D map where cells with similar genes sit close together.

**What we saw.**

![niche score](../results/spatial_metacells/zeng2023_starmap_ad/figures/fig3_niche_score.png)

*Figure 3. Niche score of single cells. Near cells (blue) score higher than far cells (orange),
but the two groups overlap.*

![umap](../results/spatial_metacells/zeng2023_starmap_ad/figures/fig4_umap_mixing.png)

*Figure 4. One mouse, cortex only. Left: near cells (blue) are spread among far cells (orange),
not in a corner of their own. Right: the same map coloured by niche score. High scores are
scattered too, so the niche program is not what shapes the map.*

| Cells compared | Near cells | Niche-score AUC | PCA enrichment | Noise level of enrichment |
|---|---|---|---|---|
| Microglia 0–10 µm | 589 | 0.85 | 1.37 | 1.14 |
| Astrocytes 10–30 µm | 314 | 0.70 | 1.18 | 1.34 |
| Micro1 ("normal") 0–10 µm | 78 | 0.79 | 1.17 | 1.45 |
| Micro2 ("normal") 0–10 µm | 57 | 0.84 | 1.43 | 1.35 |

**What it means.**
- **One cell carries the signal, but weakly.** AUC is 0.70–0.85: clearly better than chance, far from a clean split.
- **Gene similarity doesn't group near cells.** Enrichment is 1.2–1.4, about what shuffled labels give. In PCA the small niche program is drowned out by bigger differences, such as cell subtype and noise.
- **This is exactly the task's claim:** a small niche program on top of a large shared program. Methods that group cells by overall gene similarity should therefore mix near and far cells. Section 5 tests that.
- **Near "normal" microglia lean towards attack-mode cells** but aren't absorbed: 55–62% of their PCA neighbours are Micro3, vs about 40% for far ones.

## 5. Do standard metacells keep the niche signal?

**What we did.**
1. **Built metacells** in each diseased mouse with the two baselines:
   - **SEACells** (repo baseline settings): about 75 cells per metacell, 12 min.
   - **Leiden on scVI**: one scVI model on all 8 mice, with mouse as the batch, so scVI removes
     mouse differences (63 min on CPU). Then Leiden clustering per mouse, tuned to give the same
     number of groups as SEACells.
2. **Scored both the same way** (`spatial/zeng_metacell_score.py`), within one mouse and one brain region:
   - **Signal kept:** replace each cell by its metacell's average, then redo the near-vs-far
     comparison on the niche genes. 100% = the averaged cells still show the full difference;
     0% = averaging erased it.
   - **Near cells kept together:** the share of near cells whose metacell is mostly near cells of their type.

**What we saw.**

![signal kept](../results/spatial_metacells/zeng2023_starmap_ad/figures/fig5_signal_kept.png)

*Figure 5. Left: share of the niche signal that survives averaging. Right: share of near cells
grouped mainly with other near cells.*

| Cells compared | Signal kept, SEACells | Signal kept, scVI | Near cells kept together, SEACells / scVI |
|---|---|---|---|
| **Astrocytes 10–30 µm** | **17%** | **29%** | 8% / 6% |
| **Micro1 ("normal") 0–10 µm** | **16%** | **11%** | 26% / 17% |
| **Micro2 ("normal") 0–10 µm** | **16%** | **33%** | 40% / 53% |
| All microglia 0–10 µm | 32% | 55% | 62% / 59% (high by chance) |

**What it means.**
- **Both baselines average most of the niche signal away.** Example: 92–94% of near-plaque
  astrocytes share a metacell with mostly far astrocytes. Their average then looks normal, and
  83% (SEACells) or 71% (scVI) of the reactive signal is lost.
- **scVI is the stronger baseline**, but it still loses most of the signal. So **scProto must beat
  scVI**, not only SEACells.
- **Not a batch-correction artefact:** scVI keeps attack-mode microglia distinct from control
  cells. Only 8% of near microglia's similar cells come from control mice, vs 25% if fully mixed.
- **Cell type is kept:** 77–84% (SEACells) and 88–92% (scVI) of a metacell's cells are one type.
- **"All microglia" looks better only by chance:** near cells are about half of all microglia in
  13-month mice, so a random group is often mostly near.

## 6. Batch effect between mice

**What we did.** The 2 mice of one age and group are biologically alike but were processed in
different lab runs. For each cell, we took its 30 most similar cells of the same type in those two
mice and counted how many came from its own mouse. **Batch score:** 0 = the two mice mix perfectly;
1 = all similar cells come from its own mouse.

**What we saw.**

| Cell type | 13 mo disease | 13 mo control | 8 mo disease | 8 mo control |
|---|---|---|---|---|
| Microglia | 0.72 | 0.43 | 0.30 | 0.68 |
| Astrocytes | 0.83 | 0.58 | 0.35 | 0.73 |
| Cortex neurons | 0.92 | 0.67 | 0.73 | 0.89 |

Median over all types: **0.72** in PCA, **0.11** after scVI. With mouse labels shuffled it is 0.00.

**What it means.** Cells group by mouse unless a method removes it. That's good for scProto's
story, because batch removal matters here, unlike NSCLC. It's also why every score above is
computed within one mouse. **Limit:** lab run, individual mouse and slice position can't be told apart.

## 7. Caveats

- **Other cells' RNA ("spillover"):** RNA from a neighbour's thin arms can land on a cell, so
  another type's marker shows up, e.g. Gfap in oligodendrocytes. Not corrected. It matters little
  for microglia and astrocyte genes in their own type.
- **"Far" isn't "healthy":** far microglia in diseased mice are already more activated than in
  controls; plaques above or below the slice are invisible. So near vs far *underestimates* the effect.
- **Few cells and mice:** 4 diseased mice; near groups of 18–310 cells per mouse.
- **Brain region:** handled. DESeq2 has region in its model, and all scores are computed within one region.

## 8. Checks against other analyses

**C-SIDE paper** (Cable 2022, *Nat Methods*): a *different* Alzheimer's mouse (J20, Slide-seq),
with a method that corrects for other cells' RNA. Its genes vs our DESeq2:

| Cell type | Gene | C-SIDE log2FC | Our log2FC (adjusted P) |
|---|---|---|---|
| Astro | Gfap | +1.35 | +1.16 (3e-14) ✓ |
| Micro | Ctsb / Ctsd / Ctsl | +1.65 / +1.30 / +1.96 | +1.02 / +0.98 / +1.48 ✓ |
| Micro | P2ry12 | −1.33 | −1.42 (2e-06) ✓ |
| Micro | Apoe | +1.58 | +1.79 (6e-13) ✓ |
| Micro | Grn / Cx3cr1 | +0.79 / −0.68 | +0.48 / −0.24, same direction, not significant |

All 8 testable genes go the same direction, and 6 are significant. Two more (C4b, Ctsz) have too few counts here.

**The Zeng paper's own method** (from the authors' code, github.com/wanglab-broad/mAD-analysis):
- **How it works:** for each gene, take the ring where it is highest and test cells there against all others (Wilcoxon, cells pooled, no correction for testing many genes).
- **Main all-cells list reproduces:** 68 genes here vs 76 in the paper, with only 5 false alarms. It mostly says "more microglia near plaques", a change in which cells are there rather than inside one type.
- **Per-cell-type lists are mostly false alarms:** shuffled distances give as many genes (556 vs 526 for microglia).

ADR 0003 lists the other options we tried and rejected.

## 9. Next

**scProto:** the spatial (BANKSY) graph vs the expression-only graph, scored with the same code as
section 5. **Goal:** more than 29% signal kept for astrocytes and more than 16% for normal microglia
(Micro1), with cell type kept.

## 10. Reference

- **Paper:** Zeng et al. 2023, *Nat Neurosci* 26:430–446, doi:10.1038/s41593-022-01251-x
  (free: PMC11332722). **Data:** Zenodo 10.5281/zenodo.7332091. **Authors' code:**
  github.com/wanglab-broad/mAD-analysis (commit 4948a99).
- **Data:** 72,165 cells × 2,766 genes, raw counts; 8–10k cells per mouse; 88/99/136/192 plaques
  in the 4 diseased mice; 0.3167 µm per coordinate unit. Distance = to plaque center minus plaque
  radius. Raw CSVs have a second header row (`TYPE`).
- **Cells per ring** (diseased mice, total over 4 mice; smallest mouse in brackets). Microglia:
  0–10 µm 593 (18), far 1,320 (281). Astrocytes: 10–30 µm 322 (27), far 2,727 (622).
  Full tables: `niche_genes/counts_*.csv`.
- **Scripts** in `spatial/`; results in `results/spatial_metacells/zeng2023_starmap_ad/<folder>/`.
  Every folder has a `summary.json` with the command, commit and package versions.

| Script | Section | Output folder |
|---|---|---|
| `datasets/scripts/convert_zeng.py` | data | `datasets/processed/zeng2023_starmap_ad/` |
| `zeng_deseq2.py` (`--shuffle`) | 3 | `deseq2/`, `deseq2_shuffled/` |
| `zeng_pca_check.py` | 4 | `pca_check/` |
| `zeng_seacells.py` (`--score-only`) | 5 | `seacells/` (metacells in `runs/…/seacells/`) |
| `zeng_scvi.py` (`--skip-train`) | 5 | `scvi/` (embedding and clusters in `runs/…/scvi/`) |
| `zeng_metacell_score.py` | 5 (shared scoring, imported) | — |
| `zeng_batch_check.py` | 6 | `batch_check/` |
| `zeng_figures.py` | Figures 1–5 | `figures/` |
| `zeng_paper_code_sdeg.py` (`--shuffle`, `--seed`, `--dist-shift-um`) | 8 | `paper_code_sdeg*/` |
| `zeng_niche_genes.py`, `zeng_niche_examples.py` | cell counts; rejected options in ADR 0003 | `niche_genes*/`, `niche_examples/` |
| `zeng_paper_sdeg.py`, `zeng_compare_tests.py` | superseded first attempt | `paper_sdeg*/` |

- **Environment** (Windows laptop, 2026-11-29): Python 3.13.11, anndata 0.13.2, pandas 3.0.5,
  numpy 2.4.6, scipy 1.18.0, scikit-learn 1.9.0, scanpy 1.12.4, matplotlib 3.11.1, umap-learn 0.5.12,
  SEACells 0.3.3, pydeseq2 0.7.0, formulaic 1.2.2, scvi-tools 1.5.0.post1, torch 2.13.0+cpu,
  leidenalg 0.12.0, igraph 1.0.0.
