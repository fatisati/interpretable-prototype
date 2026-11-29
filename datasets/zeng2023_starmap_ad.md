# Zeng 2023: Alzheimer's mouse brains (spatial, STARmap PLUS)

Spatial pick 1 for `tasks/spatial_metacells.md`. Commands: `docs/runbook.md` (search "Zeng").
Why DESeq2 picks the niche genes: `docs/decisions/0003-niche-gene-test.md`.
**Done** (2026-11-29): niche genes, PCA check, SEACells, Leiden on scVI, batch effect. **Not done:** scProto.

## Summary

**The question:** cells next to an Alzheimer's plaque switch some genes on or off. Do standard
metacell methods keep those cells apart, or average the difference away? If they average it away,
that's the gap scProto must close.

**The answer key:** each cell's distance to the nearest plaque. It comes from a stain (an image),
not from the genes, so it's an independent label to grade methods against.

**The steps, in order** (each needs the one before):

| Step | Question | Answer | Section |
|---|---|---|---|
| 1 | Do cells change genes near plaques? | **Yes, in a few genes.** Microglia within 10 µm: 42 genes (Cst7, Apoe, Trem2 up; P2ry12 down). Astrocytes 10–30 µm away: 7 genes (Vim, Gfap up). Another lab's Alzheimer's mouse shows the same genes | 3 |
| 2 | Can one cell show it, and does gene similarity (PCA) group near cells together? | **Weakly, and mostly no.** Near cells score higher on the niche genes but overlap with far cells, and they're spread among far cells in PCA | 4 |
| 3 | Do standard metacells keep the niche signal? | **No.** SEACells keeps 16–17% of it for astrocytes and "normal" microglia; Leiden on scVI keeps 11–33% | 5 |
| – | Do mice differ by lab run (batch effect)? | **Strongly** (0.72 on a 0–1 scale); scVI removes most of it (0.11) | 6 |

**So the gap exists**, and all scores are computed within one mouse and one brain region, so
differences between mice or regions can't fake a result. **Target for scProto:** keep clearly
more than 29% of the astrocyte signal and more than 16% for "normal" microglia.

---

## 1. Biology in short

- **Amyloid plaques:** lumps of sticky protein (amyloid-beta) between brain cells in Alzheimer's
  disease, about one cell wide (10–15 µm). The brain fails to clear the protein, so it piles up.
  Nearby cells react to it like to a splinter, so cells close to a plaque use different genes.
- **Mice:** 8 mice: diseased ("TauPS2APP", they grow plaques) and control, 8 and 13 months old,
  2 per group. One thin brain slice per mouse.
- **Data per cell:** counts of 2,766 genes plus x/y position.
- **Stain:** a dye that binds only plaques, added to the same slice after the gene readout, so
  plaques show up in the image at known positions. Plaque distance therefore comes from the
  image, not the genes. A label built from genes would make the test circular: grading methods
  with an answer key made from the same data they see.

| Cell type | Job | What the paper reports near plaques |
|---|---|---|
| **Microglia** | Immune cleaners | Wrap the plaque (0–10 µm), switch to "attack" mode (DAM, disease-associated microglia) |
| **Astrocytes** | Support cells | Turn "reactive" (activated, stressed) one ring out (10–30 µm) |
| Oligodendrocytes, OPC | Make nerve insulation | Gather 10–40 µm out; weak gene changes |
| Neurons | Signalling | Fewer right at the plaque |

![tissue map](../results/spatial_metacells/zeng2023_starmap_ad/figures/fig1_tissue_map.png)

*Figure 1. What "near" and "far" mean, in one patch of brain. Grey discs are plaques; dashed rings
are 10 and 30 µm from their edge. Microglia (left) crowd onto the plaques; astrocytes (right) sit
further out. The paper calls this a "core–shell".*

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

## 3. Step 1: are there niche genes at all?

**Why first:** if near-plaque cells don't differ in their genes, there's nothing for a metacell
method to keep, and steps 2–3 would be meaningless.

**What we did.** We always compare near vs far cells of the **same cell type**.
1. **Chose near and far.** Microglia pile up at the plaque and astrocytes one ring out
   (table below), so near = 0–10 µm for microglia and 10–30 µm for astrocytes. Far = more than
   50 µm. The rings in between are left out, so the two groups are clearly different.
2. **Added up counts (pseudobulk).** In each mouse and brain region, the raw counts of all near
   cells go into one profile and all far cells into another. Why: one cell holds only 0–4
   counts of a gene, too few to compare, while dozens of cells added up give a clear number.
   A profile needs ≥ 10 cells, and a mouse counts only if it has both near and far.
3. **Dropped rare genes** with too few counts to test. Only 112–550 of the 2,766 genes survive,
   depending on the group.
4. **Compared near vs far with DESeq2**, a standard test for counts. For each gene:
   - It scales each profile by its size, so a profile from 300 cells doesn't look "higher"
     than one from 20 cells.
   - It fits `~ mouse + region + niche`. Read it as: the gene's level in a profile = a level for
     that **mouse** (absorbs lab-run differences) + a level for that **region** (near cells sit
     more often in the cortex) + one **niche** shift for "near", shared by all mice. That shift
     is the reported fold change. So near is only ever compared with far from the same mouse and region.
   - It gives a **P value:** if near and far were really the same for this gene, how likely is a
     shift this big and this consistent across mice, by chance alone?
5. **Called a gene a niche gene** if it is ≥ 1.4× higher or lower near **and** has adjusted
   P < 0.05. The first means the change is big enough to matter; the second, consistent enough
   to trust. **Adjusted:** with about 236 genes tested, plain P < 0.05 would let about 12 pass by
   luck. The Benjamini–Hochberg adjustment tightens the rule so that, of all genes called niche
   genes, at most about 5% are expected to be false alarms.
6. **Checked for false alarms:** shuffled the rings among cells within each mouse and region, and
   reran. A real signal disappears; a flawed test would still find genes.

**Cells available** (4 diseased mice in total; the smallest single mouse in brackets):

| Cell type | 0–10 µm | 10–20 | 20–30 | 30–40 | 40–50 | >50 (far) |
|---|---|---|---|---|---|---|
| Microglia | **593 (18)** | 262 (48) | 138 (16) | 139 (9) | 130 (17) | 1,320 (281) |
| Astrocytes | 48 (4) | **143 (23)** | **179 (27)** | 224 (35) | 214 (43) | 2,727 (622) |
| Cortex neurons | 180 (7) | 530 (88) | 659 (129) | 721 (140) | 786 (183) | 5,891 (1,105) |

**Example, Cst7 in microglia** (one profile per mouse, regions pooled; CPM = the gene's share of
all counts in the profile, per million):

| Mouse | Cells added up, near / far | Cst7 CPM, near / far | Near ÷ far | Cells with ≥ 1 count, near / far |
|---|---|---|---|---|
| 13 mo, rep 1 | 310 / 364 | 13,217 / 2,790 | 4.7× | 76% / 20% |
| 13 mo, rep 2 | 188 / 370 | 16,389 / 2,748 | 6.0× | 65% / 17% |
| 8 mo, rep 1 | 18 / 305 | 10,847 / 2,499 | 4.3× | 56% / 18% |
| 8 mo, rep 2 | 77 / 281 | 8,959 / 2,469 | 3.6× | 53% / 19% |

Cst7 is 4–6× higher near plaques in **every** mouse, so chance is a poor explanation: tiny P
value, niche gene. Compare a made-up gene at 3×, 0.5×, 2× and 1× in the 4 mice. Its average is
about 1.3×, but the mice disagree, so chance explains it easily: large P value, not a niche gene.

**What we saw.**

![volcano](../results/spatial_metacells/zeng2023_starmap_ad/figures/fig2_volcano.png)

*Figure 2. Each dot is one gene. Right = higher near plaques, up = stronger evidence. Coloured dots
are niche genes; grey dots are the same test with shuffled distances, and they all stay at the bottom.*

| Cells compared | Niche genes (genes tested) | Main genes (↑ higher near plaque, ↓ lower) |
|---|---|---|
| **Microglia 0–10 µm** | **42** (236) | ↑ Cst7 (5×), Apoe, Trem2, Ctsl, Cd9, Clec7a; ↓ P2ry12 (the "calm microglia" gene) |
| **Astrocytes 10–30 µm** | **7** (280) | ↑ Vim (3×), Gfap (2×), Cd9, Aqp4; ↓ Mfge8, Nrgn |
| Inside Micro1 ("normal" microglia) | 2 (112) | ↑ Apoe, Ctsb |
| Oligodendrocytes, blood-vessel cells, neurons | 0–4 | Vim, Gfap, C1qa: probably other cells' RNA (section 7) |

**What it means.**
- **The niche genes are real:**
  - Shuffled distances give **0** genes in every group.
  - The genes match the paper and another lab's Alzheimer's mouse (section 8).
- **It's the attack program the paper describes:** microglia turn on genes for eating debris (Cst7, Ctsl, Apoe, Trem2) and turn off their "calm" gene. Astrocytes turn on reactive genes (Gfap, Vim).
- **The signal is small:** a few dozen genes in microglia, 7 in astrocytes.
- **Part of it sits inside one author cluster:** even "normal" microglia (Micro1) at a plaque switch on Apoe and Ctsb. A method that only finds the authors' clusters would miss this.

## 4. Step 2: can one cell show it, and does PCA group near cells together?

**Why:** SEACells and most metacell methods group cells by how similar their gene profiles are, in
PCA space. If a near cell's most similar cells are mostly far cells, metacells will mix near and
far before any averaging happens.

**What we did** (inside one mouse and one brain region, cells of one type only):
1. **Niche score per cell** = the average expression of the up niche genes minus the down ones.
   - **AUC** measures how well it separates near from far: the chance that a random near cell scores higher than a random far cell. 0.5 = no difference, 1 = perfect split.
   - Somewhat optimistic, because the genes were picked using these labels.
2. **PCA neighbours.** With the same PCA the SEACells baseline uses (all cells, all genes, 50 PCs),
   we took each near cell's 15 most similar cells.
   - **Enrichment** = the share of those that are also near, divided by the share expected by chance.
   - Example: if 20% of a mouse's astrocytes are near, a random 15 would be 20% near, so enrichment = 1 (fully mixed). If 60% of the 15 were near, enrichment would be 3 (clearly grouped).
   - **Noise level** = the 95th percentile of enrichment after shuffling the near/far labels 200 times.
3. **Picture:** a UMAP of the same PCA, i.e. a 2D map where cells with similar genes sit close together.

**What we saw.**

![niche score](../results/spatial_metacells/zeng2023_starmap_ad/figures/fig3_niche_score.png)

*Figure 3. Near cells (blue) score higher than far cells (orange), but the two groups overlap.
The figure pools all 4 mice and regions, so its AUCs (0.87, 0.69) differ slightly from the table
below, which scores each mouse and region separately and then averages.*

![umap](../results/spatial_metacells/zeng2023_starmap_ad/figures/fig4_umap_mixing.png)

*Figure 4. One mouse, cortex only; top row astrocytes, bottom row "normal" microglia. Left
column: near cells (blue) are spread among far cells (orange), not in a corner of their own.
Right column: high niche scores are scattered too, so the niche program is not what shapes the map.*

| Cells compared | Near cells | Niche-score AUC | PCA enrichment | Noise level |
|---|---|---|---|---|
| Microglia 0–10 µm | 589 | 0.85 | 1.37 | 1.14 |
| Astrocytes 10–30 µm | 314 | 0.70 | 1.18 | 1.34 |
| Micro1 ("normal") 0–10 µm | 78 | 0.79 | 1.17 | 1.45 |
| Micro2 ("normal") 0–10 µm | 57 | 0.84 | 1.43 | 1.35 |

**What it means.**
- **One cell carries the signal, but weakly:** AUC 0.70–0.85, clearly better than chance but far from a clean split.
- **Gene similarity doesn't group near cells:** astrocytes and Micro1 are within noise; all microglia and Micro2 are only slightly above it. In PCA the small niche program is drowned out by bigger differences, such as cell subtype and noise.
- **This is exactly the task's claim:** a small niche program on top of a large shared program. Methods that group by overall similarity should mix near and far cells; step 3 tests that.
- **Near "normal" microglia lean towards attack mode but aren't absorbed:** 55–62% of near Micro2's PCA neighbours are Micro3, vs about 40% for far Micro2.

## 5. Step 3: do standard metacells keep the niche signal?

**Why:** this is the actual test. A metacell replaces each cell by the average of its group. If a
group mixes near and far cells, the near-vs-far difference is averaged away.

**What we did.**
1. **Built groups of about 75 cells** in each diseased mouse with two baselines. The same group
   size keeps the comparison fair.
   - **SEACells:** repo baseline settings, 109–138 metacells per mouse, 12 min.
   - **Leiden on scVI:** one scVI model on all 8 mice, with mouse as the batch, so scVI removes
     differences between mice (63 min on CPU). Then Leiden clustering per mouse, tuned to give
     SEACells' group count. Group sizes vary from 6 to 212.
2. **Scored both with the same code** (`spatial/zeng_metacell_score.py`), inside one mouse and one region:
   - **Signal kept**, the main number. For each niche gene from step 1, compare the near ÷ far
     difference before and after averaging, then sum over all niche genes. 100% = nothing lost,
     0% = all lost. Example: Vim in astrocytes is 1.77× higher near in single cells, but only 1.21×
     after SEACells averaging, so about a third of its difference is left.
   - **Near cells kept together:** the share of near cells whose group is mostly near cells of their type.

**What we saw.**

![averaging per gene](../results/spatial_metacells/zeng2023_starmap_ad/figures/fig5_averaging.png)

*Figure 5. One row per niche gene. Black dot = single cells; square and diamond = after averaging.
The closer a marker moves to 1×, the more of that gene's signal is lost.*

Two notes on reading Figure 5:
- This simple calculation (counts added up per mouse and region, no model) is noisier than DESeq2, so its fold changes are smaller: Vim is 1.77× here vs 3× from DESeq2 in section 3. Aqp4, Pfkp and Cd9 show almost no difference even in single cells. The astrocyte number is driven by Nrgn, Mfge8, Vim and Gfap.
- The right panel uses the microglia niche genes, measured in Micro1 cells.

![signal kept](../results/spatial_metacells/zeng2023_starmap_ad/figures/fig6_signal_kept.png)

*Figure 6. Left: the share of the niche signal that survives averaging. Right: the share of near
cells grouped mainly with other near cells.*

| Cells compared | Signal kept, SEACells | Signal kept, scVI | Near cells kept together, SEACells / scVI |
|---|---|---|---|
| **Astrocytes 10–30 µm** | **17%** | **29%** | 8% / 6% |
| **Micro1 ("normal") 0–10 µm** | **16%** | **11%** | 26% / 17% |
| **Micro2 ("normal") 0–10 µm** | **16%** | **33%** | 40% / 53% |
| All microglia 0–10 µm | 32% | 55% | 62% / 59% (high by chance) |

**What it means.**
- **Both baselines average most of the niche signal away.** 92–94% of near-plaque astrocytes
  sit in a group where at least half of the astrocytes are far. Their average then looks normal, and 83% (SEACells) or
  71% (scVI) of the reactive signal is lost.
- **The loss comes from mixing, not from averaging itself.** Groups that held only near cells
  would keep the signal; these groups are far from that.
- **The methods do what they're built for:** they keep cell type (77–84% of a SEACells metacell's
  cells are one type, 88–92% for scVI). The niche is just too small a difference to drive the grouping.
- **scVI is the stronger baseline but still loses most of it.** So **scProto must beat scVI**, not only SEACells.
- **scVI checks passed:**
  - **Batch effect removed:** 0.72 → 0.11.
  - **Disease states not erased:** at 13 months, only 8% of near microglia's similar cells come from control mice, vs 25% if fully mixed (8 months: 16% vs 39%). So scVI's weak result isn't caused by batch correction.
- **"All microglia" looks better only by chance:** near cells are about half of all microglia in 13-month mice.

## 6. Batch effect between mice

**Why:** the 2 mice of one age and group are biologically alike but were processed in different
lab runs. If similar cells mostly come from the same mouse, methods would group cells by mouse.

**What we did.** For each cell, we took its 30 most similar cells of the same type in those two
mice (PCA) and counted how many came from its own mouse. **Batch score:** 0 = the two mice mix
perfectly; 1 = all similar cells come from its own mouse.

**What we saw.**

| Cell type | 13 mo disease | 13 mo control | 8 mo disease | 8 mo control |
|---|---|---|---|---|
| Microglia | 0.72 | 0.43 | 0.30 | 0.68 |
| Astrocytes | 0.83 | 0.58 | 0.35 | 0.73 |
| Cortex neurons | 0.92 | 0.67 | 0.73 | 0.89 |

Median over all types: **0.72** in PCA, **0.11** after scVI. Shuffled mouse labels give 0.00.

**What it means.** It's a strong batch effect: cells group by mouse unless a method removes it.
That's why every score above is computed inside one mouse. **Limit:** lab run, individual mouse and slice position can't be told apart.

## 7. Caveats

- **Other cells' RNA ("spillover"):** RNA from a neighbour's thin arms can land on a cell, so
  another type's marker shows up, e.g. Gfap in oligodendrocytes. Not corrected. It matters little
  for microglia and astrocyte genes in their own type.
- **"Far" isn't "healthy":** far microglia in diseased mice are already more activated than in
  controls; plaques above or below the slice are invisible. So near vs far *underestimates* the effect.
- **Few cells and mice:** 4 diseased mice; near groups of 18–310 cells per mouse. The "inside
  normal microglia" case rests on 2 genes.
- **Brain region:** handled. DESeq2 has region in its model, and all scores are computed within one region.

## 8. Checks against other analyses

**C-SIDE paper** (Cable 2022, *Nat Methods*): a *different* Alzheimer's mouse (J20, Slide-seq),
analysed with a method that corrects for other cells' RNA. log2FC = fold change on a log2 scale:
+1 = 2× higher near, −1 = 2× lower.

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
- **8-month gap:** their 8-month list half-reproduces because of how rings are drawn. They trace each plaque's outline; we use circles.

ADR 0003 lists the other options we tried and rejected.

## 9. Next

**scProto:** the spatial (BANKSY) graph vs the expression-only graph, scored with the same code as
section 5. **Goal:** more than 29% signal kept for astrocytes and more than 16% for normal microglia
(Micro1), with cell type kept.

## 9b. Audit notes from the `spatial-discovery` branch (2026-11-28, Mac Studio)

- Median 175 counts and 142 genes per cell. Cells per mouse: 8,034–10,372. `region`: Cortex 33,006,
  Hippocampus 32,640, Corpus Callosum 4,677, Alveus 1,842.
- `plaque_ring` in the 4 diseased mice (36,394 cells): 0–10 µm 1,054; 10–20 µm 1,557; 20–30 µm 1,812;
  30–40 µm 2,082; 40–50 µm 2,241; >50 µm 27,648.
- Units check: the paper keeps plaques ">400 pixels (~40 µm²)", and 400 × 0.3167² = 40.1 µm².
  Microglia are 56% of cells within 10 µm of a plaque, against 7% overall.
- Other analyses of this dataset on that branch (`results/spatial_discovery/README.md`): a per-cell
  spillover check (Gfap in endothelial cells near plaques does not survive it), label-free states
  (plain Leiden groups of about 400 cells recover the Micro3-like state, 8–31× more frequent in
  diseased mice), and a planted-program test (a 5-gene program is not isolated even at four-fold).
- A review of sections 3–5, with floor and ceiling rows for "signal kept": `feedback/pr9-zeng-review.md`.

## 10. Reference

- **Paper:** Zeng et al. 2023, *Nat Neurosci* 26:430–446, doi:10.1038/s41593-022-01251-x
  (free: PMC11332722). **Data:** Zenodo 10.5281/zenodo.7332091. **Authors' code:**
  github.com/wanglab-broad/mAD-analysis (commit 4948a99).
- **Data:** 72,165 cells × 2,766 genes, raw counts; 8–10k cells per mouse; 88/99/136/192 plaques
  in the 4 diseased mice; 0.3167 µm per coordinate unit. Distance = to plaque center minus plaque
  radius. Raw CSVs have a second header row (`TYPE`). Full cell counts: `niche_genes/counts_*.csv`.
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
| `zeng_figures.py` | Figures 1–6 | `figures/` |
| `zeng_paper_code_sdeg.py` (`--shuffle`, `--seed`, `--dist-shift-um`) | 8 | `paper_code_sdeg*/` |
| `zeng_niche_genes.py`, `zeng_niche_examples.py` | cell counts, Cst7 example; rejected options in ADR 0003 | `niche_genes*/`, `niche_examples/` |
| `zeng_paper_sdeg.py`, `zeng_compare_tests.py` | superseded first attempt | `paper_sdeg*/` |

- **Environment** (Windows laptop, 2026-11-29): Python 3.13.11, anndata 0.13.2, pandas 3.0.5,
  numpy 2.4.6, scipy 1.18.0, scikit-learn 1.9.0, scanpy 1.12.4, matplotlib 3.11.1, umap-learn 0.5.12,
  SEACells 0.3.3, pydeseq2 0.7.0, formulaic 1.2.2, scvi-tools 1.5.0.post1, torch 2.13.0+cpu,
  leidenalg 0.12.0, igraph 1.0.0.
