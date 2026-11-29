# Zeng 2023: Alzheimer's mouse brains, spatial (STARmap PLUS)

Spatial pick 1 for `tasks/spatial_metacells.md`. Commands: `docs/runbook.md` (search "Zeng").
Status (2026-11-29): cell counts, niche genes, batch effect, PCA check and SEACells done.
Not done yet: Leiden-on-scVI, scProto.

**In one sentence:** some brain cells switch genes on when they sit close to an Alzheimer's
plaque, and we know where every plaque is from a stain, not from the genes.

**What we know so far:**
1. **Niche genes exist.** Microglia touching a plaque switch on a core set of attack genes
   (Cst7, Gpnmb, Apoe, Trem2 up; P2ry12 down), about 4-fold, in every mouse. Astrocytes
   10–30 µm away switch on Gfap and Vim. This matches the paper. Our full lists (78 and 12
   genes) are partly inflated by brain region (4.2).
2. **Some of it hides inside the authors' clusters.** Microglia the clustering called "normal"
   (Micro1, Micro2) still switch on attack genes when they sit at a plaque. That is the kind of
   case our task is about.
3. **There is a strong batch effect between mice.** Good for scProto's story, but every
   comparison must be made within one mouse first.
4. **SEACells mixes near and far cells** (4.7), and so does PCA (4.6), although the niche
   genes do differ per cell. Example: 97% of near-plaque astrocytes end up in metacells
   dominated by far astrocytes. **This is the gap scProto should close.**
5. **Few cells near plaques:** 50–600 per cell type over 4 mice; the smallest mouse can have under 20.

---

## 1. The biology, in short

- **Alzheimer's disease:** protein clumps called **amyloid plaques** build up between brain
  cells. A plaque is about 10–15 µm across, about the size of one cell.
- **The mice:** "TauPS2APP" mice carry human disease genes and grow plaques. Control mice are
  normal. 8 mice: diseased and control, 8 and 13 months old, 2 of each.
- **The data:** a thin brain slice per mouse. For each cell: counts of 2,766 genes and its
  x/y position. The same slice is stained to show the plaques.

| Cell type | Job | Near plaques (paper) |
|---|---|---|
| **Microglia** | Immune cleaners | Wrap the plaque (0–10 µm) and switch to "attack" mode: Trem2, Apoe, Cst7 up |
| **Astrocytes** | Support cells | Become "reactive" in the next ring (10–30 µm): Gfap, Vim up |
| Oligodendrocytes, OPC | Make myelin (nerve insulation); OPC = young form | Gather 10–40 µm out; gene changes weak |
| Neurons | Send signals | Fewer of them right at the plaque |

The paper calls this a **"core–shell"**: microglia form the core, astrocytes and
oligodendrocytes the shell. Other labs found the same microglia state (Keren-Shaul 2017,
*Cell*; Chen 2020, *Cell*) and astrocyte state (Habib 2020, *Nat Neurosci*). These three
citations are from memory and not re-checked.

## 2. The labels

Each row of the data is **one cell**; every label below belongs to the cell.

| Column | Values | Meaning |
|---|---|---|
| `label` | e.g. `13months-disease-replicate_1` | **The mouse** (1 mouse = 1 slice = 1 sample). `donor_id` is the same thing as a code |
| `group` | disease / control | Control mice have no plaques |
| `time` | 8months / 13months | Age |
| `replicate` | replicate_1 / _2 | Which of the 2 mice of that age and group |
| `batch` | batch_1 … _4 | Lab run. The 2 replicate mice of the same age and group were **always in different batches** |
| `region` | Cortex, Hippocampus, Corpus Callosum, Alveus | Brain area. The last two are nerve-fiber bundles |
| `top_level_cell_type` | 13 types (Micro, Astro, Oligo, OPC, CTX-Ex, CA1–3, DG, Inh, Endo, SMC, LHb) | **Cell type.** Use this one |
| `sub_level_cell_type` | 33 sub-types (Micro1–3, Astro1–3, Oligo1–3, …) | Finer clusters inside a type. Micro3 = attack-mode microglia (DAM); Astro3 = reactive astrocytes |
| `plaque_dist_um` | µm | Distance to the nearest plaque edge. Added by our converter. Empty in control mice |
| `plaque_ring` | 0-10, 10-20, … 40-50, >50 | That distance in 10 µm rings. **This is our niche label** |

Both cell-type levels come from the authors clustering the gene data. So **never give
scProto the sub-level labels**; they are only for checking results. There is no ready-made
niche column: we build the niche from the plaque stain.

## 3. Why it fits our task, and the risks

| Task need | Met? |
|---|---|
| Niche label that is **not made from genes** | ✓ Main reason: plaques come from a stain |
| A cell type that changes genes by niche | ✓ Microglia, astrocytes (section 4.2) |
| Several mice | ~ 8 mice, but only 4 have plaques |
| Baselines mix near and far cells | ✓ SEACells does (4.7); Leiden-on-scVI not run yet |

Risks:
- **The microglia signal may be too strong:** clustering already found Micro3, so baselines
  may separate near-plaque microglia too. The weaker cases (Micro1/2 near plaques,
  astrocytes) are then the real test.
- **Sparse cells:** median 175 RNA counts per cell. A small gene program is hard to see in one cell.
- **Few cells near plaques** (section 4.1).

## 4. Our results

### 4.1 Cells per cell type and ring

Diseased mice only. Each entry: **total over the 4 mice (smallest single mouse)**.

| Cell type | 0–10 µm | 10–20 | 20–30 | 30–40 | 40–50 | >50 (far) |
|---|---|---|---|---|---|---|
| Micro | **593 (18)** | 262 (48) | 138 (16) | 139 (9) | 130 (17) | 1,320 (281) |
| Astro | 48 (4) | **143 (23)** | 179 (27) | 224 (35) | 214 (43) | 2,727 (622) |
| Oligo | 87 (10) | 242 (36) | 344 (49) | 367 (53) | 442 (71) | 4,441 (989) |
| CTX-Ex (cortex neurons) | 180 (7) | 530 (88) | 659 (129) | 721 (140) | 786 (183) | 5,891 (1,105) |
| OPC, Inh, Endo, SMC | 20–36 | 43–110 | 43–135 | | | 505–1,484 |
| CA1–3, DG (hippocampus neurons) | ≤ 29, some mice 0 | | | | | |

- Microglia pile up at the plaque; astrocytes avoid the plaque itself and sit one ring out.
- Hippocampus neurons are never near plaques in some mice, so they can't be tested.

### 4.2 Niche genes: which genes change near plaques, inside one cell type

**How it works, with microglia at 0–10 µm as the example:**
1. **Within each mouse**, add up the counts of all its microglia in the 0–10 µm ring → one
   "near" profile. Add up its microglia far away (>50 µm) → one "far" profile. This adding-up
   is called **pseudobulk**.
2. Compare near vs far **in that mouse**: the fold change per gene.
3. Do this in each of the 4 diseased mice, so at most 4 comparisons. A mouse with fewer than
   10 cells in a group is skipped, and a test needs at least 3 mice.
4. A gene is a **niche gene** if:
   - it changes at least 1.4-fold on average;
   - it goes the same direction in every mouse;
   - it has at least 20 counts;
   - a second, per-cell test agrees. That test asks whether near cells generally have higher
     values than far cells, treating each cell as one sample. Because about 2,700 genes are
     tested, we keep genes at FDR < 0.05: of the genes called changed, at most about 5% are
     expected to be false alarms. On its own this test overstates confidence, because cells
     of one mouse are not independent, so it is only an extra filter.

**Why within each mouse:** the batch effect (section 4.4) shifts all cells of a mouse,
near and far alike. Comparing near vs far *inside* a mouse cancels it. Then "all 4 mice
agree" shows the result is not one mouse's quirk. That's better than testing in one mouse
only, where a near ring has as few as 18 cells.

**Where the method comes from:** adding up counts per sample (pseudobulk) is the standard
advice for single-cell data with several samples, because testing single cells gives many
false hits (Squair et al. 2021, *Nat Commun*; from memory, not re-checked). The exact
thresholds are our own simple choice. A standard alternative is DESeq2 on the same pseudobulk
profiles, with mouse as a paired factor; with 4 mice it should give similar genes.

**The numbers behind it** (`spatial/zeng_niche_examples.py`):

Cells added up per mouse. The "% cortex" columns show where those cells are (see the warning below):

| Mouse | Microglia near (0–10 µm) | Microglia far (>50) | % cortex, near / far | Astrocytes near (10–30) | Astrocytes far | % cortex, near / far |
|---|---|---|---|---|---|---|
| 13 months, rep 1 | 310 | 364 | 51 / 24 | 134 | 728 | 34 / 20 |
| 13 months, rep 2 | 188 | 370 | 52 / 29 | 78 | 735 | 26 / 24 |
| 8 months, rep 1 | 18 | 305 | 100 / 50 | 56 | 622 | 77 / 35 |
| 8 months, rep 2 | 77 | 281 | 83 / 51 | 54 | 642 | 65 / 45 |

One gene, step by step: **Cst7 in microglia**. CPM = counts per million, i.e. the gene's share
of all counts in that profile.

| Mouse | Cst7 counts, near / far (added up) | CPM near / far | log2 fold change | % of cells with ≥ 1 count, near / far |
|---|---|---|---|---|
| 13 months, rep 1 | 692 / 173 | 13,217 / 2,790 | +2.24 | 76 / 20 |
| 13 months, rep 2 | 307 / 106 | 16,389 / 2,748 | +2.58 | 65 / 17 |
| 8 months, rep 1 | 31 / 95 | 10,847 / 2,499 | +2.12 | 56 / 18 |
| 8 months, rep 2 | 90 / 92 | 8,959 / 2,469 | +1.86 | 53 / 19 |

So Cst7 is about 4 times higher near plaques (log2 fold change about 2) in **every** mouse.
For the opposite direction, P2ry12 is about 3 times lower in every mouse (−1.3 to −2.2).
Gfap in astrocytes is about 2 times higher in every mouse (+0.9 to +1.3). All numbers:
`niche_examples/gene_numbers.csv`.

![log2 fold change per mouse](../results/spatial_metacells/zeng2023_starmap_ad/niche_examples/fig_lfc_per_mouse.png)

*Each dot is one mouse; the black bar is the mean. A gene counts only if all dots are on the
same side of 0.*

![counts per cell](../results/spatial_metacells/zeng2023_starmap_ad/niche_examples/fig_counts_per_cell.png)

*Single cells carry only 0–4 counts of a gene. Near-plaque microglia are far more often
Cst7-positive (70% vs 19%), but many near cells still show 0. That's why one cell is a weak
signal, and why we add cells up.*

**What about a single-cell test inside each mouse, keeping genes found in every mouse?**
We tried it: a Wilcoxon test per mouse (near vs far cells, FDR < 0.05, ≥ 1.4-fold).

| | Microglia 0–10 µm | Astrocytes 10–30 µm |
|---|---|---|
| Genes found per mouse | 54, 35, 50, 9 | 15, 16, 15, 12 |
| Found in every mouse | **1** | **1** |
| Found in all but one mouse | 7 | 1 |
| Our test | 78 | 12 |

It's not a standard method, for three reasons:
- **The weakest mouse decides.** A gene must pass in the mouse with only 18 or 77 near cells,
  where almost nothing can pass. So the overlap is tiny (1 gene).
- **Each mouse's test still treats cells as independent.** Things shared by the near cells of
  one mouse, like sitting in the same brain area, show up as "significant". Example: the mouse
  with 18 near microglia (all in cortex) gives 50 genes, more than mice with 10 times more cells.
- **There's no combined effect size or error rate** for "found in all mice".

The standard way to use several mice is the pseudobulk one: one profile per mouse and group,
then a test with mouse as the replicate (Squair 2021; Crowell 2020). That's what our test does,
in a simple form.

**Preprocessing: ours vs the standard pseudobulk pipeline:**

| Step | Standard | Ours |
|---|---|---|
| Remove bad cells (QC) | yes | done by the authors before release (cells outside 3 MAD of counts removed) |
| Add up **raw** counts per mouse and group | yes | ✓ |
| Drop groups with too few cells | yes | ✓ (< 10 cells) |
| Drop rarely seen genes | yes (e.g. edgeR `filterByExpr`) | ✓ similar (≥ 20 counts) |
| Correct for profile size | DESeq2 size factors or edgeR TMM | CPM (divide by total counts): simpler |
| Statistical test | negative-binomial model, `~ mouse + niche`, FDR | fold change + all mice agree + per-cell test: **not standard** |
| Other differences between near and far cells | add them to the model, e.g. `~ mouse + region + niche` | **missing; see the region warning below** |

So the preprocessing is close to standard. The test is a simple stand-in, and the model is
missing the brain region. **Fix:** run DESeq2 with `~ mouse + region + niche`.

**Warning: near cells sit more often in the cortex.** Near-plaque microglia are 51–100% in
cortex, far ones only 24–51%. So part of "near vs far" is "cortex vs hippocampus". Check: the
same test using **cortex cells only**:
- **Microglia, 0–10 µm:** 29 genes instead of 78, and 26 of the 29 were in the 78. The core
  attack genes all survive with the same direction in 4 of 4 mice: Cst7 (+1.6), Gpnmb (+2.3),
  Apoe (+1.3), Trem2 (+1.1), Cd9, Ctsb, P2ry12 (−1.4). Many of the lost genes are known
  markers of brain areas or of neurons (Bcl11b, Dlx1as, Isl1, Hpca, Car8, Nnat). So they were
  region or spillover effects, not plaque effects.
- **Astrocytes, 10–30 µm:** only Vim and Gfap survive, out of 12. That's partly fewer cells
  (59–79 near astrocytes in cortex).
- Results: `niche_genes_cortex/`. **Take-away:** trust the core genes. The full 78-gene list
  is inflated by brain region.

**Two levels of cell type:**
- **Top level** (all microglia): "does the plaque change microglia?" Partly this just means
  "more Micro3 near plaques", and the authors' clustering already found Micro3.
- **Sub level** (only Micro1 cells, near vs far): Micro1 is one cluster, so the clustering
  treated all Micro1 cells as the same. A gene that differs between near and far *inside*
  Micro1 is a niche program that clustering **did not separate**. That is your idea, so these
  are the most important hits.

**Results:**

| Cell type, ring | Niche genes | Main genes (↑ up near plaque, ↓ down) |
|---|---|---|
| **Micro, 0–10** | 78 | ↑ Gpnmb, Spp1, Cst7, Tyrobp, Ccl3, Trem2, Apoe; ↓ P2ry12 (the "calm microglia" gene) |
| Micro, 10–20 | 29 | weaker version of the same |
| **Astro, 10–30** | 15 | ↑ Vim, Gfap, Gsn, Stat3, Mt1, Cd9 (reactive astrocytes) |
| Oligo, 10–30 | 28 | mixed; part looks like other cells' RNA (see 4.5) |
| **Inside Micro1** ("normal"), 0–10 | 7 | ↑ Cst7, Apoe, Ctsb, Cd9 (76 cells) |
| **Inside Micro2** ("normal"), 0–10 | 11 | ↑ Cst7, Ccl3, Trem2, Apoe, Clec7a, Cd63 (76 cells) |
| Inside Micro3 (DAM), 0–10 | 2 | ↑ Gpnmb, Apoe |
| Inside Astro1, Astro2, 20–30 | 2 each | ↑ Gfap |

- **False alarms are rare:** with rings shuffled within each mouse, the same test finds 11
  genes in total (0 in microglia), vs 264 on real rings (`niche_genes_shuffled/`).
- **Matches the paper:** we recover 10 of its 11 microglia genes and 2 of its 3 astrocyte
  genes. We find none of its 7 oligodendrocyte genes.
- **Key point:** "normal" microglia at a plaque already run part of the attack program, yet
  clustering grouped them with normal microglia. Step 4 will show whether expression alone
  can tell them apart.

### 4.3 How niche genes are found: ours, the paper's, and standard methods

Goal of all three: find genes that change in **one cell type** near plaques vs far away.

**Side by side**, for microglia near plaques:

| Step | Ours (4.2) | Paper (their code) |
|---|---|---|
| 1. Cells | Microglia at 0–10 µm vs microglia at >50 µm | Microglia, split into 5 rings: 0–10, 10–20, 20–30, 30–40, >40 µm |
| 2. Where to look | We choose the ring | For each gene, the ring where its average is highest |
| 3. Unit compared | **Mice**: per mouse, add up the counts of its near cells and of its far cells (pseudobulk) | **Cells**: all cells of the 4 mice pooled, each cell counts once |
| 4. Test | Fold change per mouse; must go the same way in every mouse; a per-cell test must agree | Wilcoxon test: cells in the peak ring vs all other cells of that type |
| 5. Cutoff | ≥ 1.4-fold, all mice agree, FDR < 0.05, ≥ 20 counts | P < 0.05, no correction for testing ~2,700 genes |
| Result for microglia | 78 genes; shuffled distances give 0 | 526 genes; shuffled distances give 556 |
| Result, all cell types | 264 genes; shuffled give 11 (about 4% false alarms) | 1,469 genes; shuffled give 1,360 |

Why the paper's version gives false alarms: step 2 picks each gene's highest ring first,
then step 4 tests whether that ring is high. Some ring is always high by chance. With no
correction (step 5), hundreds of genes pass. Their figures only show a stricter subset
(P < 0.01, genes common in other cell types removed), and that subset is mostly real.
Their main list (all cells pooled, not one cell type) uses a stricter version and is real.

**Standard methods for this task** (from a web search, 2026-11-29):

| Method | What it does | Fit for us |
|---|---|---|
| **Pseudobulk + DESeq2 / edgeR / limma** ([Squair 2021](https://www.nature.com/articles/s41467-021-25960-2); [Crowell 2020, muscat](https://doi.org/10.1038/s41467-020-19894-4)) | Add up counts per sample and group, then run a standard bulk RNA test with samples as replicates. The accepted best practice for comparing groups with several samples; per-cell tests like Wilcoxon give many false hits | **Closest to ours.** Our test is a simple version of it. Running DESeq2 on our pseudobulk profiles would make it standard |
| **C-SIDE** ([Cable 2022, *Nat Methods*](https://pmc.ncbi.nlm.nih.gov/articles/PMC10463137/)) | Cell-type-specific change along a covariate, such as distance to a landmark. Also corrects for RNA from other cell types mixed in. Its paper includes an Alzheimer's hippocampus dataset | **Very good fit:** it handles our spillover problem (4.5). An R package (spacexr) |
| **niche-DE** ([Genome Biology 2024](https://link.springer.com/article/10.1186/s13059-023-03159-6)) | Genes in a cell type that change with *which cell types surround it* (neighbour mix), not with a landmark | Less direct: our niche is distance to a plaque, not a neighbour mix |
| Spatially variable genes (SpatialDE, SPARK) | Genes with any spatial pattern across the tissue | Not for us: not specific to one cell type |

**Plan:** keep our test, add DESeq2 on the same pseudobulk profiles as the standard version,
and consider C-SIDE as the spillover-aware check.

### 4.3b Re-running the paper's own method

We re-ran the paper's gene test from the authors' code (github.com/wanglab-broad/mAD-analysis,
commit 4948a99). The Methods text alone was not enough: the code does several steps
differently. To count false alarms, we ran it again with distances shuffled among cells of
the same mouse; every gene found then is a false alarm.

| Their list | Paper | We get | False alarms |
|---|---|---|---|
| All cells, 13 months | 76 | 68 | 5 |
| All cells, 8 months | 49 | 24 | 0 |
| Microglia, genes in their figures | — | 38 | 7 |
| Each cell type, full list | — | 430–530 | 390–560 |

**Why 8 months only half-reproduces** (24 vs 49 genes). We tested the likely causes:

| Possible cause | Test | Effect on the 8-month count |
|---|---|---|
| K-means randomness | 5 different seeds | 23–24: no |
| Which gene groups count (peak up to 30 or 40 µm) | allow 40 µm | 25: no |
| **How rings are drawn** | shift every distance by −5 … +5 µm | **21–34: yes, large** |

So the gap most likely comes from ring drawing. They grow each plaque's real outline from
the image; we treat each plaque as a circle. 8-month mice have few cells near plaques, so
borderline genes flip easily; 13 months stays at 62–71. To remove this we would need the
plaque images (14.8 GB, not downloaded). A gene-by-gene comparison would also need their
Supplementary Table 4 (on the journal site), which we don't have yet.

- Their main list **reproduces** at 13 months. It mostly says "more microglia near plaques", which is a
  change in cell mix, not inside a cell type.
- Their full per-cell-type lists are **mostly noise**: shuffled distances give as many genes.
- Both methods agree on the core genes. **We use our test (4.2) as ground truth.**

### 4.4 Batch effect between mice

**Question:** do cells of one type group by mouse instead of mixing?

**How:** take the 2 replicate mice of one age and group, e.g. the two 13-month diseased mice.
They are biologically alike but were processed in different lab batches. For each cell, find
its 30 most similar cells of the same type in the two mice, by genes only (PCA). Count what
share come from its own mouse, and compare with perfect mixing.
**Batch score:** 0 = perfectly mixed; 1 = every similar cell is from its own mouse.

| Cell type | 13-month disease | 13-month control | 8-month disease | 8-month control |
|---|---|---|---|---|
| Micro | 0.72 | 0.43 | 0.30 | 0.68 |
| Astro | 0.83 | 0.58 | 0.35 | 0.73 |
| Oligo | 0.88 | 0.58 | 0.36 | 0.75 |
| CTX-Ex | 0.92 | 0.67 | 0.73 | 0.89 |
| CA1 | 0.98 | 0.87 | 0.86 | 0.98 |

Median over all cell types and pairs: **0.72**. With mouse labels shuffled: 0.00, so the
score itself works.

- **Yes, there is a strong batch effect.** Cells of the same type mostly sit next to cells of
  their own mouse. A standard metacell or clustering method would partly split cells by mouse.
- Good for scProto: this is a dataset where batch removal matters, unlike NSCLC.
- **Limit:** twins differ by batch *and* by individual mouse *and* by where the slice was cut.
  These can't be separated here. Neurons score highest, perhaps partly because slices cut the
  hippocampus at slightly different places.
- Our niche-gene test (4.2) is not affected: it compares near vs far within each mouse.

### 4.5 Warnings

- **Other cells' RNA ("spillover"):** some RNA from a neighbouring cell's thin arms lands on
  a cell. Our check for this is too weak (it kept 263 of 264 genes). Until it's fixed, distrust
  a hit that is another type's marker:
  - Gfap or Vim in non-astrocytes;
  - C1qa, Cst7, Cd68 in non-microglia;
  - Snap25, Atp1a3 in glia.
  Genes in their own cell type, like microglia genes in microglia, are fine.
- **"Far" isn't "healthy":** far-away microglia in diseased mice are already more activated
  than in control mice. Possible reasons: plaques above or below the slice are invisible, and
  the whole diseased brain is inflamed. So near vs far *underestimates* the effect.
- **Brain region:** near cells are more often in cortex than far cells. Region-matched
  testing keeps the core genes but shrinks the lists (4.2). Fix with `~ mouse + region + niche`.
- **4 diseased mice** is little. "Same direction in all mice" is the strongest evidence possible.

### 4.6 Step 4: can PCA separate near from far cells?

**How** (`spatial/zeng_pca_check.py`): PCA made exactly as the SEACells baseline makes it
(all cells, all genes, 50 PCs). Inside one mouse and one cell type, for each near cell, take
its 15 most similar cells. **Enrichment** = share of those that are also near, divided by the
share expected by chance. 1 = PCA mixes near and far; above about 3 = PCA separates them.
Noise level: the same with near/far labels shuffled.

| Group (near vs far >50 µm) | Near cells (4 mice) | Enrichment in PCA | Noise level (shuffled, 95%) | Niche-score AUC |
|---|---|---|---|---|
| Micro 0–10 | 593 | **1.38** | 1.12 | 0.88 |
| Micro1 0–10 ("normal") | 81 | **1.24** | 1.43 | 0.73 |
| Micro2 0–10 ("normal") | 76 | **1.58** | 1.25 | 0.82 |
| Micro3 0–10 (DAM) | 434 | 1.00 | 1.08 | 0.64 |
| Astro 10–30 | 322 | **1.15** | 1.25 | 0.72 |

**Niche-score AUC:** one score per cell, the mean of its up niche genes minus the mean of its
down niche genes. AUC is the chance that a random near cell scores higher than a random far
cell: 0.5 = no difference, 1 = perfect. It is optimistic, because the genes were picked with
these same labels.

What this says:
- **PCA mostly mixes near and far cells.** Enrichment is 1.0–1.6 everywhere. Micro1 and
  astrocytes are within noise; all microglia and Micro2 are only slightly above it.
- **But the niche signal is there in single cells** when you look at the right few genes
  (AUC 0.72–0.88). It is just drowned out in PCA by the big cell-type and noise directions.
  This is exactly the task's claim: a small niche program on top of a large shared program.
- **So a gap likely exists:** SEACells builds metacells from these PCA neighbours, so it should
  mix near and far cells. That must be confirmed by running it (section 5).
- **Where near "normal" microglia sit:** among their PCA neighbours, 55–62% are Micro3
  (attack-mode), vs 39–42% for far Micro2 cells. Near Micro1: 45–48% vs 37–39%. So they lean
  towards attack-mode cells but still sit mostly among normal ones. They are partly, not
  fully, hidden.
- Using only the niche genes as the space (not shown) did not help (1.0–1.5). Likely cause:
  on cells this sparse, a few rare genes dominate the distances. The AUC is the fairer check.

Files: `pca_check/enrichment_by_mouse.csv` (each mouse), `enrichment_summary.csv`,
`micro12_neighbours_micro3.csv`.

### 4.7 SEACells: do its metacells keep near and far cells apart?

**Short answer: no.** SEACells puts near-plaque cells into the same metacells as far-away
cells of the same type. So a metacell's average blends both, and the niche genes get diluted.

**How** (`spatial/zeng_seacells.py`, 12 min): SEACells run separately in each diseased mouse,
with the repo's baseline settings. About 75 cells per metacell, so 109–138 metacells per
mouse. Then, for each group, we count only near and far cells of that type:
- **Enrichment:** for a near cell, what share of the other cells of its type *in its
  metacell* are also near, divided by chance. Same scale as the PCA check (4.6).
  1 = fully mixed. **Best possible** = the value if every metacell were all-near or all-far.
- **Near cells in a near-majority metacell:** share of near cells whose metacell is mostly
  near cells of their type. High = they are kept together.

| Group (near vs far) | Near cells | Enrichment | Best possible | Near cells in a near-majority metacell |
|---|---|---|---|---|
| Astro 10–30 µm | 322 | **1.25** | 9.6 | **3%** |
| Micro1 0–10 µm ("normal") | 81 | **1.44** | 11.6 | 17% |
| Micro2 0–10 µm ("normal") | 76 | **1.20** | 4.2 | 26% |
| Micro 0–10 µm (all microglia) | 593 | 1.24 | 3.3 | 55%* |
| Micro3 0–10 µm (DAM) | 434 | 1.00 | 1.6 | 85%* |

\* Not a sign of good grouping: in the 13-month mice, near cells make up about half of all
microglia, and most of Micro3. Then almost any metacell is "near-majority" by chance (the
best possible is only 1.6–3.3).

Reading it, cell by cell:
- **Astrocytes:** 97% of near-plaque astrocytes sit in metacells dominated by far astrocytes.
  Their reactive program (Gfap, Vim, Stat3) is averaged with normal astrocytes.
- **"Normal" microglia at plaques (Micro1/2):** mostly placed with far Micro1/2. Their
  attack genes (Cst7, Trem2, Apoe) are diluted.
- **Cell type is kept fairly well:** on average, 77–84% of a metacell's cells are one cell type.
- Same picture as PCA (4.6): enrichment 1.0–1.4 for SEACells vs 1.0–1.6 for PCA neighbours.
  That's expected: SEACells is built on those PCA neighbours.

**This is the gap the task needs:** the niche genes exist (4.2), and standard metacells mix
the cells that carry them. It's the case for astrocytes and for "normal" microglia at plaques.

Files: `seacells/niche_mixing_by_mouse.csv`, `seacells/niche_mixing_summary.csv`; metacell of
every cell in `runs/spatial_metacells/zeng2023_starmap_ad/seacells/assignments.csv` (not in git).

## 5. Next

1. **Niche-gene recovery from metacells:** average each SEACells metacell, then check how
   much of each niche gene's near-vs-far difference survives (vs single-cell pseudobulk, 4.2).
   This turns "mixed" into "how much signal is lost".
2. **Leiden on scVI**, the second baseline, scored the same way.
3. **scProto** with the spatial (BANKSY) graph vs its expression-only graph, scored the same way.
4. Open: a better spillover check (4.5); DESeq2 as a standard cross-check of 4.2.

## 6. Reference

- **Paper:** Zeng H. et al. 2023, *Nature Neuroscience* 26:430–446, doi:10.1038/s41593-022-01251-x
  (free: PMC11332722). **Data:** Zenodo 10.5281/zenodo.7332091. **Authors' code:**
  github.com/wanglab-broad/mAD-analysis.
- **Data facts:** 72,165 cells × 2,766 genes, raw integer counts; 8,034–10,372 cells per mouse.
  Plaques: 88, 99, 136 and 192 in the 4 diseased mice. 0.3167 µm per coordinate unit.
  Distance = cell center to plaque center minus plaque radius; the paper instead grows the
  plaque outline, so rings differ slightly. Raw CSVs have a second header row (`TYPE`).
- **Code → results** (all under `results/spatial_metacells/zeng2023_starmap_ad/`):

| Script (`spatial/`) | What | Output folder |
|---|---|---|
| `../datasets/scripts/convert_zeng.py` | CSV → `.h5ad`, plaque distance and ring | `datasets/processed/zeng2023_starmap_ad/` |
| `zeng_niche_genes.py` (+ `--shuffle`, `--region Cortex`) | 4.1 counts, 4.2 niche genes | `niche_genes/`, `niche_genes_shuffled/`, `niche_genes_cortex/` |
| `zeng_niche_examples.py` | 4.2 numbers, plots, per-mouse single-cell test | `niche_examples/` |
| `zeng_paper_code_sdeg.py` (+ `--shuffle`) | 4.3 authors' method | `paper_code_sdeg/`, `paper_code_sdeg_shuffled/` |
| `zeng_batch_check.py` | 4.4 batch effect | `batch_check/` |
| `zeng_pca_check.py` | 4.6 PCA check | `pca_check/` |
| `zeng_seacells.py` | 4.7 SEACells per mouse + scores | `seacells/` |
| `zeng_paper_sdeg.py`, `zeng_compare_tests.py` | earlier attempt from the Methods text only; superseded | `paper_sdeg/`, `paper_sdeg_shuffled/` |

Each output folder has a `summary.json` with the exact command, commit and package versions.

- **Environment** (Windows laptop, 2026-11-29): Python 3.13.11, anndata 0.13.2, pandas 3.0.5,
  numpy 2.4.6, scipy 1.18.0, scikit-learn 1.9.0, scanpy 1.12.4 (batch check, PCA, SEACells).
SEACells version: see `seacells/summary.json`.
