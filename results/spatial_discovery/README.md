# Spatial discovery track: what we have so far (2026-11-28)

Handwritten notes on the generated files in this folder. Plan: `docs/roadmap.md`. Commands:
`docs/runbook.md`, sections 6 and 7. Everything here was run on the Mac Studio in the conda env
`scproto-spatial`; each folder's `run.json` holds the exact command, commit and package versions.

No scProto run is involved yet. This is the ground truth and the baseline picture that scProto
will be scored against.

## 1. Single-cell ground truth: which cell types change by niche

Script: `discovery/niche_ground_truth.py`. Within each patient, cells of one type inside a niche
are compared with the same type elsewhere; differences are tested across patients.

| Dataset | Niche label | Rule | Pairs testable | Pairs with a change |
|---|---|---|---|---|
| Vannan lung fibrosis | pathologist H&E regions | across 35 patients | 162 | 38 |
| Vannan lung fibrosis | paper's cell-composition niches (CNiche) | across patients | 286 | 110 |
| Vannan lung fibrosis | paper's transcript niches (TNiche) | across patients | 181 | 161 |
| Pentimalli NSCLC | paper's 3D niches | every one of 4 sections | 119 | 46 |
| Pentimalli NSCLC | paper's EMT niche | every one of 4 sections | 24 | 12 |
| Cadinu colitis | neighbourhoods, broad cell types | across 15 mice | 93 | 66 |
| Cadinu colitis | neighbourhoods, fine cell types | across 15 mice | 333 | 68 |
| Zeng Alzheimer's model | plaque distance rings | every one of 4 mice | 33 | 1 |
| Zeng Alzheimer's model | plaque distance rings | combined over 4 mice, effect floor 0.1 | 33 | 13 |

What to take from it:

- **Niche-dependent expression within a labelled cell type is common** in all four datasets.
- **The niche label matters more than the method.** On Vannan the transcript-based niches give
  161 of 181 pairs, and many are neighbours' transcripts (collagen "up" in B and T cells in the
  fibrotic niche). Pathologist regions give 38 of 162. Use pathologist regions as the label.
- **The spillover flag is weak.** It catches a gene that is mainly another type's marker and
  moves with that type's abundance. It misses collagen in T cells in the transcript niches, and
  Gfap "up" in endothelial cells near plaques, which the Zeng paper itself calls spillover. It
  also removes real induced genes (POSTN and CTHRC1 in alveolar fibroblasts in fibroblastic
  foci are flagged). A per-cell neighbour-based test is needed before any claim.
- **With broad labels, "change" is often composition.** Colitis `Immune` cells in follicles show
  B-cell genes up because follicles hold B cells. Only fine labels, or checks of the kind in
  section 4, separate a state from a mix of subtypes.
- **Sparse data needs pooling.** Zeng has a median of 175 counts per cell and 4 diseased mice;
  no single mouse passes alone. Combined over mice, the known near-plaque states appear. This
  is the setting where averaging cells should help most.

## 2. Check against what the papers reported

Lists of published findings: `discovery/controls/` (written from the paper texts only, by
agents that were not shown these results).

| Paper claim | Reported genes found by the screen (same direction) | Wrong direction |
|---|---|---|
| Zeng: microglia within 10 um of plaques | 6 of 10 (C1qa, Cd9, Apoe, Trem2, Cst7, Cd63) | 0 |
| Zeng: astrocytes at 10-20 um | 2 of 3 (Gfap, Vim) | 0 |
| Zeng: oligodendrocytes at 10-20 um | 0 of 7 | 0 |
| NSCLC: macrophages inside the EMT niche | 3 of 4 (SPP1, VIM up; HLA-DQB1 down) | 0 |
| NSCLC: fibroblasts inside the EMT niche | 5 of 17 (IGFBP5, FN1, JUN, JUNB up; PTGDS down) | 0 |
| NSCLC: tumor cells inside the EMT niche | 2 of 15 (NDRG1, JUNB) | 0 |
| NSCLC: tumor cells, desmoplastic stroma vs core | 2 of 19 (KRT19 up; MALAT1 down) | 0 |
| Colitis: venous endothelium in MU8 | not testable (MU8 has cells in only 4 mice) | |
| Colitis: Lyve1+ macrophages, SM2 vs SM1 | 0 of 2 | 0 |

The screen is conservative: it never contradicts a paper, and it recovers a third to a half of
the genes for immune and stromal states, fewer for tumor cells. Reasons it finds fewer genes
than the papers: the papers test cell against cell (every cell counts as a replicate), compare
two niches directly where we compare one niche with all others, and read many genes off volcano
plots; our effect floor is 0.25 log units.

**Vannan is different:** the paper names genes almost only for states it gave their own
cell-type label, and reports nearly no within-label differences by region in the main text.
So most of the 38 pathologist-region pairs are not in the paper. The ranked list is
`vannan2025_xenium/candidates_ranked_before_literature.csv` (24 pairs with at least 2 genes);
the literature assessment, done after the ranking was committed, is
`vannan2025_xenium/candidates_literature.md`.

## 3. Do expression-only groups mix niches? (first look at Gate 1)

Script: `discovery/niche_mixing_check.py`, one sample at a time. Cells are grouped into about
n/75 groups by Leiden. "Lift" = how much more often same-type cells from the same niche share a
group than chance (1 = the grouping ignores the niche). Median over (cell type, niche) pairs:

| Sample | Grouping | Lift, pairs that change | Lift, pairs that do not | Cell-type purity |
|---|---|---|---|---|
| NSCLC section 28 | expression PCA | 1.77 | 1.28 | 0.82 |
| | BANKSY lambda 0.2 | 3.65 | 1.79 | 0.88 |
| | BANKSY lambda 0.8 | 7.96 | 3.41 | 0.58 |
| | BANKSY 0.2, coordinates shuffled within cell type | 1.54 | 1.12 | 0.91 |
| | BANKSY 0.8, coordinates shuffled within cell type | 1.01 | 1.00 | 0.68 |
| Vannan VUILD106MA | expression PCA | 1.83 | 1.04 | 0.68 |
| | BANKSY lambda 0.2 | 3.38 | 1.11 | 0.76 |
| | BANKSY lambda 0.8 | 12.17 | 1.30 | 0.38 |
| | BANKSY 0.2, shuffled | 1.64 | 1.02 | 0.79 |
| | BANKSY 0.8, shuffled | 0.99 | 1.00 | 0.44 |
| Vannan VUILD110LA | expression PCA | 1.90 | 1.44 | 0.67 |
| | BANKSY lambda 0.2 | 4.04 | 1.91 | 0.73 |
| | BANKSY lambda 0.8 | 4.99 | 3.35 | 0.37 |
| | BANKSY 0.2, shuffled | 1.84 | 1.30 | 0.76 |
| | BANKSY 0.8, shuffled | 1.03 | 1.01 | 0.44 |

Reading:

- **Expression-only groups are not blind to the niche.** Where single cells show a change, the
  lift is about 1.8 to 1.9, against 1.0 to 1.4 where they do not. So "expression-only methods
  put all cells of a type together" is too strong a claim. The honest version: they separate
  niche states partly.
- **There is headroom.** BANKSY at lambda 0.2 doubles the lift on the pairs that change and
  does not lose cell-type purity. At lambda 0.8 purity collapses (0.37 to 0.58): groups become
  patches of tissue, not cell states.
- **Almost all of BANKSY's gain is position, not expression.** With coordinates shuffled among
  cells of one type, lambda 0.2 falls back to the expression-PCA level and lambda 0.8 to 1.0.
  That is expected, since BANKSY uses position directly. For scProto the question is whether a
  model that assigns cells from expression alone can keep part of this gain; the shuffled rows
  are the floor and the unshuffled BANKSY rows the ceiling.

On the sparse Alzheimer's-model data the picture is sharper. For microglia within 10 um of a
plaque (the paper's main disease state), in the two 13-month diseased mice:

| Grouping | Lift, mouse 1 (310 cells) | Lift, mouse 2 (188 cells) | Cell-type purity |
|---|---|---|---|
| expression PCA | 1.46 | 1.17 | 0.87 / 0.83 |
| BANKSY lambda 0.2 | 1.63 | 1.73 | 0.93 / 0.92 |
| BANKSY lambda 0.8 | 1.51 | 1.61 | 0.61 / 0.61 |
| BANKSY 0.2, coordinates shuffled | 1.40 | 1.55 | 0.95 / 0.94 |
| BANKSY 0.8, coordinates shuffled | 0.95 | 1.03 | 0.61 / 0.60 |

Expression-only groups barely separate near-plaque microglia from the rest (1.2 to 1.5), even
though this is a published state with known marker genes. With 175 counts per cell the state is
hard to see cell by cell. The shuffled lambda-0.2 row being as high as the unshuffled one in
mouse 2 says these numbers are noisy at this sample size; treat differences under about 0.3 as
nothing. Folders: `zeng2023_starmap_ad/niche_mixing_13months-disease-replicate_{1,2}/`.

Limits of this check: one sample each; Leiden groups of 75 cells are a stand-in, not SEACells
or MetaQ; few pairs per sample have at least 50 cells; the "pairs that change" come from the
conservative screen in section 1.

## 4. Per-cell spillover check

Script: `discovery/spillover_check.py`. Each gene hit is re-tested comparing in-niche and
out-of-niche cells that have the same level of that gene in their neighbouring cells of other
types. A hit survives if it keeps its sign and at least half its size. Output:
`genes_spillover_checked.csv` next to each `genes.csv`.

| Dataset, niche label | Hits checked | Survive | Do not survive |
|---|---|---|---|
| Vannan, pathologist regions | 146 | 128 | 18 |
| NSCLC, 3D niches | 129 | 114 | 15 |
| NSCLC, EMT niche | 36 | 36 | 0 |
| Zeng, plaque rings (combined rule) | 51 | 49 | 2 |
| Colitis, fine cell types | 215 | 190 | 25 |

It behaves as it should on known cases: Gfap "up" in endothelial cells 10-20 um from plaques
does not survive (the Zeng paper calls Gfap in non-astrocytes spillover), while the microglia
genes near plaques keep 95-100% of their size. On Vannan it separates the parts of a candidate:

- CD8 T cells in small airways: ITGAE up, GZMK and KLRG1 down keep 95-100% (a real state);
  the epithelial genes that rise with them (WFDC2, SCGB1A1) keep 14-52%.
- NK/NKT in mixed inflammation: the cytotoxic genes going down keep about 100%; IL7R and
  HLA-DRA going up do not survive.
- CD4 T cells in mixed inflammation: CXCL13 keeps 17%. Not a candidate.
- Venous endothelium: POSTN and ACKR1 in fibrosis, COL15A1 and PLVAP in small airways keep 88-99%.
- Fibroblasts in fibroblastic foci: CTHRC1 keeps 70-89%; POSTN and the collagens about half.

Per ranked Vannan candidate: `vannan2025_xenium/candidates_spillover_checked.csv`.
Limit: a hit that does not survive may still be real, since a cell can respond to the very
neighbours it borrows transcripts from. And surviving does not rule out the label-granularity
explanation (a different mix of subtypes under one label).

## 5. Vannan candidates: where they stand

24 (cell type, region) pairs were ranked from the screen and committed
(`candidates_ranked_before_literature.csv`), then checked for spillover
(`candidates_spillover_checked.csv`) and against the literature (`candidates_literature.md`,
by an agent with web search; citations carry DOI/PMID, unverified items are marked there).

Literature verdict on the 24: 14 look like label granularity (the label merges subtypes whose
mix differs by region, e.g. smooth muscle vs pericytes under `SMCs/Pericytes`), 6 are known
niche-dependent states, 3 spillover or technical, 1 plausibly new.

Known states recovered (these work as positive controls from other papers, since the Vannan
main text does not report them as within-label differences):
- CD8 T cells in small airways: ITGAE (CD103) up, GZMK and KLRG1 down: tissue-resident memory
  cells at the airway epithelium. Survives the spillover check at 95-100%.
- Fibroblasts in fibroblastic foci: CTHRC1, POSTN, collagens up.
- Venous endothelium in small airways: COL15A1 and PLVAP up (bronchial-type vessels).

Shortlist from the literature step (all still hypotheses):
1. Capillary cells in fibrosis: SPARCL1 up, IL7R down.
2. Venous endothelium in fibrosis: ACKR1 up.
3. Alveolar fibroblasts in mixed inflammation: SOD2 up, CCN2 and FN1 down.
4. Interstitial macrophages in small airways: MRC1, CCL18, FN1 down.
5. Activated fibrotic fibroblasts in minimally remodeled alveoli: WNT5A up (lowest confidence).

Two points where the checks disagree or add something:
- POSTN up in venous endothelium in fibrosis: the literature step calls it likely spillover;
  the per-cell check keeps 98% of it. Open.
- Capillary cells (a quick look, not a stored result): going from normal alveoli to minimally
  remodeled alveoli to fibrosis, capillary identity genes fall (IL7R, CA4, EPAS1) and
  venous or bronchial-vessel genes rise (SPARCL1, PLVAP, ACKR1, POSTN, COL15A1), in 13-16 of 16
  patients for the strongest genes. So candidate 1 is probably the known COL15A1+/PLVAP+
  "ectopic" endothelium of fibrotic lung showing up as a gradient inside the capillary label,
  or venous-like cells labelled as capillary. Interesting as a graded state, not new biology.

Nothing on the shortlist is a drug target in clinical development (per the literature step:
AXL and ACKR1 are preclinical; the CCN2 antibody pamrevlumab failed phase 3).

Honest summary: on this 343-gene panel the screen finds real, replicated, niche-dependent
states, but so far they are known biology or label granularity, not new subtypes. The larger
panels (Zeng 2,766 genes; whole-transcriptome datasets in tier 2) are the better place to look
for new markers.

## 6. Small effects: T-cell proximity in the aging brain (Sun 2025)

The paper reports that cells within about 20-27 um of a T cell differ from matched cells far
away (Stat1 and Bst2 up, interferon response). Control list: `discovery/controls/sun2025_merfish_aging.md`.

- With the default settings the screen misses it: nothing passes per cell type or pooled.
- A direct look shows why: the effect is real but tiny. Matched on mouse, subregion and cell
  type, cells within 25 um of a T cell have Stat1 +0.015, Bst2 +0.022, B2m +0.065, H2-K1 +0.082
  log units, in 15 to 19 of 20 mice.
- With the comparison matched on subregion and cell type (`--stratify`), all target cell types
  pooled (`--cell-type __all__`), an across-mouse test and an effect floor of 0.01, it is
  recovered: 52 genes within 30 um, led by H2-K1, B2m, C4b, Ifit1, H2-D1, Bst2, Ifi27, Ifngr1,
  Cd274 (PD-L1), Ifitm3 and Stat1. Folder: `sun2025_merfish_aging/T_cell_ring_all_cell_types_pooled/`.
- The genes going down near T cells (Slc1a2, Aldoc, Gpm6b, neuronal genes) are more likely
  dilution or location (T cells sit at vessels and borders) than a response. Not spillover-checked.
- "Near a neural stem cell" is mostly anatomy even after matching on subregion (neuroblast and
  stem-cell genes such as Dcx, Sox11, Thbs4 rise): the subventricular zone is finer than the
  subregion labels.

Lesson for the benchmark: effect size matters as much as the method. A positive control like
this one needs many animals and a matched design, and no grouping of 75 cells will show it.

## 7. Finding states without niche labels (the pipeline every method will go through)

Scripts: `make_groups.py` (reference groupings), `niche_ground_truth.py --niche-csv`,
`spillover_check.py --niche-csv`, `state_summary.py`. A candidate state is the cells of one
annotated type inside one group. Because groups made from expression differ in expression by
construction, a state is judged on evidence the grouping did not use: does it sit together in
the tissue (spatial lift), is it in several patients, is it enriched in a condition or a
labelled region.

**Zeng Alzheimer's model, about 400 cells per group** (`zeng2023_starmap_ad/states_{pca,banksy}_400/`):
- The known state comes out on its own. Expression groups: one microglia state, 8 times more
  frequent in diseased mice, twice as likely within 10 um of a plaque, genes C1qa, Ctsb, Apoe,
  Cd9, Trem2 (68% of its cells carry the paper's Micro3 label). BANKSY groups: the same state
  split into a cortex and a hippocampus part, 25 to 31 times enriched in disease.
- One further disease-enriched state: oligodendrocytes (208 cells, 2.6 times, 4.4 times more
  often within 10 um of a plaque) with microglial genes up (C1qa, Cst3, Ctss, Hexb) and Plp1
  down. Only 56% of that group is oligodendrocytes, so this is most likely oligodendrocytes
  overlapping plaque-associated microglia in the segmentation, not a new state.
- BANKSY groups also give neurons "near plaques" with no gene change: position without state.
- With only 4 diseased and 4 control mice the smallest possible p-value is 0.029.

**Vannan lung fibrosis, about 2,000 cells per group** (`vannan2025_xenium/states_pca_2000/`):
1,945 states; 473 pass basic filters (8 or more patients, no patient above 40%, the state is at
least half of its group, 2 or more surviving genes); 60 of those are at least 5 times enriched
in disease (p < 0.01 across 26 diseased and 9 control patients). Most are cells labelled
alveolar fibroblasts carrying the fibrotic program (POSTN, COL1A1, COL3A1 up, MEG3 and CCN2
shifted), i.e. the known activated state under a broader label; then venous endothelium
(ACKR1, POSTN, CCN2), AT2 cells in hyperplastic regions (ICAM1, CCN2, KRT8, KRT18 up, DMBT1
down: the known injured or transitional AT2 phenotype), and several states defined by
plasma-cell or myeloid transcripts (JCHAIN, XBP1, LYZ, HLA-DRA) that are spillover.
The spillover check passes 99% of the genes here: it cannot protect when the groups themselves
were formed on the spilled-over expression. Not yet assessed against the literature.

**Cadinu colitis, broad labels only, about 2,000 cells per group** (`cadinu2024_colitis/states_pca_2000/`):
given only the broad label `Fibroblast`, expression groups recover the paper's
inflammation-associated fibroblasts: 57 of 151 fibroblast states are dominated by an IAF fine
label (up to 86% IAF 2), 10 to over 1,000 times more frequent at day 9 than in healthy mice,
and concentrated in the neighbourhoods the paper names (ME3, MU8). This is expected, because
the paper defined these states by expression clustering; it shows the pipeline and its
condition and region columns work at 1.35M cells, not that anything new was found.

**Schott lymph node, whole transcriptome** (`schott2024_openst_hnscc/states_pca_2000/`):
first pass only, and not informative. The hits are antibody genes in tumor and T cells,
collagens in macrophages, and ribosomal or mitochondrial genes: spillover and sequencing depth.
Two reasons: Open-ST assigns diffusing transcripts to segmented cells, and with about 400 genes
per cell a difference of log1p means can only be large for highly expressed genes. A log
fold-change variant was tried and dropped (hundreds of noisy hits in small groups). This
dataset needs a count-based pseudobulk model and a much stricter spillover model before it
can be used for discovery.

## 8. Planted effect: the detection limit of a grouping (tier 0)

Script: `discovery/planted_effect.py`. NSCLC section 28: a gene program is added to the 10% of
fibroblasts (1,531 of 15,309) in one tissue patch, at a chosen log2 fold change, in 5 or 20
genes; then all cells are grouped as before. Mean over 3 seeds
(`pentimalli2025_nsclc3d/planted_effect_section_28/`):

| Genes | Grouping | lfc 0 | 0.25 | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|---|
| 5 | expression PCA, lift | 1.64 | 1.76 | 1.81 | 2.24 | 3.01 | 4.01 |
| 5 | BANKSY 0.2, lift | 2.22 | 2.27 | 2.25 | 2.38 | 2.54 | 2.78 |
| 20 | expression PCA, lift | 1.64 | 1.72 | 1.74 | 2.39 | 4.75 | 6.61 |
| 20 | BANKSY 0.2, lift | 2.22 | 2.23 | 2.25 | 2.37 | 2.81 | 5.20 |
| 20 | expression PCA, planted cells in their own groups | 2% | 1% | 2% | 13% | 46% | 70% |
| 20 | BANKSY 0.2, planted cells in their own groups | 5% | 4% | 8% | 5% | 18% | 58% |

Reading:
- **Below a two-fold change nothing is detected.** At lfc 0.25 and 0.5 no grouping moves from
  its lfc-0 baseline. Detection starts at lfc 1 and is only substantial at 1.5 to 2, even with
  20 genes. The baseline is not 1 because the patch is real tissue: its cells already differ
  a little (expression PCA 1.64) and BANKSY sees position (2.22).
- **Real niche effects are mostly below that limit.** In section 1 the changes found at
  single-cell level are 0.25 to 1 log units in a handful of genes; the T-cell effect is 0.01 to
  0.08. So groups of about 75 cells formed without guidance cannot be expected to isolate
  them. This is the gap in a form that can be measured, and the curve to beat.
- **BANKSY does not help with the planted program.** It starts higher (position) but responds
  less to the program than plain expression does: neighbour averaging dilutes a signal that
  only some cells carry.
- Seed spread is large (the lift at lfc 1.5 varies by 1 to 5 across the three patches), so a
  comparison of methods needs more seeds than 3.

The same test on two more samples gives the same picture:

| Sample, cell type, genes | Grouping | lfc 0 | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|
| Vannan VUILD106MA, alveolar fibroblasts, 20 genes, 5 seeds | expression PCA, lift | 1.23 | 1.45 | 2.52 | 4.92 | 7.73 |
| | expression PCA, in own groups | 2% | 1% | 17% | 52% | 83% |
| | BANKSY 0.2, lift | 1.82 | 1.87 | 2.01 | 2.33 | 2.94 |
| Zeng 13-month diseased mouse 1, cortical excitatory neurons, 20 genes, 10 seeds | expression PCA, lift | 1.43 | 1.45 | 1.54 | 1.75 | 2.74 |
| | expression PCA, in own groups | 1% | 1% | 2% | 4% | 21% |
| | BANKSY 0.2, lift | 4.07 | 4.07 | 4.19 | 4.51 | 6.00 |
| Zeng, same, 5 genes | expression PCA, lift | 1.43 | 1.42 | 1.44 | 1.46 | 1.50 |

On the sparse Zeng data (175 counts per cell) a 5-gene program is not detected at any strength
up to four-fold, and a 20-gene program only at four-fold. Folders:
`vannan2025_xenium/planted_effect_VUILD106MA/`, `zeng2023_starmap_ad/planted_effect_13months-disease-replicate_1/`.

For a method that must be trained on the planted data (scProto): `--write-planted <folder>`
saves each planted AnnData with `obs['planted']`; score its assignments with
`niche_mixing_check.py --niche planted --extra-groups`.

## 9. scProto v0 on NSCLC section 28: health test and first comparison

Run on the Mac Studio from the old trainer (branch `v0-spatial-health-test`, local worktree
`interpretable-prototype-v0`, not pushed; log in its `notebooks/s28nsc_local/RUN_LOG.md`).
Recipe: D63 (`d63_mse-rec`), unchanged from pbmc-immune except dataset, graph and re-measured
gradient norms; BANKSY lambda 0.8 graph (`bk08`), K = 800, 10 epochs, 58,423 cells, MPS,
about 77 minutes per seed. No library code was changed. Assignments and `health.json` per seed:
`runs/spatial_discovery/pentimalli2025_nsclc3d/scproto_v0_seed{31,32,33}/` (git-ignored).

**Health test (the roadmap's pass rule): passed on all three seeds.**

| Seed | Dead prototypes of 800 | Largest group | Median group size | Groups under 10 cells | Cell-type purity |
|---|---|---|---|---|---|
| 31 | 0 | 0.59% | 66 | 0 | 0.80 |
| 32 | 0 | 0.49% | 66 | 0 | 0.80 |
| 33 | 0 | 0.54% | 65 | 0 | 0.80 |

Rule: no group above 5% of cells, median at least 20, under 10% dead, seeds similar. The old
spatial runs (median size 2, one group with 18-31% of cells) were a different loss; the D63
recipe does not collapse on this dataset.

Two control graphs were trained the same way (`scproto_v0_arbf_seed{31,32}`, `scproto_v0_bk02_seed31`):
also no collapse (0 dead, largest group 0.5-0.6%, median 66-69).

Caveats from the run: the data file was cut from the public Zenodo object, not the copy used on
Modal (whose normalization is unknown); Leiden initialization found about 250 communities and
the library filled the other 550 prototypes with random cells; the groupings of two seeds agree
only moderately cell by cell (adjusted Rand index 0.20 to 0.21 with the BANKSY 0.8 graph, 0.34
with the expression graph), although their summary numbers are nearly identical. For scale,
Leiden at the same granularity with only its seed changed gives 0.46 to 0.48 on expression PCA
and 0.69 to 0.70 on the BANKSY 0.8 graph, so scProto's groupings are less stable than Leiden's,
and that needs looking into before any single grouping is interpreted cell by cell; the pretrained CVAE checkpoint is shared by the seeds.

**Niche separation, same measure as section 3** (median lift over cell type x niche pairs;
`pentimalli2025_nsclc3d/niche_mixing_section_28/`):

| Grouping | Uses position when assigning a cell | Lift, pairs that change | Lift, pairs that do not | Cell-type purity |
|---|---|---|---|---|
| expression PCA + Leiden | no | 1.77 | 1.28 | 0.82 |
| SEACells on expression PCA (1 run, 778 metacells, 9 h on one core) | no | 2.10 | 1.24 | 0.83 |
| scProto v0 at prototype initialization (3 seeds) | no | 1.66 to 1.72 | 1.21 to 1.24 | 0.80 |
| **scProto v0 after training, BANKSY 0.8 graph (3 seeds)** | no | **2.22 to 2.33** | 1.35 to 1.45 | 0.80 |
| scProto v0 after training, BANKSY 0.2 graph (bk02, 1 seed) | no | 2.06 | 1.28 | 0.86 |
| scProto v0 after training, expression-only graph (arbf, 2 seeds) | no | 1.86, 1.80 | 1.20, 1.26 | 0.84, 0.83 |
| scVIVA + Leiden (1 run) | no, but it is given the cell-type labels | 3.35 | 1.43 | 0.94 |
| scVIVA, coordinates shuffled | | 1.66 | 1.10 | 0.97 |
| BANKSY lambda 0.2 + Leiden | yes | 3.65 | 1.79 | 0.88 |
| BANKSY lambda 0.8 + Leiden | yes | 7.96 | 3.41 | 0.58 |
| SEACells on the BANKSY 0.8 embedding (1 run, 778 metacells, 3.4 h, converged) | yes | 8.45 | 3.68 | 0.54 |

Added 2026-11-29, SEACells on the BANKSY 0.8 embedding (the graph scProto bk08 is trained with):
it behaves like BANKSY 0.8 + Leiden, not like scProto. Its groups are tissue patches: half of
each group is other cell types (purity 0.54), and pairs whose expression does not change by
niche are lifted almost as much (3.68). So on raw lift it is far ahead of scProto, but it is
no longer a set of cell-type-pure metacells, and a cell can only be assigned with its
coordinates. The fair Gate 2 comparison therefore needs lift at matched purity (or within
cell-type-pure groups), not raw lift; on that reading scProto's 2.2 to 2.3 at purity 0.80 is
the only spatially informed row that keeps purity near expression grouping. The ratio of the
two lift columns (change / no change), a rough guard against position-only lift: PCA Leiden
1.38, SEACells expression 1.69, scProto bk08 1.56 to 1.73, BANKSY 0.2 2.04, SEACells BANKSY
2.30, scVIVA 2.35, so scProto does not lead on that either.

Reading:
- **Training with the spatial graph helps, and consistently.** From the same starting point as
  plain expression grouping (about 1.7), scProto reaches 2.2 to 2.3 on all three seeds, with no
  loss of cell-type purity, while assigning cells from expression alone.
- **The gain comes from the spatial graph, not from scProto itself.** The same recipe trained
  with the expression-only graph (`arbf`, one seed) ends at 1.86, barely above its own start
  (1.69) and plain expression grouping (1.77), with slightly higher purity (0.84). This is the
  control the task file asks for (baseline 3); the second seed agrees (1.80).
- The BANKSY 0.2 graph used for scProto was rebuilt locally (the Modal pickle has no build
  script); it is the BANKSY 0.8 recipe with lambda 0.2 and differs a little from Modal's
  (4.59M edges against 4.33M).
- **The spatial weight sets a trade-off.** Graph from expression only, BANKSY 0.2, BANKSY 0.8:
  niche lift 1.86, 2.06, 2.22 to 2.33; cell-type purity 0.84, 0.86, 0.80. So a heavier spatial
  graph moves scProto's groups further towards niches, at a small cost in purity at 0.8, and
  the expression-only assignment keeps it far from BANKSY's own collapse of purity (0.58 at
  0.8). Whether that trade-off beats SEACells on the same graph is the next comparison.
- **SEACells on expression alone is close behind** (2.10 against 2.22 to 2.33). The margin is
  about the size of the spread between scProto seeds, so on one section this is not yet a win
  over SEACells. SEACells has not been run on the BANKSY graph yet (the task file's
  "SEACells on the same graph" comparison), and SEACells needed 9 hours for 58k cells where
  scProto needed 77 minutes.
- **scVIVA is ahead on this measure** (3.35), also with an expression-only encoder. It is not a
  like-for-like comparison: scVIVA is given the cell-type labels, which also explains its
  purity of 0.94, and its groups here are Leiden on its latent space. But it is the closest
  published method and a reviewer will ask for exactly this row.
- Still missing for a fair reading: SEACells on the BANKSY graph, more than one section, more
  than one scVIVA and SEACells run, and the planted-effect curve for scProto (planted copies of
  this section are saved in `runs/spatial_discovery/pentimalli2025_nsclc3d/planted_section_28/`).

## 10. scProto on planted data (known answer)

The same planted copy of NSCLC section 28 as in section 8 (20 genes raised about 2.8-fold, lfc
1.5, in 1,531 fibroblasts in one tissue patch; seed 0 of the patch), given to scProto v0 with a
graph built from the planted data. One run each, seed 31, K = 800. Scores
(`pentimalli2025_nsclc3d/planted_scproto_lfc1.5.csv`; reference rows from
`runs/.../planted_section_28/reference_groupings/curve.csv`, same patch):

| Grouping | Lift of planted cells | Planted cells in groups that are mostly planted |
|---|---|---|
| expression PCA + Leiden | 5.70 | 64% |
| BANKSY 0.2 + Leiden | 4.75 | 50% |
| BANKSY 0.2, coordinates shuffled | 2.68 | 20% |
| scProto v0, BANKSY 0.8 graph | 3.95 | 42% |
| scProto v0, expression-only graph | 3.60 | 32% |
| scProto v0 at prototype initialization (either graph) | 2.63 to 2.65 | 12 to 13% |

Reading:
- **scProto recovers the planted state less well than plain Leiden on expression PCA.** Training
  improves a lot on its own starting point, and the spatial graph helps a little over the
  expression graph, but both end below a simple expression grouping. This is the most
  important negative result so far: on a program large enough to see, scProto loses signal
  that plain clustering keeps.
- A likely reason, to be tested: the prototype initialization starts far below Leiden (2.6
  against 5.7) and 10 epochs do not close the gap; the cohesion terms may also pull planted
  cells towards their unplanted neighbours in the graph. The BANKSY-graph run also left 10 of
  800 prototypes dead here (0 on the unplanted data).
- One patch, one seed: the planted-effect curve for Leiden varied by 1 to 5 in lift across
  patches, so more patches are needed before a firm conclusion.

Added 2026-11-29: the same patch at lfc 1.0 (about 2-fold), and the unplanted runs scored on the
same patch as an lfc 0 baseline (`planted_scproto_lfc1.0.csv`, `planted_scproto_lfc0.csv`;
seed 31; graphs and CVAE pretraining rebuilt from each planted file, lambdas reused from the
unplanted runs). Lift of planted cells (share in mostly-planted groups in brackets):

| Grouping | lfc 0 | lfc 1.0 | lfc 1.5 |
|---|---|---|---|
| expression PCA + Leiden | 1.64* | 2.67 (16%) | 5.70 (64%) |
| BANKSY 0.2 + Leiden | 2.22* | 3.30 (25%) | 4.75 (50%) |
| scProto v0, BANKSY 0.8 graph | 2.20 (2%) | 2.72 (15%) | 3.95 (42%) |
| scProto v0, expression-only graph | 1.75 (0%) | 2.86 (23%) | 3.60 (32%) |

\* mean over three patches from `planted_effect_section_28/summary.csv`; no lfc 0 file was
written for this patch alone.

Reading:
- At about 2-fold, scProto is level with expression Leiden; the gap opens only at the stronger
  program, where Leiden's lift doubles and scProto's grows much less. So scProto responds to
  the planted program, but weakly: it under-splits a clear expression state rather than
  missing it.
- With the BANKSY graph, most of scProto's lift at lfc 1.0 is already there at lfc 0 (2.20, from
  the patch being one piece of tissue); the added response to the program is smaller than
  with the expression-only graph (+0.5 against +1.1).
- Dead prototypes: 0 at lfc 1.0 with the BANKSY graph, so the 10 at lfc 1.5 may be seed noise.

Added 2026-11-29 evening: **the initialization is not the cause; the 8-dimensional latent is**
(trainer worktree, `notebooks/s28nsc_local/RUN_LOG.md`, "Stage 1"; same planted data, lfc 1.5,
BANKSY 0.8 graph, seed 31).

| What | Lift of planted cells | In mostly-planted groups |
|---|---|---|
| Leiden communities at 800 on the training graph (BANKSY 0.8 embedding; uses position) | 8.44 | 88% |
| The same communities turned into prototypes; cells assigned by the trainer (epoch 0) | 2.78 | 12% |
| After training from that initialization | 3.98 | 36% |
| Default initialization, after training (earlier run) | 3.95 | 42% |

- Starting every prototype from a Leiden community (no random cells) changes nothing after training.
- scProto assigns a cell to the prototype with the highest cosine similarity in the CVAE's
  latent of the cell's own expression, and that latent has 8 dimensions. In it the planted
  program is weakly represented: among fibroblasts, 33% of a planted cell's 15 nearest
  neighbours are planted, against 57% in a 50-component expression PCA and 85% in the BANKSY
  embedding (10% by chance).
- So the graph communities are not separable in the space where cells are assigned (adjusted
  Rand index 0.016 between the communities and the nearest-prototype assignment), and ten
  epochs of training recover only part of it. This also explains why scProto with an
  expression-only graph is below plain Leiden on PCA.
- Next test (running): the same recipe with a larger latent.

## 11. Niche signal kept, the same score on every dataset (added 2026-11-29)

Script: `discovery/signal_kept.py` (it generalizes Fatemeh's `spatial/zeng_metacell_score.py`;
commands in `docs/runbook.md` section 11). Each cell is replaced by the mean of its group, and
the near-vs-far difference on the ground-truth niche genes is compared with the one from single
cells: 1 = all kept, 0 = all lost. Reference rows: random groups within cell type (floor, 0.01
to 0.05 everywhere), groups made with the niche label (ceiling, about 1), and cells sorted by
their niche-gene score (an optimistic ceiling for any method that assigns from expression).

**Regional niches: plain expression grouping already keeps most of the signal.** Mean over
comparisons (cell type x niche); one sample each.

| Sample (comparisons) | Leiden on expression | BANKSY 0.2 + Leiden | Expression-only ceiling |
|---|---|---|---|
| NSCLC section 28, paper's 3D niches (15) | 0.81 | 0.99 | 0.87 |
| Vannan VUILD106MA, pathologist regions (9) | 0.72 | 0.85 | 0.86 |
| Vannan VUILD110LA (12) | 0.73 | 0.87 | 0.83 |
| Yates esophagus P4 / P13 / P12, authors' neighbourhoods (15 / 18 / 11) | 0.65 / 0.80 / 0.75 | 0.88 / 0.93 / 0.84 | 0.75 / 0.97 / 0.90 |

NSCLC section 28, all methods (`pentimalli2025_nsclc3d/signal_kept_section_28/`):

| Grouping | Signal kept | Same, averaging within cell type only | Cell-type purity |
|---|---|---|---|
| scProto v0, expression-only graph (2 seeds) | 0.71, 0.72 | 0.62, 0.62 | 0.82 |
| Leiden on expression | 0.81 | 0.71 | 0.82 |
| scProto v0, BANKSY 0.8 graph (3 seeds) | 0.81 to 0.84 | 0.69 to 0.71 | 0.78 |
| SEACells on expression | 0.84 | 0.74 | 0.83 |
| scProto v0, BANKSY 0.2 graph | 0.86 | 0.75 | 0.84 |
| scVIVA + Leiden | 0.92 | 0.81 | 0.93 |
| BANKSY 0.2 + Leiden | 0.99 | 0.85 | 0.89 |
| BANKSY 0.8 + Leiden / SEACells on BANKSY 0.8 | 1.26 / 1.19 | 0.92 / 0.88 | 0.55 / 0.54 |

- Values above 1 mean the group mean adds signal from other cell types in the group (purity
  0.54): that is contamination, not preservation. Read the within-cell-type column there.
- **scProto with an expression-only graph keeps less than plain Leiden** (0.71 against 0.81).
  The spatial graph brings it back to Leiden's level, not above.
- On these labels there is little for any method to gain: 0.81 against a ceiling of 0.87.

**Zeng, plaque distance: here the signal is lost** (`zeng2023_starmap_ad/signal_kept/`; ground
truth = Fatemeh's DESeq2 genes; scored within mouse and brain region; groups per mouse):

| Grouping | Astrocytes 10-30 um | All microglia 0-10 um | Micro1 | Micro2 | Purity |
|---|---|---|---|---|---|
| Random groups within cell type | 0.04 | 0.01 | 0.03 | 0.04 | 1.00 |
| SEACells on expression (rerun on the Mac) | 0.20 | 0.33 | 0.10 | 0.22 | 0.81 |
| Leiden on expression | 0.25 | 0.40 | 0.13 | 0.25 | 0.80 |
| Space chooses 200 genes, expression assigns (`make_groups.py --method spatial-genes`) | 0.30 | 0.35 | 0.14 | 0.22 | 0.76 |
| BANKSY 0.2 + Leiden | 0.42 | 0.56 | 0.28 | 0.50 | 0.87 |
| BANKSY 0.8 + Leiden | 0.51 | 0.30 | 0.23 | 0.23 | 0.59 |
| Cells sorted by niche-gene score | 0.86 | 0.85 | 0.35 | 0.44 | 1.00 |
| Groups by the plaque-ring label | 0.95 | 1.00 | 0.71 | 0.75 | 1.00 |

- SEACells rerun with the PR's own script on the Mac gives 0.13 (its normalization) where the
  PR reports 0.17 for astrocytes, and 0.08 against 0.16 for Micro1. So differences of 0.05 to
  0.10 between methods are within what a rerun changes.
- A simple way to "learn from space which genes matter" (genes with spatial autocorrelation
  inside coarse expression clusters; Gfap, Vim, Cst7 and Apoe are in its top 25) does not help:
  0.30 against 0.25, with lower purity. Knowing the genes is not enough at 175 counts per cell.
- Why Zeng differs from the other datasets is not settled. It is not effect size as measured
  here (no relation between signal kept and mean fold change across 57 comparisons). Candidates:
  the plaque label marks a few cells scattered among unaffected ones, where the regional labels
  mark whole tissue areas with their own cell subtypes; and the regional ground truth requires
  large effects (0.25 log units in every patient), which selects programs clustering can see.

**Contact niches: touching a cell of a given type against far from any**
(`discovery/proximity_niche.py`; near = within 2 cell spacings, far = beyond 10.) The per-cell
spillover check is not enough for contact niches: it passes collagens "up" in T cells next to
fibroblasts. So only genes that the neighbour type does not express more than the tested type
are kept (`signal_kept_inputs.py --target-type`, files `*_strict`). Third cell types can still
leak (FN1 in macrophages may come from nearby fibroblasts).

NSCLC, next to a tumor cell, section 28 (ground truth across the 4 sections;
`pentimalli2025_nsclc3d/signal_kept_proximity_tumor_strict_section_28/`):

| Grouping | Fibroblasts (2,843 near; 11 genes) | Macrophages (2,569 near; 7 genes) |
|---|---|---|
| Leiden on expression | 0.73 | 0.52 |
| SEACells on expression | 0.75 | 0.54 |
| scProto v0, expression-only graph (2 seeds) | 0.68, 0.68 | 0.58, 0.59 |
| scProto v0, BANKSY 0.8 graph (3 seeds) | 0.78 to 0.80 | 0.65 to 0.70 |
| scProto v0, BANKSY 0.2 graph | 0.76 | 0.72 |
| scVIVA + Leiden | 0.89 | 0.75 |
| BANKSY 0.2 + Leiden | 0.85 | 0.76 |
| Cells sorted by niche-gene score | 0.81 | 0.68 |

- **scProto with a spatial graph is above the unscaled expression baselines here** (see section 12: against a scaled baseline the gain disappears):
  macrophages next to tumor cells, 0.65 to 0.70 on three seeds against 0.52 to 0.54 for Leiden
  and SEACells and 0.58 for its own expression-graph control. Fibroblasts: a smaller gain
  (0.79 against 0.74). scVIVA and BANKSY 0.2 are still a little higher.
- Macrophage genes: FN1, VIM, OLR1, B2M up; C1QA, CD14, PTGDS down. Fibroblast genes: collagens,
  FN1, BGN, THBS2 up; PTGDS, MGP down. Two small comparisons are not shown (alveolar cells,
  115 near; monocytes, 266 near and 2 genes, where scProto is below Leiden: 0.44 to 0.53 against 0.61).
- One section.

NSCLC section 28, all seven contact comparisons with at least 900 near cells (next to a tumor
cell: fibroblasts, macrophages; next to a cytotoxic T cell: fibroblasts, macrophages, tumor
cells; next to a fibroblast: macrophages, tumor cells; folders `signal_kept_proximity_*_strict_section_28/`):

| Grouping | Mean signal kept over the 7 | Range |
|---|---|---|
| scProto v0, expression-only graph (mean of 2 seeds) | 0.67 | 0.57 to 0.78 |
| Leiden on expression | 0.68 | 0.52 to 0.73 |
| SEACells on expression | 0.69 | 0.54 to 0.76 |
| **scProto v0, BANKSY 0.8 graph (mean of 3 seeds)** | **0.75** | 0.68 to 0.84 |
| scVIVA + Leiden | 0.81 | 0.71 to 0.90 |
| BANKSY 0.2 + Leiden | 0.86 | 0.76 to 0.93 |

scProto with the spatial graph is above the three expression-only groupings in 5 of 7
comparisons and level in 2 (next to a fibroblast). The gain is modest (about +0.07), and
scVIVA and BANKSY 0.2 keep more. Leiden on gene-scaled PCA, added later, reaches 0.73 (section 12).

Vannan, next to an activated fibrotic fibroblast, 11 cell types, two samples
(`vannan2025_xenium/signal_kept_proximity_fb_strict_*/`; ground truth across 35 patients):

| Grouping | Median over cell types, VUILD106MA | VUILD110LA | Worst cell types |
|---|---|---|---|
| Leiden on expression | 0.55 | 0.52 | AT1 0.02 / 0.17; venous 0.46 / 0.08; myofibroblasts 0.45 / 0.40 |
| BANKSY 0.2 + Leiden | 0.87 | 0.76 | |
| Cells sorted by niche-gene score | 0.86 | 0.81 | |

- **Contact niches are where expression grouping loses signal**: a median of about 0.5 here and
  0.2 to 0.4 at Zeng's plaques, against 0.7 to 0.8 for regional niches. Per-cell-type values are
  noisy (few genes each; two are negative).
- Yates esophagus, next to a carcinoma cell: only 6 pairs with mostly technical genes
  (SOX2-OT, SNHG15); not usable.

## 12. Fair baselines, and what scProto adds after that (2026-11-30)

**Scaling genes before the PCA changes the expression baselines a lot.** `make_groups.py --method pca`
and the repo's `compute_pca` use log-normalized expression without scaling, so highly expressed
genes dominate. With every gene z-scored (`--scale`; the BANKSY pipeline does the same, so
"BANKSY at spatial weight 0" is another scaled expression baseline):

| Sample | Measure | Leiden, unscaled | Leiden, genes z-scored | BANKSY weight 0 | BANKSY 0.05 | BANKSY 0.2 |
|---|---|---|---|---|---|---|
| Zeng, 4 mice | astrocytes / microglia | 0.25 / 0.40 | 0.36 / 0.64 | 0.34 / 0.66 | 0.38 / 0.65 | 0.42 / 0.56 |
| Zeng | purity | 0.80 | 0.90 | 0.89 | 0.90 | 0.87 |
| NSCLC section 28 | regional / contact | 0.81 / 0.68 | 0.85 / 0.73 | 0.82 / 0.72 | 0.90 / 0.80 | 0.99 / 0.86 |
| NSCLC | purity | 0.82 | 0.90 | 0.90 | 0.90 | 0.89 |
| Vannan VUILD110LA | regional / contact (mean) | 0.73 / 0.47 | 0.74 / 0.65 | | | 0.87 / 0.71 |
| Vannan VUILD106MA | regional / contact (mean) | 0.72 / 0.54 | 0.70 / 0.68 | | | 0.85 / 0.72 |

SEACells on Zeng: 0.20 / 0.33 unscaled, 0.38 / 0.67 with genes z-scored (purity 0.81, 0.89).

Replication of the baselines on all NSCLC sections (regional labels exist on 4 sections, contact
niches on all 6; `pentimalli2025_nsclc3d/signal_kept_six_sections_baselines.csv`), mean and range:

| Grouping | Regional (4 sections) | Contact (6 sections) | Purity |
|---|---|---|---|
| Leiden, unscaled PCA | 0.81 (0.77 to 0.87) | 0.64 (0.62 to 0.68) | 0.79 |
| Leiden, genes z-scored | 0.79 (0.73 to 0.85) | 0.72 (0.67 to 0.76) | 0.88 |
| BANKSY weight 0 | 0.78 (0.74 to 0.82) | 0.72 (0.67 to 0.75) | 0.88 |
| BANKSY 0.1 | 0.90 (0.86 to 0.97) | 0.84 (0.81 to 0.88) | 0.88 |
| BANKSY 0.2 | 0.97 (0.92 to 1.01) | 0.86 (0.83 to 0.89) | 0.87 |

So on NSCLC the gain from space (about +0.12 at weight 0.1) holds on every section, and scaling
genes helps contact niches and purity but not the regional score.

Vannan, six samples from six patients (`vannan2025_xenium/signal_kept_six_samples_baselines.csv`;
2 to 12 comparisons per sample), mean over samples and range:

| Grouping | Regional | Contact (next to an activated fibrotic fibroblast) | Purity |
|---|---|---|---|
| Leiden, unscaled PCA | 0.69 (0.55 to 0.85) | 0.57 (0.47 to 0.72) | 0.68 |
| Leiden, genes z-scored | 0.64 (0.46 to 0.77) | 0.70 (0.65 to 0.78) | 0.76 |
| BANKSY weight 0 | 0.60 (0.44 to 0.75) | 0.66 (0.57 to 0.72) | 0.77 |
| BANKSY 0.1 | 0.71 (0.52 to 0.85) | 0.73 (0.60 to 0.84) | 0.77 |
| BANKSY 0.2 | 0.78 (0.61 to 0.89) | 0.77 (0.60 to 0.89) | 0.76 |

On this 343-gene panel scaling genes helps contact niches (+0.13) and purity but lowers the
regional score (-0.05). So neither preprocessing is the fair baseline everywhere: report both
and compare a method with the better one. Against the better one, space still adds about
+0.07 to +0.09 here, and the spread between samples is as large as that gain.

Cadinu colitis, fine cell types by the authors' neighbourhoods, one slice per condition
(healthy, day 3, day 9, day 21; 2 to 17 comparisons each; `cadinu2024_colitis/signal_kept_*/`),
mean over the four slices: Leiden unscaled 0.52, Leiden with genes z-scored 0.65, BANKSY weight
0 0.57, BANKSY 0.1 0.80, BANKSY 0.2 0.98; purity 0.62 to 0.65 for all (72 fine labels).

**A caution on "space helps".** The colitis neighbourhoods, the NSCLC 3D niches and the Yates
neighbourhoods were defined by the authors from the composition of each cell's surroundings,
which is close to what BANKSY feeds into the grouping. Part of BANKSY's gain on those labels is
therefore built in. The labels that are independent of it are the Vannan pathologist regions
(gain +0.09), the contact niches (+0.07 to +0.12) and the Zeng plaque distance (no gain).

- **On Zeng, space adds nothing once genes are scaled**: BANKSY at weight 0 equals weights 0.05
  to 0.2, and equals Leiden on scaled PCA and Leiden on scVI (0.40 / 0.53). The earlier
  reading "BANKSY 0.2 doubles what expression keeps" (section 11) compared against an unscaled
  baseline and is withdrawn for Zeng. What remains on Zeng is the distance to the ceiling
  for astrocytes (about 0.4 against 0.86), which no method here closes.
- **On NSCLC and Vannan space does add**: from weight 0 to 0.1 the NSCLC contact score goes
  from 0.72 to 0.85 and the regional one from 0.82 to 0.97, with no loss of purity. Vannan:
  0.74 to 0.87 regional, 0.65 to 0.71 contact.
- scVIVA: 0.92 / 0.81 on NSCLC (purity 0.93), 0.84 / 0.62 and 0.84 / 0.72 on the two Vannan
  samples, but 0.14 / 0.18 on Zeng, where it does worse than any expression grouping.
  Given unsupervised clusters in place of the authors' cell types (`--labels-from-leiden 1.0`)
  it scores 0.94 / 0.81 on NSCLC at purity 0.88, so it does not depend on the labels. Leiden on
  the scVI latent of the same run (one sample): 0.84 / 0.70, purity 0.85.

**scProto configurations tried overnight** (trainer worktree, `RUN_LOG.md`; all one seed unless said):

| Configuration | Planted 2.8-fold: lift / own groups | NSCLC regional / contact / purity | Zeng astrocytes / microglia / purity |
|---|---|---|---|
| v0: 8-d latent, expression-only graph | 3.60 / 32% | 0.71 / 0.67 / 0.82 (2 seeds) | 0.31 / 0.42 / 0.84 |
| v0: 8-d latent, BANKSY 0.8 graph | 3.95 / 42% | 0.83 / 0.75 / 0.78 (3 seeds) | 0.22 / 0.26 / 0.78 |
| 8-d, BANKSY 0.2 graph | | 0.86 / 0.73 / 0.84 | |
| 8-d, all prototypes from Leiden communities | 3.98 / 36% | | |
| 32-d latent, BANKSY 0.8 graph | 4.94 / 50% | 0.86 / 0.73 / 0.78 | 0.38 / 0.49 / 0.73 |
| 32-d latent, BANKSY 0.2 graph | | 0.82 / 0.75 / 0.84; seed 32: 0.84 / 0.76 / 0.85 | 0.39 / 0.53 / 0.81; seed 32: 0.39 / 0.51 / 0.82 |
| 32-d, BANKSY 0.2 graph, gene-scaled input | 4.23 / 44% | 0.85 / 0.75 / 0.85 | 0.32 / 0.56 / 0.84 |
| 32-d, expression-only graph, gene-scaled input | | | 0.26 / 0.56 / 0.84 |
| For comparison: Leiden on scaled PCA | 4.38 / 45% (unscaled PCA: 5.70 / 64%) | 0.85 / 0.73 / 0.90 | 0.36 / 0.64 / 0.90 |
| For comparison: BANKSY 0.1 + Leiden | 4.85 / 46% | 0.97 / 0.85 / 0.90 | 0.41 / 0.62 / 0.90 |

- **Against the fair expression baseline scProto has no advantage yet.** NSCLC contact niches:
  0.73 to 0.76 for the scProto runs with a spatial graph against 0.73 for Leiden on scaled
  PCA, at lower purity (0.78 to 0.84 against 0.90). The "+0.07 over expression groupings" in
  section 11 was against the unscaled baselines.
- **The spatial graph does help scProto relative to its own expression-graph control**
  (NSCLC contact 0.75 against 0.67; Zeng astrocytes with scaled input 0.32 against 0.26), so
  the mechanism works; it starts from a weaker expression model than plain scaled PCA.
- The planted test depends on the same preprocessing choice, in the other direction: scaling
  genes lowers Leiden's planted score (4.38 against 5.70), because the planted genes are
  expressed genes and scaling removes their head start. scProto with a 32-d latent (4.94) is
  between the two (`pentimalli2025_nsclc3d/planted_reference_scaled_lfc1.5.csv`).
- **Model capacity matters.** The CVAE is 960 genes to one hidden layer of 31 units to an 8-d
  latent (scPoli defaults). A 32-d latent raises the planted score from 3.95 to 4.94 and
  rescues Zeng with a spatial graph (0.22 to 0.38), but 5.6% of prototypes die on NSCLC.
- With the heavy BANKSY 0.8 graph and the 8-d latent, scProto on Zeng is below every
  expression grouping: cohesion with neighbours of other cell types cannot be satisfied by an
  encoder that sees only the cell's own expression, and costs purity.
- Seed agreement of the 32-d, BANKSY 0.2 configuration on NSCLC (seeds 31 and 32): adjusted Rand
  index 0.26, against 0.20 for the 8-d runs and 0.47 for Leiden. Still low. Every 32-d run on
  NSCLC loses 34 to 60 of 800 prototypes (4 to 7.5%).
- On the two 8-month Zeng mice the 8-d model with the BANKSY 0.8 graph fails the health rule
  (largest group 9.9% and 13.8% of cells); all other arms pass.
- The gene-scaled arm differs from the others in two ways, not one: the input is z-scored, and
  the decoder's final ReLU is replaced by the identity on the model instance (it could not
  otherwise output negative values). The spatial graphs were reused from the unscaled data.
- Gene-scaled input to the CVAE does not help on Zeng (0.32 against 0.39 for astrocytes) and
  changes little on NSCLC (0.85 / 0.75 against 0.82 / 0.75).
- Two simple ideas tested as plain Leiden groupings, both negative on Zeng: letting space
  choose genes (0.30) and adding spatial edges between cells of the same coarse cluster
  (0.14; on NSCLC it helps: 0.89 / 0.75).
- scProto on a Vannan sample (123,000 cells) was not run: the trainer measured 0.28 s per step
  and 10,263 steps per epoch there, about 8 hours for 10 epochs on this machine.
- SEACells timing: with the repo baseline's sparse kernel it takes 1 to 2 minutes for a mouse
  of 9,000 cells, but on 58,000 cells it had finished about 10 iterations after 2 hours and
  was stopped. scProto takes 75 minutes there.

## 13. What is not done

- scProto, SEACells and scVIVA were run on one NSCLC section only (sections 7 to 10); not yet
  in the pipeline on the other datasets.
- No second-cohort replication of any candidate.
- Supplementary tables and figures of the four papers were not read, so the control lists are
  lower bounds.
- Colitis: 50 of the 990 features may be blank controls (not checked); day 35 not merged.

## Environment

Conda env `scproto-spatial` on the Mac Studio (Apple M3 Ultra, macOS), Python 3.11.18. Full list:
`pip_freeze_scproto-spatial.txt` in this folder. Main packages: scanpy 1.11.5, anndata 0.12.19,
squidpy 1.8.2, pybanksy 1.3.5, SEACells 0.3.3, scvi-tools 1.4.2, torch 2.15.0, leidenalg 0.12.0,
igraph 1.0.0, numpy 2.4.6, pandas 2.3.3, scipy 1.17.1, scikit-learn 1.9.1.

Two pins that matter: `pynndescent==0.5.13` and `umap-learn==0.5.7`. With pynndescent 0.7.0,
scanpy 1.11.5's neighbour search fails on more than 8,192 cells
(`'csr_array' object has no attribute 'getnnz'`), which also breaks SEACells. scanpy 1.12,
which fixes it, needs Python 3.12. `ipywidgets` is needed by SEACells' progress bar.
The pins were made at 16:15 on 2026-11-28; runs before that used pynndescent 0.7.0 and did not
call scanpy's neighbour search.

