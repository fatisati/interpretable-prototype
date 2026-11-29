# Review of PR #9 (Zeng 2023: niche genes via DESeq2, PCA / SEACells / scVI mixing check)

Reviewed 2026-11-29 at `clean-v2` commit `d01b797`. Read: `datasets/zeng2023_starmap_ad.md`,
`docs/decisions/0003-niche-gene-test.md`, `spatial/zeng_deseq2.py`, `spatial/zeng_metacell_score.py`,
and the result tables under `results/spatial_metacells/zeng2023_starmap_ad/`. Not read line by
line: `zeng_pca_check.py`, `zeng_seacells.py`, `zeng_scvi.py`, `zeng_figures.py`, the paper-SDEG scripts.
One check was run (section 3): `feedback/pr9_zeng_floor_ceiling_check.py`, which imports
`zeng_metacell_score.py` unchanged (env `scproto-spatial`, pandas 2.3.3, anndata 0.12.19).

## Short answers to the two questions

1. **Statistics: sound for the core genes, somewhat generous on the count.** The top genes
   (Cst7, Apoe, Trem2, Ctsl, P2ry12; Gfap, Vim) are safe. "42" and "7" are upper-end counts.
2. **The gap: real on your "signal kept" measure, and closable in principle. Not closable on
   "near cells kept together".** The two measures answer different questions (section 3), and
   the doc should pick one as the claim.

## 1. Statistics

- **Several profiles per mouse.** Fine as a model, but the replication unit is the mouse (4),
  while DESeq2 estimates dispersion from 19 to 23 profiles. Variation of the niche effect
  between mice is then partly treated as noise between profiles, which makes p-values
  optimistic. Suggested sensitivity check: for each hit, the per-mouse log fold change
  (regions pooled within mouse, or region-matched) and how many of 4 mice agree in sign and
  pass 1.4-fold. Report "42, of which N in 4 of 4 mice".
- **The shuffle null does not test that.** Shuffling rings within mouse and region removes
  the mouse-to-mouse variation of the effect together with the effect, so 0 hits shows the
  test is calibrated when cells are exchangeable, not that mouse-level variation is handled.
  It is still the right check for the cell-level artefacts it was built for.
- **Unbalanced design.** Corpus Callosum has only far profiles in the astrocyte group (4 of 19
  profiles), and one mouse has far but no near in Hippocampus. Those profiles inform the
  region term and the dispersion, not the niche term, and the niche estimate then leans on
  additivity of mouse and region. Suggest keeping only mouse x region strata that have both
  near and far, as the scoring code already does.
- **Low-depth near profiles.** A profile of 10 to 20 cells holds about 2,000 to 3,500 counts.
  The filter handles it, at the price that only 112 to 550 genes are tested. That biases the
  list towards highly expressed genes; say so, and treat the list as a lower bound.
- **Top-level cell type versus sub-type.** For all microglia, "near" is largely Micro3, a
  cluster the authors found from expression. So most of the 42 genes are the Micro3 program.
  Inside the sub-types there is almost nothing: Micro1 2 genes, Micro3 0, Astro1 1, Astro2
  and Astro3 0. This matters for the gap claim (section 3).
- **Spillover.** Yes, run `discovery/spillover_check.py` on the DESeq2 hits. For microglia and
  astrocyte genes in their own type it will change little. For Oligo, Endo and neuron hits it
  matters: on `spatial-discovery`, Gfap in endothelial cells near plaques does not survive it.
- **Near vs far, or ring vs rest.** Near vs far is the cleaner contrast for the gene list; keep
  it as standard. Report ring-vs-rest as a sensitivity row, because the methods are scored on
  all cells, including the middle rings.
- **Selection on the same cells.** The genes are chosen and "signal kept" is measured on the
  same cells, so the single-cell fold changes in the denominator are inflated by selection.
  It affects all methods alike. A leave-one-mouse-out version (genes from 3 mice, score on
  the 4th) would remove it.

## 2. Code notes (`zeng_metacell_score.py`)

- `_lfc` normalizes by the sum over the niche genes only (`M` is already sliced to the gene
  list), not by the cells' total counts. Checked: with whole-library normalization the
  "signal kept" numbers move by 0.00 to 0.10, so conclusions hold. Worth fixing for clarity.
- A metacell's mean includes cells of every type and every ring. With SEACells purity at
  0.77 to 0.84, part of the loss is other cell types in the average, not near/far mixing.
  The doc says "the loss comes from mixing"; it is mixing of both kinds.
- The Micro3 row uses the all-microglia gene list inside Micro3, where DESeq2 finds 0 genes.
  The denominator is noise there. Drop the row.
- Stratum numbers are noisy and sometimes negative (astrocytes: -0.14 to 0.35). The 8-month
  strata sit near 0 and the 13-month ones at 0.2 to 0.5. Report the two ages separately, and
  add an interval over strata.

## 3. Is the gap valid? Floor and ceiling for "signal kept"

Four reference groupings of about 75 cells per mouse, scored with the PR's own function:

| Grouping | Astro 10-30: signal kept | enrichment (max 9.6) | near kept together | Micro 0-10: signal kept | Micro1 | Micro2 |
|---|---|---|---|---|---|---|
| Random cells, types mixed | 0.02 | 1.08 | 0.22 | 0.04 | 0.04 | 0.05 |
| Random within cell type | -0.02 | 1.11 | 0.00 | 0.00 | 0.01 | 0.00 |
| **SEACells (PR)** | **0.17** | 1.17 | 0.08 | 0.32 | 0.16 | 0.16 |
| **Leiden on scVI (PR)** | **0.29** | | 0.06 | 0.55 | 0.11 | 0.33 |
| Cells of a type sorted by their niche-gene score, cut into groups (expression only, knows the genes) | 0.75 | 1.53 | 0.02 | 0.84 | 0.29 | 0.47 |
| Grouped by top-level type and ring label | 0.94 | 9.63 | 1.00 | 0.96 | 0.49 | 0.54 |

What follows:

- **The floor is about 0, so the baselines' 0.16 to 0.55 is real signal, and the gap to the
  ceiling is real.** "Signal kept" is a fair measure once these two rows sit next to it.
- **An expression-only grouping can in principle keep 0.75 to 0.84**, if it knows which genes
  matter. That is the room a spatial graph could open for scProto: teach the encoder to weight
  Gfap, Vim, Cst7 and the like. This row is optimistic (the genes were picked on the same
  cells), so the reachable number is lower.
- **But the same grouping does not keep near cells together** (enrichment 1.5 of 9.6, 2% of
  near astrocytes in a mostly-near group). At 175 counts per cell, expression does not
  identify which astrocytes are near a plaque (your AUC 0.70 says the same). So "near cells
  kept together" cannot be closed by any method that assigns from expression alone, scProto
  included. It should not be a target. This agrees with the planted-program test on this
  dataset on `spatial-discovery`: a 5-gene program is not isolated even at four-fold.
- **So the claim to make is "keeps the niche gene signal", not "keeps near cells apart".**
  The proposed targets (more than 0.29 for astrocytes, more than 0.16 for Micro1) are right in
  kind. Add the expression-only reference row as the practical ceiling.
- **Micro1 and Micro2 ceilings are only about 0.5 to 0.6** even with the ring label, because
  the grouping is by top-level type and the sub-types are mixed inside a group. If Micro1 is a
  headline row, the ceiling grouping should respect the sub-type, or the row should be
  described as "within all microglia".
- **For all microglia the baselines are not failing.** Expression clustering finds the
  near-plaque state: the authors' Micro3 came from it, and on `spatial-discovery` plain Leiden
  groups of about 400 cells give a microglia state that is 8 to 31 times more frequent in
  diseased mice. The gap is in astrocytes and inside the sub-types.
- **Group size.** A mouse has about 80 near astrocytes, the size of one metacell. Isolating a
  state of one metacell's size is a knife-edge test. Add a run at 25 to 30 cells per group.
- **Missing baselines for the claim:** BANKSY + Leiden and scVIVA. On NSCLC both are ahead of
  scProto v0 on niche separation (`results/spatial_discovery/README.md`, section 9).

## 4. Housekeeping

- Merging `clean-v2` into `spatial-discovery` conflicts in four files: `datasets/zeng2023_starmap_ad.md`
  (both branches added one), `datasets/scripts/convert_zeng.py` (your pandas 3 fix),
  `datasets/scripts/convert_vannan_step1.R` (your chunked version), `docs/runbook.md`.
  Proposal: take your converters and your Zeng doc, and move the audit notes from the
  `spatial-discovery` Zeng doc into a short section of yours.
- Two folder names for the same track: `spatial/` + `results/spatial_metacells/` here,
  `discovery/` + `results/spatial_discovery/` there. Agree on one before more datasets land.
- Decision-record number 0003 is used by this PR and by open PR #6.
- Environments differ (Windows, Python 3.13, pandas 3 here; Mac, Python 3.11, pandas 2.3 there).
  The cell counts per type and ring match, so the data agree.
