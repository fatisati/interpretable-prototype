# scProto roadmap (spatial first)

Version 3, 2026-11-30. Replaces version 2 of 29 Nov (`418b090`) and the plan of 28 Nov (`90e4e9a`).
Written by Mahmoud with Claude after a night of runs; **for Fatemeh to confirm or change**.
Results behind every statement: `results/spatial_discovery/README.md` (sections 9 to 12),
`datasets/zeng2023_starmap_ad.md` (Fatemeh's Zeng analysis, PR #9) and its review
`feedback/pr9-zeng-review.md`. Dataset and method survey: `docs/spatial-search/`.

## 1. Where we stand

One score is now used for every method and dataset: **niche signal kept** (replace each cell by
its group's mean; how much of the ground-truth near-vs-far difference survives), with a floor
(random groups, about 0.02) and ceilings (groups by the niche label, 1.0; cells sorted by the
niche genes, 0.8 to 0.9). Tool: `discovery/signal_kept.py`.

What the numbers say (one seed and one sample per dataset unless stated):

| | Zeng (plaques, sparse) | NSCLC section 28, regional / contact | Vannan, regional / contact |
|---|---|---|---|
| Expression only, unscaled PCA (old baseline) | 0.25 astrocytes, 0.40 microglia | 0.81 / 0.68 | 0.73 / 0.50 |
| Expression only, genes z-scored (fair baseline) | 0.36, 0.64 | 0.85 / 0.73 | 0.72 / 0.67 |
| Leiden on scVI | 0.40, 0.53 | | 0.76 / 0.66 |
| scVIVA (trained with space, assigns from expression, given cell types) | 0.14, 0.18 | 0.92 / 0.81 | 0.84 / 0.67 |
| BANKSY 0.1 to 0.2 + Leiden (needs coordinates to assign) | 0.41, 0.62 | 0.97 / 0.85 | 0.86 / 0.72 |
| **Best scProto so far** (32-d latent, BANKSY 0.2 graph) | 0.39, 0.53 | 0.82 to 0.85 / 0.75 | not run |
| Expression-only ceiling | 0.86, 0.85 | 0.87 / 0.85 | 0.85 / 0.81 |

Findings:
1. **Preprocessing was hiding half of the "gap".** Scaling genes before the PCA lifts the
   expression baselines everywhere, most on sparse data (Zeng microglia 0.40 to 0.64, SEACells
   0.33 to 0.67). It is not uniform (on Vannan scaling helps contact niches and lowers the
   regional score), so every comparison reports both and uses the better one.
2. **Space helps on NSCLC, Vannan and colitis, not on Zeng.** With coordinates, BANKSY at a small
   weight adds about 0.1 at no cost in purity (replicated on 6 NSCLC sections, 6 Vannan samples,
   4 colitis slices). Part of that is built in where the niche labels were themselves made from
   neighbourhood composition (NSCLC 3D niches, colitis); on labels independent of it the gain is
   +0.07 to +0.12 (pathologist regions, contact niches). On Zeng, BANKSY at weight 0 equals
   BANKSY at 0.2.
3. **A method that assigns from expression alone can capture most of that gain**: scVIVA does on
   NSCLC and Vannan. It fails on Zeng (below every expression grouping), and it is given
   cell-type labels.
4. **scProto does not capture it yet.** Against the scaled baseline it is level (NSCLC contact
   0.75 against 0.73; Zeng astrocytes 0.39 against 0.36), at lower cell-type purity (0.78 to
   0.84 against 0.90). The spatial graph does help relative to scProto's own expression-graph
   control (0.75 against 0.67), so the mechanism works but starts from a weaker expression model.
5. **Why**: cells are assigned by cosine similarity to prototypes in the CVAE latent of their
   own expression; that model is 960 genes to 31 hidden units to 8 dimensions. A 32-d latent
   fixes most of the planted-data deficit (3.95 to 4.94; Leiden 4.4 to 5.7 depending on
   scaling) and rescues Zeng with a spatial graph. Starting all prototypes from Leiden
   communities changes nothing. A heavy spatial graph (BANKSY 0.8) lowers purity, because an
   expression-only encoder cannot make neighbours of other cell types look alike.
6. **Regional niches leave little room** (expression keeps 0.72 to 0.85 of a ceiling near 0.87);
   contact niches (next to a tumor cell, a T cell, a fibrotic fibroblast, a plaque) leave more.
7. scProto is stable in size (no collapse in any run; 4 to 6% dead prototypes at 32-d on NSCLC)
   and takes 75 minutes on 58,000 cells where SEACells takes many hours.

## 2. What follows for the claim

Not supportable now: "scProto keeps more niche signal than expression-only metacells."

Three things could still make a method paper, in order of how much evidence exists:
- **A niche-aware objective inside scProto.** scVIVA shows that predicting the neighbourhood from
  a cell's own latent works, and it does not need cell-type labels: with unsupervised clusters
  as labels it scores 0.94 / 0.81 on NSCLC (0.92 / 0.81 with the authors' labels; purity 0.88
  against 0.93). So "label-free" is not an opening. What scVIVA lacks is metacells with
  prototypes, and it fails on Zeng. A prototype model on a niche-predicting encoder would have
  to add something over "scVIVA + Leiden" to be a paper.
- **Assigning cells that have no coordinates** (dissociated scRNA-seq placed into niche-informed
  groups; Yates esophagus has the matched data). Untested; scVIVA can do it too.
- **The batch / rare-cell application**, which this track has not touched.

Supported now, independent of scProto: **the benchmark** (Paper B). Its content exists: one
score with floor and ceilings on five datasets; the preprocessing effect; regional against
contact niches; space helps on two datasets and not on the third; scVIVA's failure on sparse
data; the purity trade-off of BANKSY and SEACells on BANKSY; detection limits from planted
programs; spillover rules for contact niches; contaminated transcript-based niche labels.

## 3. Decision proposed

- **Do not plan on a spatial scProto method paper for ICML (22 Jan 2027)** unless one of the
  three routes above shows a clear win by 18 December. On current evidence that is unlikely.
- **Write Paper B first.** Venue to choose (no deadline checked beyond ICML and ISMB, both in January).
- Keep method work to a short list of tests with a stop date (section 5), and decide on 18
  December whether a method paper follows.

This is a bigger change than version 2 and needs a conversation between Mahmoud and Fatemeh
before anything else is run.

## 4. Scoring rules (unchanged in spirit, tightened)

- Every method writes `assignments.csv` (`cell_id`, `group`); `signal_kept.py` reads only that.
- Always report: floor, both ceilings, cell-type purity, number of groups.
- Expression baselines are run with and without gene scaling (Leiden and SEACells), plus Leiden
  on scVI; a method is compared with the best of them.
- Differences under 0.05 to 0.10 are within what a rerun or a seed changes; claims need seeds
  and several samples.
- Ground truth: pseudobulk + DESeq2 where samples allow (decision record 0003), the paired
  screen elsewhere; per-cell spillover check always; for contact niches also drop genes the
  neighbour type expresses more (`signal_kept_inputs.py --target-type`).
- "Near cells kept together" is not a target on sparse data. The planted test depends on gene
  scaling and is a secondary check.

## 5. Work plan to 18 December

| Step | What | Who |
|---|---|---|
| A | Agree this roadmap; choose the venue for Paper B | Mahmoud, Fatemeh |
| B | Paper B replication: all baselines with scaled input, 3 seeds, on Zeng (4 mice), NSCLC (4 sections), Vannan (4 samples), Cadinu; one figure per finding in section 2 | Mahmoud |
| C | scProto capacity: hidden width and latent size (the scPoli defaults are 31 and 8); gene-scaled input on NSCLC; dead prototypes at 32-d | Fatemeh (first runs done on the Mac Studio, see README section 12) |
| D | scProto with a niche-prediction term (neighbourhood composition or neighbours' mean expression predicted from the latent), label-free; compare with scVIVA with and without labels | Fatemeh, with Mahmoud scoring |
| E | Transfer test on Yates esophagus (needs the single-nucleus file from the Single Cell Portal) with scVIVA first: if scVIVA cannot do it, neither route is worth the time | Mahmoud |
| F | Add gene scaling as an option to the repo's `compute_pca` and rerun the Zeng tables of PR #9 | Fatemeh |
| G | Write to Fabian Theis (Nicheformer overlap, collaborators) and Eliezer Van Allen (matched patients, collaboration) | Mahmoud |

Rules that stay: nothing is tuned on a test dataset (development = NSCLC section 28 and the
two 13-month Zeng mice; the 8-month mice and all of Vannan are test); published-findings lists
are written before results are seen; commit before any kept run.

## 6. Datasets

| Role | Dataset | State |
|---|---|---|
| Development | Pentimalli 2025 NSCLC, CosMx, 960 genes | all methods scored on section 28, regional and three contact niches |
| Development / test | Zeng 2023 Alzheimer's model, STARmap PLUS, 2,766 genes | all methods scored on 4 mice; ground truth from PR #9 |
| Test | Vannan 2025 lung fibrosis, Xenium, 343 genes | baselines scored on 2 samples, regional and one contact niche; no scProto run |
| Test | Cadinu 2024 colitis, MERFISH, 940 genes | ground truth only |
| Transfer test | Yates 2025 esophageal adenocarcinoma (Van Allen lab), Xenium 5K + snRNA-seq | Xenium audited; Leiden and BANKSY scored on 3 patients; snRNA-seq needs a manual download |
| Small-effect control | Sun 2025 aging brain, MERFISH | effect recovered only with matched pooling |
| Parked | Schott 2024 lymph node, Open-ST | needs a count model and a stricter spillover model |
| Batch / rare-cell track | Fu 2025 breast (Van Allen lab), processed data open | not downloaded |

## 7. Tier 3 (new states): rules

Unchanged: rank before literature; a candidate supports a method only if the baselines miss
it; at least 2 of 3 seeds; spillover checks; a second cohort or matched scRNA-seq; look only
where the full transcriptome is reachable. No candidate exists yet.

## 8. Housekeeping

- Folders: dataset-specific analyses in `spatial/` + `results/spatial_metacells/` (Fatemeh);
  generic tools in `discovery/` + `results/spatial_discovery/` (Mahmoud). Merge when the
  pipeline exists.
- Decision-record number 0003 is used twice (niche-gene test, merged; rare-cell metrics, PR #6).
- All scProto runs here come from the old trainer on branch `v0-spatial-health-test`
  (scripts and `RUN_LOG.md` in `notebooks/s28nsc_local/`), still only on the Mac Studio.

## 9. Questions for Fatemeh

- Do you agree that the spatial method claim is not supportable on current evidence, and that
  Paper B goes first?
- Which of C and D do you want to try, and is 18 December a reasonable stop date?
- Is there evidence from the batch / rare-cell track that would carry a method paper on its own?
