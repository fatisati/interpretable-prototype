# scProto roadmap (spatial first), agreed 2026-11-28

Status: draft for Fatemeh's review. Written from the planning discussion of 2026-11-28.
Source material for every dataset and method named here: `docs/spatial-search/` (four
reports; fields marked "unverified" there have not been checked against the data files).

## Status (updated 2026-11-28, evening)

Done on the Mac Studio, branch `spatial-discovery` (details: `results/spatial_discovery/README.md`):
- All four tier-1 datasets downloaded, converted and audited (`datasets/*.md`).
- Published-findings lists for the four papers (`discovery/controls/`).
- Single-cell niche ground truth on all four (`discovery/niche_ground_truth.py`).
- First look at Gate 1 on NSCLC and Vannan (`discovery/niche_mixing_check.py`): expression-only
  groups separate niche states partly (lift about 1.8 where single cells show a change),
  BANKSY at lambda 0.2 roughly doubles that without losing cell-type purity, and that gain
  vanishes when coordinates are shuffled. So the claim "expression-only methods mix niche
  states completely" does not hold; "they separate them only partly" does.
- Vannan: 24 candidate niche states ranked, then assessed against the literature.

Added overnight 2026-11-28 to 29 (same README, sections 6 to 9):
- **v0 health test: passed.** D63 recipe on NSCLC section 28 with the BANKSY 0.8 graph, K = 800,
  three seeds on the Mac Studio: no dead prototypes, largest group about 0.5% of cells, median
  group size 65 to 66. Run from the old trainer on a local branch; no library changes.
- First comparison on one section: niche separation 2.2 to 2.3 for scProto against 1.8 for
  expression grouping, 3.35 for scVIVA and 3.65 for BANKSY 0.2; cell-type purity 0.80.
- Planted-effect harness (`discovery/planted_effect.py`): groupings of about 75 cells detect a
  planted program only from about a two-fold change upward.
- Label-free state pipeline (`make_groups.py`, `state_summary.py`), run on four datasets.
- Tier 2: Sun 2025 aging brain and Schott 2024 lymph node downloaded, converted, first screens.

- Controls: the same recipe with an expression-only graph ends at 1.8 to 1.9 (two seeds), so
  the gain over expression grouping comes from the spatial graph. SEACells on expression: 2.10.
- **Warning sign:** on planted data (a 2.8-fold program in 20 genes, one patch) scProto
  recovers the planted cells less well than plain Leiden on expression PCA (lift 3.95 against
  5.70). At a 2-fold program the two are level (2.7 against 2.7), so scProto under-splits a
  clear state rather than missing it. Seed-to-seed agreement of scProto groupings is also low (ARI 0.20 against 0.47 for
  Leiden). Both need attention before Gate 2.

- SEACells on the BANKSY 0.8 embedding: lift 8.45 but cell-type purity 0.54 (tissue patches,
  like BANKSY 0.8 + Leiden). Gate 2 needs lift at matched purity, not raw lift.

Not started: MetaQ, the pipeline versions of SEACells and scVIVA
(only one-sample stand-alone runs exist).

## Goal and dates

- **First target:** an ML conference paper. ICML 2027: abstract 14 Jan 2027, paper 22 Jan 2027
  (checked on icml.cc). ISMB/ECCB 2027 proceedings: 14 Jan 2027 (checked on iscb.org).
- **Second target:** a biology-facing paper (Genome Biology; Nature Methods or Nature
  Biotechnology if a collaborator validates a finding experimentally).
- **Order of applications:** spatial niche states first. Batch / rare-cell preservation
  (`tasks/rare_cell_preservation.md`) runs in parallel or after.

## One ladder of evidence, two people

The two approaches we discussed are run as one plan. Approach 1's known findings are
approach 2's ground truth.

| Tier | What | Who builds it | What it shows |
|---|---|---|---|
| 0 | Planted niche effect: boost a small gene set in one cell type inside one region, sweep the effect size; coordinate-shuffle as the null | Fatemeh | Detection limit per method, with a known answer |
| 1 | Published niche states: (cell type, niche, genes) lists per dataset, written before any method output is seen | Mahmoud | Recovery rate without niche labels; this is the box plot (whiskers over donors and seeds) |
| 2 | States in the paper's supplement that the authors did not highlight | Mahmoud | Same script, second list |
| 3 | States not in the paper | Mahmoud, then collaborator | Candidates for validation |

Rules for tier 3:
1. Rank candidates before looking up the literature, then score literature support.
2. A candidate counts as support for scProto only if the baselines miss it. If the baselines
   also find it, it is still a biological finding, but not evidence for the method.
3. It must appear in at least 2 of 3 seeds.
4. Rule out segmentation spillover (neighbours' transcripts assigned to the cell): check that
   the marker genes are not simply the neighbouring type's markers; prefer nucleus-only counts
   or a re-segmented version where available.
5. Preferred confirmation, in order: a second cohort or platform; matched scRNA-seq;
   consistency with other publications; experiment by a collaborator.

The framing is unsupervised discovery. With niche labels in hand, single-cell differential
expression already beat every metacell method on our NSCLC comparison, so "recover DE for
labelled niches" is not a claim metacells can win.

## scProto version to freeze (v0)

Finding on 2026-11-28: the last spatial runs on the NSCLC slide (`local-mac-mps`,
`notebooks/spatial_new_loss_dge/tables/ss28nsc/`) are not usable as a frozen version.

| Run | Metacells | Median size | Largest metacell's share of cells | Niche fold-change correlation |
|---|---|---|---|---|
| scProto, old loss | 285 | 2 | 18% | 0.29 |
| scProto, new loss | 48 | 23 | 31% | 0.31 |
| SEACells (PCA) | 300 | 82 | 1.4% | 0.76 |

Plan:
- **Candidate v0:** the D63 recipe (MSE reconstruction, Leiden prototype init, GM-KL, cohesion
  gram + affinity terms). It is the only recipe recorded without collapse, but only on
  pbmc-immune with a PCA graph.
- **Test (one week, Fatemeh):** NSCLC with the BANKSY graph, 3 seeds, run from the old branch at
  a pinned commit, writing the `clean-v2` output format (`assignments.csv` + `config.json`).
  Porting the trainer comes later.
- **Pass rule (proposed, to be confirmed):** no metacell above 5% of cells; median size at
  least 20; under 10% dead prototypes; the three seeds agree.
- **If it fails:** the discovery pipeline still runs on SEACells-on-BANKSY and BANKSY + Leiden,
  so screening for biology is not blocked while the trainer is fixed.
- After each change to scProto: freeze, rerun the same pipeline, compare. Never tune on a test
  dataset.

## Baselines

Already planned: SEACells on PCA; Leiden on scVI; scProto with an expression-only graph;
SEACells on the BANKSY graph.

To add (a reviewer will expect them; see `docs/spatial-search/methods_metrics.md`):
BANKSY + Leiden at matched cluster number; scVIVA (closest prior method: expression-only
encoder trained with a spatial target); MetaQ; SuperSpot; single-cell analysis with no
metacells.

Novelty to state plainly: "one cell type splits by niche" is already shown by BANKSY, SIMVI,
scVIVA, MEcell and SPACE. What is ours: metacell-level output, assignment from expression
only, one model for spatial and batch settings. The paper must also say what changed since the
ICLR 2025 workshop version of scProto.

## Metrics

- Tier 0: recovery (balanced ARI or per-niche F1) against planted effect size, with the
  coordinate-shuffle null.
- Tier 1 and 2: fraction of listed states recovered; separation against niche labels that
  never touched the graph (pathologist regions, plaque distance, authors' neighbourhood labels).
- Standard metacell panel in a space not used for training: purity, compactness, separation,
  size distribution, mcRigor dubious-metacell rate.
- Not a headline metric: cohesion on the training graph (circular), rare F1 and coverage
  (unstable, ADR 0003).

## Datasets

| Tier | Dataset | Role | State on the Mac Studio |
|---|---|---|---|
| 1 | Pentimalli 2025, CosMx NSCLC 3D (Zenodo 15240431); 340,644 cells, 960 genes, 10 niches | Development set (the loss was tuned on one slide of it) | converted and audited 2026-11-28 |
| 1 | Vannan 2025, Xenium lung fibrosis (GSE250346); 1.6M cells, 343 genes, pathologist regions | Held-out test | converted and audited 2026-11-28 |
| 1 | Cadinu 2024, MERFISH mouse colitis (Dryad rjdfn2zh3); 1.35M cells, 940 genes, 25 neighbourhood labels deposited | Test; replication in Pokatayev 2026 human IBD | converted and audited 2026-11-28 |
| 1 | Zeng 2023, STARmap PLUS Alzheimer's model (Zenodo 7332091); 72k cells, 2,766 genes, plaque coordinates | Test with a niche label independent of expression | converted and audited 2026-11-28 |
| 2 | Sun 2025 and Androvic 2023 brain MERFISH | T-cell proximity state, reported by three groups | not downloaded |
| 2 | Oliveira 2025 colorectal (Visium HD + Xenium); Schott 2024 head and neck (Open-ST) | Whole transcriptome, so new markers are possible | not downloaded |
| 2 | Reck 2025 kidney CosMx; Magen 2023 liver MERFISH; Yeh 2024 ovarian | Annotated objects, large cohorts | not downloaded |
| 3 | The rest of `docs/spatial-search/` | | |

Download commands: `datasets/scripts/download_spatial_tier1.sh`.

Not usable now: Seo 2025, Mebane 2025, Zhang 2026 CosMx (Zenodo records restricted);
Kuppe 2022 (not single-cell resolution); most Stereo-seq tumor data (25 µm bins, controlled
access).

## Split of work

- **Mahmoud (Mac Studio: M3 Ultra, 256 GB RAM):** datasets and their audits; tier 1 and 2
  lists; single-cell ground truth per dataset; one discovery script that runs identically on
  every method's metacells and tags each candidate with the methods that found it; baselines
  that need no scProto code.
- **Fatemeh:** v0 health test; trainer; planted-effect harness; seeds and box plots.
- Shared contract: every method writes the same `assignments.csv`; the discovery script and the
  metrics read only that.

## Timeline to 22 January 2027

| Week | Mahmoud | Fatemeh | Gate |
|---|---|---|---|
| 1 (to 5 Dec) | Download and audit the four tier-1 datasets; convert Vannan; write the control lists | v0 health test on NSCLC | v0 passes or not |
| 2–3 (to 19 Dec) | Single-cell ground truth; BANKSY + Leiden, SEACells, scVIVA on tier 1; discovery script | Planted-effect harness; v0 on tier 1 | Gate 1: do the baselines miss published niche states? If not on any dataset, the spatial claim is dead |
| 4–5 (to 2 Jan) | Ranked candidates, literature scoring, pick one dataset for a deep dive | Seeds, box plots | Gate 2: scProto beats its expression-only control and SEACells-on-BANKSY by more than the seed spread on at least 2 datasets |
| 6–7 (to 22 Jan) | Writing | Writing | About 7 Jan: ICML, or hold for a journal |

Start now, because the lead time is long: ask Fabian Theis to connect us with a collaborator
who could validate one tier 3 finding.

## Open points

- Confirm the v0 pass thresholds.
- Decide where the batch / rare-cell task sits in the first paper.
- Vannan: whether the Seurat object carries the paper's niche columns is unverified.
- Cadinu and Zeng are mouse; decide whether one more human tier-1 dataset is needed.
