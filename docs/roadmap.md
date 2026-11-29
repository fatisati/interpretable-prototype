# scProto roadmap (spatial first)

Version 2, 2026-11-29. Replaces the plan of 2026-11-28 (in git history: `90e4e9a`). Written by
Mahmoud with Claude after the first results; **for Fatemeh to confirm or change**.
Results behind every statement: `results/spatial_discovery/README.md` (Mac Studio track) and
`datasets/zeng2023_starmap_ad.md` (Fatemeh's Zeng analysis, PR #9). Dataset and method survey:
`docs/spatial-search/`.

## 1. Where we stand

What holds up:
- **Cells of one type differ by niche** in all six datasets looked at, and the screens agree
  with the papers (no wrong-direction calls).
- **Standard metacells lose most of the niche gene signal.** Zeng: SEACells keeps 17% of the
  astrocyte signal, Leiden on scVI 29%; random groups keep about 0%, a grouping by the niche
  label 94% (PR #9 and `feedback/pr9-zeng-review.md`).
- **scProto v0 (D63 recipe) trains without collapse on spatial data** (NSCLC section 28, three
  seeds, 77 minutes each on the Mac Studio).
- **A spatial graph moves scProto's groups towards niche states** (niche score 2.2 to 2.3
  against 1.8 for its own expression-graph control), at cell-type purity 0.80.

What does not:
- scProto is not clearly ahead of SEACells on expression (2.10), and it is behind scVIVA (3.35)
  and BANKSY 0.2 + Leiden (3.65) on the niche score.
- On planted data scProto is level with plain Leiden at a 2-fold program and behind it at
  2.8-fold (3.95 against 5.70). Likely cause, untested: about 550 of 800 prototypes start
  from random cells.
- scProto groupings differ between seeds (adjusted Rand index 0.20 against 0.47 for Leiden).
- Nothing clearly new biologically. Small panels (343 genes) cannot give new markers.

Two things we learned about the task itself:
- **"Isolate the niche cells" and "keep the niche gene signal" are different goals.** On sparse
  data even a grouping that sorts cells by the true niche genes does not put near-plaque
  astrocytes together (2% in mostly-near groups), yet it keeps 75% of the gene signal. The
  first goal has a hard limit set by counts per cell; the second does not.
- **No grouping of about 75 cells isolates a program weaker than two-fold** (planted test,
  three datasets), and most real niche effects are weaker.

## 2. What we claim, and what we do not

Claim to test (one sentence): *trained with a spatial graph, scProto builds cell-type-pure
metacells from expression alone that keep more of the niche gene signal than expression-only
metacells.*

Not claimed:
- that expression-only methods mix niche states completely (they separate them partly);
- that scProto isolates niche cells better than methods that use coordinates to assign cells
  (BANKSY, SEACells on BANKSY): those win on raw separation and lose cell identity;
- new biology, until a candidate passes the tier-3 rules below.

What only scProto (and scVIVA) can do: assign a cell with no coordinates. That is tested
directly in step E below.

## 3. Two papers, one decision date

- **Paper A, method.** ICML 2027 (abstract 14 Jan, paper 22 Jan; checked on icml.cc) if the
  gate below passes.
- **Paper B, benchmark.** What cell groupings can and cannot keep about niches: floor and
  ceiling for the niche signal, the shuffle control, detection limits, contaminated niche
  labels, small effects that need matched pooling. It does not depend on scProto winning.
  Venue open (no deadline checked yet).
- **Later, biology journal** (Genome Biology or higher with experimental validation). Possible
  collaborators: via Fabian Theis; Eliezer Van Allen (Dana-Farber), whose esophageal dataset is
  now on the list.

**Decision on 18 December 2026:**

| Result on 18 Dec | Then |
|---|---|
| scProto keeps clearly more niche signal than SEACells and Leiden on scVI at similar purity on at least 2 datasets, is at least level with Leiden on planted data, and seeds agree about as well as Leiden's | Paper A to ICML: seeds and box plots to 6 Jan, writing to 22 Jan |
| Only the transfer test (step E) works | Paper A reframed around assigning dissociated cells; ICML only if clean by 6 Jan |
| Neither | No ICML submission. Paper B first; method work continues |

"Clearly more" = more than the spread over seeds and over mice/sections. Numbers to confirm
with Fatemeh.

## 4. Metrics (one scoring contract for every method)

Every method writes `assignments.csv` (`cell_id`, `group`). Everything below reads only that.

Primary:
- **Niche signal kept** (Fatemeh's measure, `spatial/zeng_metacell_score.py`): replace each cell
  by its group's mean, redo near vs far on the ground-truth niche genes, compare with single
  cells. Always reported with a **floor** (random groups within cell type) and two **ceilings**
  (groups by the niche label; cells sorted by their niche-gene score).
  To do: generalize it to any dataset (`discovery/signal_kept.py`), normalize by whole-cell
  counts, add a within-cell-type variant, and a version where genes are chosen on other
  mice/patients than those scored.
- **Cell-type purity**, next to every number. A method is compared only with methods of
  similar purity, or on a purity-against-signal curve.

Secondary:
- Niche separation score (`discovery/niche_mixing_check.py`), with each method's own
  coordinate-shuffle control and the ratio of pairs that change to pairs that do not.
- Planted program (`discovery/planted_effect.py`, `score_planted.py`): at least 5 patches and 3 seeds.
- Seed agreement (adjusted Rand index), against Leiden's.
- Standard panel: group-size distribution, dead prototypes, run time.

Not headline: "near cells kept together" on sparse data (not reachable from expression alone);
cohesion on the training graph (circular); rare F1 (ADR on rare-cell metrics).

Ground truth for niche genes: pseudobulk + DESeq2 where there are enough samples (decision
record 0003); the patient-paired screen (`discovery/niche_ground_truth.py`) elsewhere. Both get
the per-cell spillover check before use.

## 5. Baselines

Expression only: Leiden on PCA; SEACells; Leiden on scVI; scProto with an expression-only graph.
Trained with space, assign from expression: scVIVA (with coarse or no cell-type labels as well).
Use coordinates to assign: BANKSY + Leiden (lambda 0.2); SEACells on BANKSY (purity collapses;
shown as the trade-off's far end). To add: MetaQ.

## 6. Work plan

| Step | What | Who | By |
|---|---|---|---|
| A | **Initialization fix**: all prototypes from Leiden at the target group count. Judge on planted score, niche signal kept, seed agreement | started on the Mac Studio 29 Nov; Fatemeh to review and own the trainer change | 5 Dec |
| B | **Stability and spatial weight**: epochs against seed agreement; BANKSY 0.2 / 0.5 / 0.8 and cohesion budget against purity and signal kept | Fatemeh | 17 Dec |
| C | **One scoring tool** for signal kept with floor and ceilings on any dataset; fixes from the PR #9 review | Mahmoud | 4 Dec |
| D | **Replication**: scProto and all baselines, 3 seeds, on Zeng (4 mice), NSCLC (4 sections), Vannan (2 samples, never tuned on) | Mahmoud runs baselines and Mac Studio scProto runs; Fatemeh the rest | 17 Dec |
| E | **Transfer test** on Yates 2025 esophageal adenocarcinoma: train on Xenium (5,000 genes), assign the matched single-nucleus cells, check that assigned cells carry the niche's genes transcriptome-wide. First: how this differs from Nicheformer and scVIVA | Mahmoud | 17 Dec |
| F | Port the trainer to `clean-v2` (output contract already agreed) | Fatemeh | after the gate |
| G | Tier-1 recovery per method (box plot); tier-2 lists from the papers' supplements | Mahmoud | 6 Jan |
| H | Write to Fabian Theis and Eliezer Van Allen | Mahmoud | this week |

Rules that stay: nothing is tuned on a test dataset (development = NSCLC section 28 and the
two 13-month Zeng mice); published-findings lists are written before results are seen;
commit before any kept run; every result folder records command, commit and versions.

## 7. Datasets

| Role | Dataset | State |
|---|---|---|
| Development | Pentimalli 2025 NSCLC, CosMx, 960 genes, 4 sections | audited; scProto and all baselines on section 28 |
| Development / test | Zeng 2023 Alzheimer's model, STARmap PLUS, 2,766 genes, plaque distance from a stain | audited; DESeq2 ground truth, SEACells and scVI scored (PR #9); scProto runs started 29 Nov |
| Test | Vannan 2025 lung fibrosis, Xenium, 343 genes, pathologist regions | audited; ground truth; no method runs beyond Leiden and BANKSY |
| Test | Cadinu 2024 colitis, MERFISH, 940 genes | audited; ground truth |
| Transfer test | **Yates 2025 esophageal adenocarcinoma (Van Allen lab), Xenium 5K + matched snRNA-seq** | Xenium audited 29 Nov (`datasets/yates2025_eac.md`); snRNA-seq needs a manual portal download |
| Small-effect control | Sun 2025 aging brain, MERFISH | audited; T-cell proximity effect recovered only with matched pooling |
| Parked | Schott 2024 lymph node, Open-ST | needs a count model and a stricter spillover model |
| Next candidates | Oliveira 2025 colorectal (Visium HD + Xenium); Reck 2025 kidney; Magen 2023 liver | not downloaded |
| Batch / rare-cell track | Fu 2025 breast (Van Allen lab; snRNA + snATAC, 20 patients, three time points; processed data open) | not downloaded |

## 8. Tier 3 (new states): rules

1. Rank candidates before looking up the literature, then score literature support.
2. A candidate supports scProto only if the baselines miss it.
3. It appears in at least 2 of 3 seeds.
4. It survives the per-cell spillover check.
5. Confirmation, in order of preference: second cohort or platform; matched scRNA-seq;
   other publications; experiment by a collaborator.
6. Look only where the full transcriptome is reachable (large panels, or step E).

## 9. Housekeeping agreed or proposed

- Folders: dataset-specific analyses in `spatial/` with results in `results/spatial_metacells/`
  (Fatemeh); generic tools in `discovery/` with results in `results/spatial_discovery/`
  (Mahmoud). Proposed: keep both for now, move generic scoring into `discovery/` (step C), and
  merge the two result trees when the pipeline exists.
- Decision-record number 0003 is used twice (niche-gene test, merged; rare-cell metrics, PR #6).
- The scProto runs so far come from the old trainer on branch `v0-spatial-health-test`
  (scripts in `notebooks/s28nsc_local/`). It is on the Mac Studio only until Mahmoud pushes it.

## 10. Open points for Fatemeh

- Do you agree with the claim in section 2 and the gate in section 3?
- Steps A and B change the trainer. Step A was started on the Mac Studio to save time; say if
  you would rather run it yourself.
- Is 75 cells per group fixed? A mouse has about 80 near-plaque astrocytes, one group's worth.
- Where the batch / rare-cell task sits in Paper A.
