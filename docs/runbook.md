# Runbook: the command for each stage

The one place for **how to run** each pipeline stage, in the order you run them.
Stage numbers match `docs/architecture.md`. Run every command from the repo root.

**What was actually run** is recorded automatically. Each script adds a `run_history`
entry to the JSON file it saves (see `evaluation/run_record.py`). That entry holds the
exact command, the code version (git commit), whether there were uncommitted edits
(`git_dirty`), and the start/end time. To see how an output was made, open its JSON
and don't rely on this doc.

**Commit before any run whose output you keep.** Every stage script prints a warning at the
start if the code has uncommitted edits, and still runs, so quick tests aren't blocked.
`build_results.py` (stage 5) refuses to build tables from such runs. See "Commit rule" in
`CLAUDE.md`.

Examples use heart_cell_atlas. For other datasets, take the flag values (`--h5ad`,
`--batch-key`, `--label-key`, `--layer`) from the table in `baselines/README.md`.
Run times are measured on the heart atlas (~18.6k cells, CPU); "not measured" means nobody has timed it yet.

## Watching runs: the live dashboard

```
python evaluation/dashboard.py
```
- **http://localhost:5001 — status:** one table of every run: state, step, progress, time left,
  last update. Refreshes every 10 s. Running runs on top.
- **http://localhost:5000 — MLflow:** click a run name on the status page to get here: loss charts,
  parameters, final metrics, side-by-side comparison.

Local only (nothing leaves the laptop). Leave that terminal open; Ctrl+C stops the pages, not
your runs. Runs report by themselves, nothing to add to the commands below.

- **State** belongs to each run (one script on one folder, e.g. "neurips_bmmc / scvi"):
  RUNNING, FINISHED, FAILED (the `error` tag says why), KILLED (Ctrl+C). A process killed
  from outside or a machine that slept can't report; the dashboard marks those FAILED with
  "process died without reporting" the next time it or any run starts.
- **`progress` tag**: current step, how far, time left, e.g.
  `training (step 2/5), 17/100 (17%), ~80 min left`. Time left = average time per epoch or
  per cluster-search try so far x what's left, plus later steps' durations from the last
  finished run of the same kind (first run: "later steps unknown").
- **Charts** (click a run): scVI losses per epoch, `step_pct`, `eta_min`; metrics runs hold
  the final Task 1 numbers (e.g. `test/rare_f1/mean`), so baselines can be compared side by side.
- In MLflow, pick **Model training** (top left), not GenAI; ignore its "MLflow Assistant"
  chat (an AI helper we don't use).
- Turn tracking off for one command: `SCPROTO_TRACKING=0 python ...`. Data: `mlruns.db`
  (gitignored). Code: `evaluation/tracking.py`. Needs `pip install mlflow==3.18.0`.

Log files still work too: `python <script> ... > log 2>&1`, then `tail -f log` (lines appear
live; the cluster search prints one line per try).

---

## 0. Comparing two machines

Background and the full plan: [`reproducibility-plan.md`](reproducibility-plan.md). Evidence
from the Mac and step-by-step instructions: [`../repro/README.md`](../repro/README.md).

```
# hashes + summaries of one dataset's stage outputs -> repro/fingerprints/<dataset>/<machine>.json
python evaluation/fingerprint.py --run-dir runs/rare_cell_preservation/heart_cell_atlas --h5ad datasets/processed/heart_cell_atlas_hvg.h5ad --layer counts --machine <machine>
# two fingerprints, stage by stage; names the first input difference
python evaluation/compare_fingerprints.py repro/fingerprints/heart_cell_atlas/<a>.json repro/fingerprints/heart_cell_atlas/<b>.json
# two run folders or evidence packs: gene, split, graph, embedding, cluster and metric differences
python evaluation/compare_runs.py --a <folder> --b <folder>
# small committable copy of a run folder -> repro/evidence/<machine>/<dataset>/
python evaluation/make_evidence_pack.py --run-dir runs/rare_cell_preservation/heart_cell_atlas --h5ad datasets/processed/heart_cell_atlas_hvg.h5ad --machine <machine>
```

- **Reads only**; trains nothing. `fingerprint.py` recomputes one PCA (seconds).
- **Time:** under 1 min each on heart.

## 1. Dataset prep: raw file → clean, HVG-selected `.h5ad`

| dataset | command | download first? |
|---|---|---|
| heart_cell_atlas | `python datasets/scripts/prepare_scvi_builtin.py --dataset heart` | no, it downloads itself |
| pancreas | `python datasets/scripts/prepare.py --dataset pancreas` | yes, see `datasets/pancreas.md` |
| lung | `python datasets/scripts/prepare.py --dataset lung` | yes, see `datasets/lung.md` |
| pbmc_immune | `python datasets/scripts/prepare.py --dataset pbmc_immune` | yes, see `datasets/pbmc_immune.md` |
| hlca | `python datasets/scripts/prepare_hlca.py` | yes, see `datasets/hlca.md` |
| neurips_bmmc | `python datasets/scripts/prepare_neurips_bmmc.py` | yes, the curl command below |

On pancreas / lung / pbmc_immune, `prepare.py` drops `layers['counts']` because it holds
non-integer values. Add `--keep-nonint-counts` to keep it as estimated counts (e.g. so scVI can use
`--gene-likelihood nb`); results then carry that caveat.

Task 1 candidates downloaded 2026-11-22. Only the bone marrow one has a prepare script so far
(table above); the others are download-only commands. Each file goes in its own folder under `datasets/raw/`:

```
B=https://ftp.ncbi.nlm.nih.gov/geo/series
# NeurIPS 2021 bone marrow, CITE-seq part (GEO GSE194122), 616 MB
curl -L -o datasets/raw/neurips2021_bmmc/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad.gz \
  $B/GSE194nnn/GSE194122/suppl/GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad.gz
# Haber 2017 mouse intestine (GEO GSE92332), 16 MB + 18 MB
curl -L -o datasets/raw/haber2017_intestine/GSE92332_atlas_UMIcounts.txt.gz \
  $B/GSE92nnn/GSE92332/suppl/GSE92332_atlas_UMIcounts.txt.gz
curl -L -o datasets/raw/haber2017_intestine/GSE92332_SalmHelm_UMIcounts.txt.gz \
  $B/GSE92nnn/GSE92332/suppl/GSE92332_SalmHelm_UMIcounts.txt.gz
```

Lung fibrosis trio (Adams 2020 + Habermann 2020 + Vannan 2025, GEO, ~4.3 GB, downloaded
2026-11-28): download commands are in [`datasets/lung_fibrosis.md`](../datasets/lung_fibrosis.md).

Spatial tier-1 datasets for the discovery track (Vannan 2025 Xenium, Zeng 2023 STARmap PLUS,
Pentimalli 2025 CosMx NSCLC 3D, Cadinu 2024 MERFISH colitis; about 27 GB, see
[`roadmap.md`](roadmap.md) for why these four):

```
bash datasets/scripts/download_spatial_tier1.sh     # resumes broken downloads; writes datasets/raw/spatial_tier1.sha256
```

Tier-2 datasets fetched so far (6.5 GB; checksums in `datasets/sun2025_merfish_aging.md` and
`datasets/schott2024_openst_hnscc.md`):

```
mkdir -p datasets/raw/sun2025_merfish_aging datasets/raw/schott2024_openst_hnscc
curl -L --fail --retry 5 -C - -o datasets/raw/sun2025_merfish_aging/aging_coronal.h5ad \
  https://zenodo.org/api/records/13883177/files/aging_coronal.h5ad/content
curl -L --fail --retry 5 -C - -o datasets/raw/schott2024_openst_hnscc/GSE251926_metastatic_lymph_node_3d.h5ad.gz \
  https://ftp.ncbi.nlm.nih.gov/geo/series/GSE251nnn/GSE251926/suppl/GSE251926_metastatic_lymph_node_3d.h5ad.gz
gunzip -k datasets/raw/schott2024_openst_hnscc/GSE251926_metastatic_lymph_node_3d.h5ad.gz
python datasets/scripts/convert_sun.py       # ~3 min, adds distance to the nearest T cell / NSC
python datasets/scripts/convert_schott.py    # ~5 min, raw counts from layers['raw']
```

Yates 2025 esophageal adenocarcinoma, Xenium 5K (details: [`datasets/yates2025_eac.md`](../datasets/yates2025_eac.md)).
The matching snRNA-seq (Single Cell Portal SCP3028) needs a portal sign-in and is downloaded by hand.

```
mkdir -p datasets/raw/yates2025_eac && cd datasets/raw/yates2025_eac
curl -L --fail --retry 5 -C - -o Zenodo_upload.zip https://zenodo.org/api/records/15341263/files/Zenodo_upload.zip/content
unzip -q Zenodo_upload.zip && cd ../../..
python datasets/scripts/convert_yates.py     # ~2 min, raw counts from layers['counts']
R=results/spatial_discovery/yates2025_eac; H=datasets/processed/yates2025_eac/yates2025_eac_xenium.h5ad
python discovery/niche_ground_truth.py --h5ad $H --cell-type Cell_type --niche niche --patient patient --out $R/cellcharter_niche
python discovery/niche_ground_truth.py --h5ad $H --cell-type Cell_type --niche niche --patient patient \
  --rule combined-samples --min-patients 3 --min-delta 0.1 --out $R/cellcharter_niche_combined
```

Vannan 2025 Xenium, convert the R `.rds` to `.h5ad` (scripts from Mahmoud's `spatial-discovery`
branch). Needs R with SeuratObject; one-time setup in its own conda env (~10–15 min):

```
conda create -y -n r-convert -c conda-forge r-base r-seuratobject r-matrix
mkdir -p datasets/raw/vannan2025_xenium/HE_annotations
tar -xzf datasets/raw/vannan2025_xenium/GSE250346_HE_annotations.tar.gz -C datasets/raw/vannan2025_xenium/HE_annotations
conda run -n r-convert Rscript datasets/scripts/convert_vannan_step1.R   # ~10 min, ~6–8 GB RAM -> datasets/processed/vannan2025_xenium/from_rds/
# Windows: if this fails with "Rcpp.dll ... procedure could not be found", another program's DLLs on
# PATH clash. Run with a clean PATH instead (Git Bash):
#   E=~/miniconda3/envs/r-convert; PATH="$E/Library/bin:$E/Library/mingw-w64/bin:$E/lib/R/bin/x64:$E:/c/WINDOWS/system32:/c/WINDOWS" \
#     "$E/lib/R/bin/x64/Rscript.exe" datasets/scripts/convert_vannan_step1.R
python datasets/scripts/convert_vannan_step2.py                         # ~3 min -> vannan2025_xenium.h5ad + .json
```

Zeng 2023 STARmap PLUS Alzheimer's mouse (Zenodo 7332091, ~820 MB, 14 files; spatial pick 1 in
`docs/dataset-options.md`). Live progress (percent, speed, time left) with aria2c:

```
aria2c -i datasets/scripts/zeng2023_aria2.txt -d datasets/raw/zeng2023_starmap_ad -c -j 3 -x 4
```

`-c` resumes, `-j 3` = 3 files at once, `-x 4` = 4 connections per file. Skipped on purpose:
`expression_matrix_normalized.csv` (870 MB, not needed; we normalize ourselves) and the image zips (14.8 GB).

Then convert and run the first spatial checks (results explained in `datasets/zeng2023_starmap_ad.md`):

```
python datasets/scripts/convert_zeng.py      # ~8 min (reading the 800 MB CSV), -> datasets/processed/zeng2023_starmap_ad/
python spatial/zeng_niche_genes.py           # ~1 min, cells per type x plaque ring + niche genes
python spatial/zeng_niche_genes.py --shuffle # ~1 min, same with rings shuffled within each mouse (false-alarm count) -> .../niche_genes_shuffled/
python spatial/zeng_niche_genes.py --region Cortex  # ~30 s, cortex cells only (near and far from the same region) -> .../niche_genes_cortex/
python spatial/zeng_niche_examples.py        # ~30 s, numbers behind the first test, per-mouse single-cell alternative -> .../niche_examples/
python spatial/zeng_deseq2.py                # ~1 min, standard test: pseudobulk + DESeq2 (~ mouse + region + niche) -> .../deseq2/  (needs pip install pydeseq2==0.7.0)
python spatial/zeng_deseq2.py --shuffle      # ~1 min, same on shuffled rings (false alarms) -> .../deseq2_shuffled/
                                             #   -> results/spatial_metacells/zeng2023_starmap_ad/niche_genes/
python spatial/zeng_paper_sdeg.py            # ~30 s, the paper's own near-plaque test (SDEGs) -> .../paper_sdeg/
python spatial/zeng_paper_sdeg.py --shuffle  # ~30 s, same on shuffled distances (false-alarm count) -> .../paper_sdeg_shuffled/
python spatial/zeng_compare_tests.py         # seconds, paper's test vs shuffled vs ours -> .../paper_sdeg/compare_with_null_and_ours.csv
python spatial/zeng_paper_code_sdeg.py       # ~30 s, SDEGs exactly as the authors' code computes them -> .../paper_code_sdeg/
python spatial/zeng_paper_code_sdeg.py --shuffle   # ~30 s, same on shuffled distances -> .../paper_code_sdeg_shuffled/
# why counts differ from the paper (each ~15 s; options: --seed N, --max-peak-um 40, --dist-shift-um=-5): see datasets/zeng2023_starmap_ad.md 4.3
python spatial/zeng_batch_check.py           # ~1 min, batch effect between replicate mice -> .../batch_check/
python spatial/zeng_pca_check.py             # ~1 min, step 4: does PCA separate near from far cells -> .../pca_check/
python spatial/zeng_seacells.py              # ~12 min, SEACells per diseased mouse + near/far mixing scores -> .../seacells/
python spatial/zeng_seacells.py --score-only # seconds, re-score saved metacells (within mouse x region, DESeq2 genes) -> .../seacells/
python spatial/zeng_figures.py               # ~3 min, the 6 figures of datasets/zeng2023_starmap_ad.md -> .../figures/
python spatial/zeng_scvi.py                  # ~65 min CPU (100 epochs), one scVI on all mice (batch = mouse) + Leiden per diseased mouse at SEACells' cluster count; same scores + batch/disease-pull checks -> .../scvi/
python spatial/zeng_scvi.py --skip-train     # ~2 min, reuse saved scVI latent, redo Leiden + scoring -> .../scvi/
```
(The three `zeng_paper_sdeg` / `zeng_compare_tests` lines are the earlier attempt from the Methods
text; `zeng_paper_code_sdeg.py` replaces them.)
(Mac Studio: the step-1 script also runs with the system R and `SeuratObject` only; details in [`datasets/lung_fibrosis.md`](../datasets/lung_fibrosis.md). The Zeng files are also fetched by `download_spatial_tier1.sh` above.)


Moffitt 2018 MERFISH hypothalamus (Dryad doi:10.5061/dryad.8t8s248, 1.03 GB): the download is
**manual**, because Dryad blocks scripted downloads (it returns 401 or 403). Open
https://datadryad.org/dataset/doi:10.5061/dryad.8t8s248 in a browser, download
`Moffitt_and_Bambah-Mukku_et_al_merfish_all_cells.csv`, and save it to
`datasets/raw/moffitt2018_merfish/`.

- **Writes:** `datasets/processed/<name>_hvg.h5ad`, plus `<name>_hvg.run.json` (sha256 + run record).
- **Gene list:** if `datasets/frozen/<name>/genes.txt` exists (committed), it is used as is and
  gene selection is skipped, so every machine gets the same genes. The first run for a new
  dataset writes it: commit it. To recompute on purpose, add `--refresh-frozen`; it prints the
  added/removed genes, and the git diff is the change to review. Every later stage is then stale.
- **Re-run when:** the preprocessing code changes. Everything after it must then be re-run too.
- **Time:** not measured.

## 2. Evaluation setup: split, affinity graphs, cluster count

```
python evaluation/prepare_eval.py \
  --h5ad datasets/processed/heart_cell_atlas_hvg.h5ad \
  --batch-key donor --label-key cell_type --layer counts \
  --out-dir runs/rare_cell_preservation/heart_cell_atlas
```

- **Writes:** `affinity_train.npz`, `affinity_full.npz`, `affinity_config.json`, `cluster_config.json` into `--out-dir`.
- **Split:** read from the committed `datasets/frozen/<dataset>/split.csv` (`split.csv.gz` above
  100k cells). Only written if missing (commit it), or with `--refresh-split`, which also
  rebuilds the graphs. Baselines read the split from there too.
- **Skips** if those files already exist. Add `--force` to rebuild the graphs and cluster count (the split is kept). A rebuild makes every later stage stale.
- **Time:** not measured.

## 3. Baselines: one folder per method, `runs/<task>/<dataset>/<baseline>/`

**scVI** (local CPU/GPU):
```
python baselines/scvi_baseline.py \
  --h5ad datasets/processed/heart_cell_atlas_hvg.h5ad \
  --batch-key donor --label-key cell_type --layer counts \
  --out-dir runs/rare_cell_preservation/heart_cell_atlas/scvi
```
`--gene-likelihood` (default `auto`: `nb` for integer counts, else `normal`) forces a choice,
e.g. `--gene-likelihood nb` on a layer kept with `--keep-nonint-counts`.

On an Apple Silicon Mac, add `--accelerator mps` to train on the Metal GPU. Without it the run
uses CPU: scvi-tools turns `auto` into CPU on a Mac on purpose. `config.json` records
`accelerator` and `device_used`. Timings and the environment are in
[`docs/local-mac.md`](local-mac.md).

To run on Modal GPU instead, see the docstring of `baselines/scvi_modal.py`. The run record is
written on your machine, so Modal runs get one like local runs (`config.json` says `ran_on`).

**PCA + Leiden** (unintegrated control, ~5 min):
```
python baselines/pca_baseline.py \
  --h5ad datasets/processed/heart_cell_atlas_hvg.h5ad \
  --batch-key donor --label-key cell_type --layer counts \
  --out-dir runs/rare_cell_preservation/heart_cell_atlas/pca
```

**SEACells** (reads stage 2's split, affinity graphs and cluster count; run `prepare_eval.py` first; ~25 min):
```
python baselines/seacells_baseline.py \
  --h5ad datasets/processed/heart_cell_atlas_hvg.h5ad \
  --batch-key donor --label-key cell_type --layer counts \
  --out-dir runs/rare_cell_preservation/heart_cell_atlas/seacells
```

**Re-cluster only** (no retraining, e.g. after changing the cluster-count search; ~9 min):
```
python evaluation/recluster.py --run-dir runs/rare_cell_preservation/heart_cell_atlas/scvi
```

- **Writes:** `embedding.csv` (or `assignments.csv` for SEACells) and `config.json`.
- **Re-run when:** the method's code or its flags change. After any re-run or re-cluster, stage 4 is stale.

### 3b. Frozen baseline output: same clusters on every machine

Clusters recomputed on another machine do not match (heart PCA, Windows vs Mac: ARI 0.77). The
embedding differs in the last digits, but that is not the only cause: from an identical embedding
the neighbour graph differs (about 82% of cells get the same 15-neighbour list), and on an identical
graph Leiden with the same seed still gives different clusters (ARI 0.80). So the official machine
commits each baseline's output once, clusters included, and every machine scores that file.
Details: `evaluation/frozen_run.py`; evidence: `repro/evidence/windows/graph_leiden_check/`.

Only the committed cluster columns are the same everywhere. Clustering a frozen embedding again
(extra seeds, another resolution) will not match across machines.

```
# official machine, once per baseline, then commit datasets/frozen/<dataset>/baselines/<baseline>/
python evaluation/frozen_run.py freeze  --run-dir runs/rare_cell_preservation/heart_cell_atlas/pca
# any machine: how close is my own run to the frozen one (coordinates, neighbours, clusters)?
python evaluation/frozen_run.py check   --run-dir runs/rare_cell_preservation/heart_cell_atlas/pca
# any machine: put the frozen output into the run folder, then run stage 4 on it
python evaluation/frozen_run.py restore --run-dir runs/rare_cell_preservation/heart_cell_atlas/pca
```

- **Writes:** `freeze`: `embedding.csv.gz` (or `assignments.csv.gz`), `source_config.json`, `result.json`
  in `datasets/frozen/<dataset>/baselines/<baseline>/` (heart PCA: ~5 MB). `restore`: the run folder's
  `embedding.csv` (or `assignments.csv`); the machine's own output is kept as `embedding.local.csv`
  (or `assignments.local.csv`), and `config.json` gets a `frozen_run` entry with the file's sha256.
- **`check` result:** `IDENTICAL`, `WITHIN TOLERANCE` (coordinates within `--tol`, default 0.01, and
  99% of cells with the same 15 neighbours) or `DIFFERENT` (exit code 1). After a `restore`, `check`
  compares the kept `.local.csv`; if there is none, it prints `SAME FILE` (nothing of this machine's
  own to compare). SEACells has no coordinates, so any cluster difference is `DIFFERENT`.
- **Replace a frozen result on purpose:** `freeze --replace`, then commit the diff. Needed after the
  gene list or split changes; `restore` stops if they no longer match.
- **Time:** seconds each on heart.

## 4. Metrics: score each baseline (~45 s per baseline)

```
python evaluation/compute_metrics.py --baseline pca \
  --embedding runs/rare_cell_preservation/heart_cell_atlas/pca/embedding.csv \
  --affinity-dir runs/rare_cell_preservation/heart_cell_atlas \
  --label-key cell_type --batch-key donor
```
Change `--baseline` and `--embedding` for scvi, seacells, and so on.

- **Writes:** `<run>/metrics/` (official rare rule).
- **What-if copy:** add `--rare-rule std` (or `fixed`). This writes to `<run>/metrics__rare-<rule>/` and leaves the official numbers alone.
- **Other label set** (no retraining, same embedding and clusters), e.g. heart's 65 fine `cell_states`:
  add `--label-key cell_states --labels-from datasets/processed/heart_cell_atlas_hvg.h5ad`.
  This reads the labels from the processed file by cell ID and writes to `<run>/metrics__label-cell_states/`.
  Tables: `python evaluation/build_results.py --task rare_cell_preservation --metrics-subdir metrics__label-cell_states`
  writes `results/rare_cell_preservation/whatif_label-cell_states/`.
- **Re-run when:** stage 3 output or the metric code changes.

## 5. Results: tables + figures (~20 s)

```
python evaluation/build_results.py --task rare_cell_preservation
# what-if version:
python evaluation/build_results.py --task rare_cell_preservation --metrics-subdir metrics__rare-std
```

- **Writes:** `results/<task>/official/` (or `whatif_rare-<rule>/`): `tables.md`, `figures/`, `data/*.csv`, `run.json`.
- `tables.md` is generated, so never hand-edit it. The verdict is written by hand in `results/<task>.md`.
- **Refuses** if any run feeding the tables (metrics, baseline, shared graph, cluster count)
  was made from uncommitted code or has no run record. It lists each one; commit, re-run those
  stages, build again. `--allow-dirty` builds anyway, for throwaway checks only.
- **Sanity test** (synthetic data, no real runs needed): `python tests/check_build_results.py`

## 6. Spatial discovery: niche ground truth per dataset (~1 min)

Which cell types change expression by niche, tested across patients, with no metacell method
involved. Method and flags: the docstring of `discovery/niche_ground_truth.py`. Plan:
[`roadmap.md`](roadmap.md).

```
H=datasets/processed/vannan2025_xenium/vannan2025_xenium.h5ad
R=results/spatial_discovery/vannan2025_xenium
# niche = pathologist H&E regions (independent of expression; the label to trust)
python discovery/niche_ground_truth.py --h5ad $H --cell-type final_CT --niche path_region --patient patient --out $R/pathologist_region
# niche = the paper's transcript-based niches (for comparison; shows neighbour-transcript spillover)
python discovery/niche_ground_truth.py --h5ad $H --cell-type final_CT --niche TNiche --patient patient --out $R/TNiche
```

Datasets with fewer than 5 patients use `--rule every-sample` (significant with the same sign
in every sample; a replication rule, see the docstring):

```
# Zeng 2023 Alzheimer's model: niche = distance ring around the nearest plaque, 4 diseased mice
python datasets/scripts/convert_zeng.py             # ~1 min, CSVs -> datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad
python discovery/niche_ground_truth.py --h5ad datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad \
  --cell-type top_level_cell_type --niche plaque_ring --patient label --exclude-niche "" \
  --rule every-sample --min-patients 4 --min-cells 10 --out results/spatial_discovery/zeng2023_starmap_ad/plaque_ring
# same, combined over the 4 mice (sparse data: no single mouse passes alone), smaller effect floor
python discovery/niche_ground_truth.py --h5ad datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad \
  --cell-type top_level_cell_type --niche plaque_ring --patient label --exclude-niche "" \
  --rule combined-samples --min-patients 4 --min-cells 10 --min-delta 0.1 --out results/spatial_discovery/zeng2023_starmap_ad/plaque_ring_combined
# Pentimalli 2025 NSCLC: 4 labelled serial sections of ONE tumor (sections are not independent)
python discovery/niche_ground_truth.py --h5ad datasets/raw/pentimalli2025_nsclc3d/preprocessed_objects/preprocessed_objects/cosmx.h5ad \
  --cell-type celltypes --niche niches_3D --patient section --exclude-niche Excluded \
  --rule every-sample --min-patients 4 --out results/spatial_discovery/pentimalli2025_nsclc3d/niches_3D
```

```
# Cadinu 2024 colitis (manual Dryad download first, see datasets/cadinu2024_colitis.md)
python datasets/scripts/convert_cadinu.py           # ~2 min -> datasets/processed/cadinu2024_colitis/cadinu2024_colitis.h5ad
C=datasets/processed/cadinu2024_colitis/cadinu2024_colitis.h5ad
python discovery/niche_ground_truth.py --h5ad $C --cell-type Tier1 --niche Leiden_neigh --patient Mouse_ID --exclude-niche others --out results/spatial_discovery/cadinu2024_colitis/Tier1_by_neighbourhood
python discovery/niche_ground_truth.py --h5ad $C --cell-type Tier3 --niche Leiden_neigh --patient Mouse_ID --exclude-niche others --out results/spatial_discovery/cadinu2024_colitis/Tier3_by_neighbourhood
# NSCLC, the paper's EMT niche (inside vs outside)
python discovery/niche_ground_truth.py --h5ad datasets/raw/pentimalli2025_nsclc3d/preprocessed_objects/preprocessed_objects/cosmx.h5ad \
  --cell-type celltypes --niche EMT_niche --patient section --exclude-niche __none__ \
  --rule every-sample --min-patients 4 --out results/spatial_discovery/pentimalli2025_nsclc3d/EMT_niche
# Vannan, the paper's cell-composition niches
python discovery/niche_ground_truth.py --h5ad $H --cell-type final_CT --niche CNiche --patient patient --out $R/CNiche
```

- **Writes:** `pairs.csv` (one row per cell type x niche), `genes.csv`, `run.json`.
- **Re-run when:** the `.h5ad` or the script changes.

Matched comparisons (`--stratify`) and pooling over cell types (`--cell-type __all__`), as used
for the Sun 2025 proximity effects (near a T cell or a neural stem cell, matched on subregion):

```
S=datasets/processed/sun2025_merfish_aging/sun2025_aging_coronal.h5ad
R=results/spatial_discovery/sun2025_merfish_aging
for n in T_cell NSC; do
  # per cell type, matched on subregion
  python discovery/niche_ground_truth.py --h5ad $S --cell-type celltype --niche ${n}_ring --patient mouse_id \
    --stratify subregion --exclude-niche "" --rule combined-samples --min-patients 5 --min-cells 5 --min-delta 0.1 \
    --out $R/${n}_ring_by_cell_type
  # all cell types pooled, matched on subregion and cell type, across-mouse test, small effect floor
  python discovery/niche_ground_truth.py --h5ad $S --cell-type __all__ --niche ${n}_ring --patient mouse_id \
    --stratify subregion celltype --exclude-niche "" --rule across-patients --min-patients 10 --min-cells 3 \
    --min-delta 0.01 --out $R/${n}_ring_all_cell_types_pooled
done
```

## 7. Spatial discovery: do expression-only groups mix niches? (~1-2 min per sample)

A first look on one sample, not a benchmark: Leiden groups of about 75 cells on expression PCA
and on BANKSY embeddings, scored by how often same-type cells from the same niche share a group
(lift over chance), with a coordinate-shuffle null. Details: docstring of
`discovery/niche_mixing_check.py`.

```
python discovery/niche_mixing_check.py --h5ad datasets/raw/pentimalli2025_nsclc3d/preprocessed_objects/preprocessed_objects/cosmx.h5ad \
  --cell-type celltypes --niche niches_3D --sample-col section --sample section_28 --exclude-niche Excluded \
  --truth-pairs results/spatial_discovery/pentimalli2025_nsclc3d/niches_3D/pairs.csv --shuffle-null \
  --out results/spatial_discovery/pentimalli2025_nsclc3d/niche_mixing_section_28
python discovery/niche_mixing_check.py --h5ad datasets/processed/vannan2025_xenium/vannan2025_xenium.h5ad \
  --cell-type final_CT --niche path_region --sample-col sample --sample VUILD106MA \
  --truth-pairs results/spatial_discovery/vannan2025_xenium/pathologist_region/pairs.csv --shuffle-null \
  --out results/spatial_discovery/vannan2025_xenium/niche_mixing_VUILD106MA      # also run for VUILD110LA
```

- **Writes:** `summary.csv` (one row per method), `per_pair.csv`, `run.json`.

SEACells on the same sample (expression only), scored with the same measure:

```
python discovery/seacells_one_sample.py --h5ad datasets/raw/pentimalli2025_nsclc3d/preprocessed_objects/preprocessed_objects/cosmx.h5ad \
  --sample-col section --sample section_28 --out runs/spatial_discovery/pentimalli2025_nsclc3d/seacells_section_28
# then add to the niche_mixing_check.py command above:
#   --extra-groups "SEACells (expression PCA)=runs/spatial_discovery/pentimalli2025_nsclc3d/seacells_section_28/assignments.csv"
# SEACells on the BANKSY 0.8 embedding (3.4 h): add --banksy-lam 0.8 --max-iter 100 and --out .../seacells_banksy08_section_28
```

scVIVA on the same sample (about 30 min on CPU per run), real and shuffled coordinates:

```
python discovery/scviva_one_sample.py --h5ad datasets/raw/pentimalli2025_nsclc3d/preprocessed_objects/preprocessed_objects/cosmx.h5ad \
  --cell-type celltypes --sample-col section --sample section_28 --out runs/spatial_discovery/pentimalli2025_nsclc3d/scviva_section_28
# same with --shuffle-coords and --out .../scviva_section_28_shuffled; then pass both to --extra-groups
```

## 8. Spatial discovery: per-cell spillover check on the gene hits (~1-3 min per dataset)

Re-tests every hit in a `genes.csv` from section 6 with cells matched on the gene's level in
neighbouring cells of other types. Details: docstring of `discovery/spillover_check.py`.

```
python discovery/spillover_check.py --h5ad datasets/processed/vannan2025_xenium/vannan2025_xenium.h5ad \
  --cell-type final_CT --niche path_region --patient patient --sample-col sample \
  --hits results/spatial_discovery/vannan2025_xenium/pathologist_region/genes.csv
# other datasets: same flags as their section-6 command, plus
#   NSCLC   --sample-col section     Zeng   --sample-col label     colitis   --sample-col Slice_ID
```

- **Writes:** `genes_spillover_checked.csv` and `spillover_check.json` next to the hits file.

## Published-findings control lists

`discovery/controls/<dataset>.csv` and `.md`: what each paper reported about niche-dependent
cell states, written from the paper text only, before looking at any analysis output. Not
generated by a script; edit by hand when a supplementary table or figure is read.

## 9. Spatial discovery without niche labels: states from any method's groups

Takes any `assignments.csv` (cell_id, group) and treats each (cell type, group) as a candidate
state: genes against the rest of the cell type, spillover check, then independent evidence
(spatial lift, patient spread, condition and label enrichment). Docstrings: `discovery/make_groups.py`,
`discovery/state_summary.py`. Reference groupings until the metacell methods provide theirs:

```
Z=datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad
for m in pca banksy; do
  G=runs/spatial_discovery/zeng2023_starmap_ad/groups_${m}_400
  O=results/spatial_discovery/zeng2023_starmap_ad/states_${m}_400
  python discovery/make_groups.py --h5ad $Z --sample-col label --method $m --lam 0.2 --cells-per-group 400 --out $G
  python discovery/niche_ground_truth.py --h5ad $Z --cell-type top_level_cell_type --niche group --niche-csv $G/assignments.csv \
    --patient label --exclude-niche __none__ --rule combined-samples --min-patients 3 --min-cells 10 --min-delta 0.15 --out $O
  python discovery/spillover_check.py --h5ad $Z --cell-type top_level_cell_type --niche group --niche-csv $G/assignments.csv \
    --patient label --sample-col label --exclude-niche __none__ --min-cells 10 --min-bin 3 --hits $O/genes.csv
  python discovery/state_summary.py --h5ad $Z --groups $G/assignments.csv --cell-type top_level_cell_type --sample-col label \
    --patient label --condition group --enrich plaque_ring region sub_level_cell_type \
    --pairs $O/pairs.csv --spill $O/genes_spillover_checked.csv --out $O
done
```

Same chain on the other datasets, with these differences:
- Vannan (1.6M cells): `--cells-per-group 2000`; `--cell-type final_CT --patient patient --sample-col sample`;
  default rule; `--condition disease_status --enrich path_region CNiche sample_affect --min-cells 100`.
- Schott (whole transcriptome): `make_groups.py --n-hvg 3000 --cells-per-group 2000`;
  `niche_ground_truth.py --min-gene-frac 0.01 --min-patients 6`; `--cell-type annotation --patient section --sample-col section`.

- **Writes:** `runs/spatial_discovery/<dataset>/groups_*/assignments.csv` (git-ignored) and
  `results/spatial_discovery/<dataset>/states_*/` (`states.csv`, `pairs.csv`, `genes.csv`, `genes_spillover_checked.csv`).

## 10. Planted niche effect: detection curves (~15 min per sample)

```
python discovery/planted_effect.py --h5ad datasets/raw/pentimalli2025_nsclc3d/preprocessed_objects/preprocessed_objects/cosmx.h5ad \
  --cell-type celltypes --sample-col section --sample section_28 \
  --out results/spatial_discovery/pentimalli2025_nsclc3d/planted_effect_section_28
# add --write-planted runs/spatial_discovery/pentimalli2025_nsclc3d/planted_section_28 to save the
# planted AnnData files for a method that has to be trained on them
```

- **Writes:** `curve.csv` (one row per lfc x number of genes x seed x grouping), `summary.csv`, `run.json`.


## 11. Niche signal kept: one score for every method's groups (~1-3 min per sample)

How much of the ground-truth niche gene signal survives when cells are replaced by their group's
mean, with floor and ceiling reference rows. Method and columns: the docstring of
`discovery/signal_kept.py` (it generalizes `spatial/zeng_metacell_score.py`).

Zeng (ground truth = `spatial/zeng_deseq2.py`; comparisons listed in `discovery/controls/`):

```
Z=datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad; R=runs/spatial_discovery/zeng2023_starmap_ad
# reference groupings per diseased mouse (m = the four `label` values), about 75 cells per group
python discovery/make_groups.py --h5ad $Z --sample-col label --samples $m --method pca --out $R/ref75_pca_$m
python discovery/make_groups.py --h5ad $Z --sample-col label --samples $m --method banksy --lam 0.2 --out $R/ref75_banksy0.2_$m   # also 0.8
python spatial/zeng_seacells.py        # ~4 min on the Mac Studio; assignments in runs/spatial_metacells/.../seacells/
                                       # (it rewrites results/spatial_metacells/.../seacells/: restore those with git checkout if the rerun is on another machine)
python discovery/scviva_one_sample.py --h5ad $Z --cell-type top_level_cell_type --sample-col label --sample $m --out $R/scviva_$m
python discovery/signal_kept.py --h5ad $Z --keep group=disease \
  --comparisons discovery/controls/zeng2023_signal_kept_comparisons.csv \
  --genes results/spatial_metacells/zeng2023_starmap_ad/deseq2/genes.csv \
  --niche plaque_ring --strata label region_merged --sample-col label --purity-col top_level_cell_type \
  --groups "Leiden on expression PCA=$R/ref75_pca_<mouse1>/assignments.csv+$R/ref75_pca_<mouse2>/assignments.csv+..." \
           "SEACells on expression=runs/spatial_metacells/zeng2023_starmap_ad/seacells/assignments.csv" \
  --out results/spatial_discovery/zeng2023_starmap_ad/signal_kept
```

Datasets whose ground truth comes from `niche_ground_truth.py` (section 6): first write the two
input tables, then score one sample at a time.

```
python discovery/signal_kept_inputs.py --truth results/spatial_discovery/pentimalli2025_nsclc3d/niches_3D \
  --h5ad $H --cell-type celltypes --niche niches_3D --exclude-niche Excluded
python discovery/signal_kept.py --h5ad $H --keep section=section_28 \
  --comparisons results/spatial_discovery/pentimalli2025_nsclc3d/niches_3D/signal_kept_comparisons.csv \
  --genes results/spatial_discovery/pentimalli2025_nsclc3d/niches_3D/signal_kept_genes.csv \
  --niche niches_3D --strata section --sample-col section --purity-col celltypes --min-near 30 --min-far 30 \
  --groups "NAME=<assignments.csv>" ... --out results/spatial_discovery/pentimalli2025_nsclc3d/signal_kept_section_28
```

Same on Vannan (`--truth .../pathologist_region --cell-type final_CT --niche path_region`, `--keep sample=VUILD106MA`,
`--strata sample --sample-col sample --purity-col final_CT`) and Yates
(`--truth .../cellcharter_niche_combined --cell-type Cell_type --niche niche`, `--keep patient=P13`).

- **Writes:** `summary.csv` (method x comparison), `by_stratum.csv`, `methods.csv` (groups, size, purity), `run.json`.
