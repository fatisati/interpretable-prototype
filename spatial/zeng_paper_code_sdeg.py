"""Zeng 2023: near-plaque genes ("SDEGs") exactly as the authors' code computes them.

Source: github.com/wanglab-broad/mAD-analysis (commit 4948a99), file
R/AD_DataProcess_rerun.Rmd, sections "Gene Clustering" (all-cell SDEGs, the paper's 49 / 76
genes) and the cell-type block that writes "Sep04_cell_type_SDEG.xlsx" (Micro/Astro/Oligo
SDEGs), plus R/func/AD_FunctionDefinition.R::ad_s_gene_cl (gene prefilter). The paper's
Methods text differs from this code in several places; the code is followed here.

A. All cells ("13mo" and "8mo" lists; Fig. 7):
  1. Genes: expressed (count > 0) in > 5% of cells of at least one diseased mouse.
  2. Data: their "scaled" assay (log-normalized, then z-scored per gene). The test is
     rank-based per gene, so we use log-normalized data (scanpy normalize_total + log1p),
     which gives the same ranks.
  3. Mean per interval 10/20/30/40 um and >40 (= their "50um" + "other"), per age, the 2 mice
     of that age pooled. Rows (gene x age) stacked, row z-scored, K-means 6 (25 starts).
  4. A cluster's peak = interval with the largest summed mean over its genes, looking only at
     the first four intervals (0-40 um; ">40" can never be the peak).
  5. Test: cells (of that age) in the cluster's peak interval vs all other cells of that age,
     one-sided Wilcoxon rank-sum. Holm correction within each age (R's p.adjust default).
  6. SDEG = cluster peak within 0-30 um and Holm P < 0.05.

B. Cell types (Micro, Astro, Oligo; Supplementary Table 4):
  1. All genes, raw counts, all 4 diseased mice pooled (the code's "13mo" block concatenates
     both ages' samples).
  2. A gene's peak = the interval (0-10, 10-20 or 20-30 um) whose mean is strictly higher than
     the other four; otherwise (peak at 30-40, >40, or a tie) the gene is not tested.
  3. Test: cells of the type in the peak interval vs all other cells of the type, one-sided
     Wilcoxon. SDEG = raw P < 0.05 (no correction). Astro and Oligo: peak 0-10 um not allowed.
  4. "Figure" subset (their heatmaps): P < 0.01, and the gene must pass an ambient-RNA filter:
     max count in any cell >= 4, detected in > 15% of the cells of at least one sub-type of
     that type, and in < 85% of all other cells (13-month diseased mice, as in the code).

Differences we cannot remove: they assign rings by growing the plaque mask from the image;
we use centroid distance minus plaque radius (datasets/scripts/convert_zeng.py).

Run from the repo root:
    python spatial/zeng_paper_code_sdeg.py
    python spatial/zeng_paper_code_sdeg.py --shuffle   # distances shuffled within each mouse (false alarms)
    python spatial/zeng_paper_code_sdeg.py --seed 1    # K-means seed sensitivity (any seed)
    python spatial/zeng_paper_code_sdeg.py --max-peak-um 40   # also keep clusters peaking at 30-40 um
Output: results/spatial_metacells/zeng2023_starmap_ad/paper_code_sdeg/ (or ..._shuffled/)
"""
import argparse
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from evaluation.run_record import record_run  # noqa: E402
import tracking  # noqa: E402  live progress page: python evaluation/dashboard.py

ap = argparse.ArgumentParser()
ap.add_argument("--shuffle", action="store_true")
ap.add_argument("--seed", type=int, default=2021, help="K-means seed (theirs: set.seed(2021) in R)")
ap.add_argument("--max-peak-um", type=int, default=30, choices=[30, 40],
                help="all-cell SDEGs: allow clusters peaking up to 30 um (paper text) or 40 um "
                     "(their Venn code keeps 4 clusters, which may include one peaking at 30-40)")
ap.add_argument("--dist-shift-um", type=float, default=0.0,
                help="add this many um to every distance (tests how sensitive counts are to ring drawing)")
args = ap.parse_args()
H5AD = Path("datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad")
tag = ("_shuffled" if args.shuffle else "") + (f"_seed{args.seed}" if args.seed != 2021 else "")       + ("_peak40" if args.max_peak_um == 40 else "")       + (f"_shift{args.dist_shift_um:+g}" if args.dist_shift_um else "")
OUT = Path("results/spatial_metacells/zeng2023_starmap_ad/paper_code_sdeg" + tag)
OUT.mkdir(parents=True, exist_ok=True)
IV = ["0-10", "10-20", "20-30", "30-40", ">40"]
SEED = args.seed

t0 = time.time()
def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}")

def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    adj = np.maximum.accumulate(p[o] * (n - np.arange(n)))
    out = np.empty(n); out[o] = np.minimum(adj, 1)
    return out

def ranksum_greater(A, B):
    """One-sided Wilcoxon rank-sum per column (A higher than B)."""
    return np.nan_to_num(stats.mannwhitneyu(A, B, alternative="greater", axis=0).pvalue, nan=1.0)

tracking.start(OUT, kind="analysis", params=dict(shuffle=args.shuffle, seed=SEED),
               stages=["load", "all cells", "cell types"])
log("loading")
a = ad.read_h5ad(H5AD)
X = sp.csr_matrix(a.X).astype(np.float64)
genes = np.array(a.var_names)
obs = a.obs
labels = obs["label"].astype(str).to_numpy()
dis = obs["group"].astype(str).eq("disease").to_numpy()
age = obs["time"].astype(str).to_numpy()
dist = np.clip(obs["plaque_dist_um"].to_numpy(dtype=float) + args.dist_shift_um, 0, None)
iv = np.where(np.isnan(dist), "", pd.cut(dist, [-0.001, 10, 20, 30, 40, np.inf], labels=IV).astype(str))
if args.shuffle:
    rng = np.random.default_rng(0)
    for lab in np.unique(labels[dis]):
        i = np.where(labels == lab)[0]
        iv[i] = rng.permutation(iv[i])

lib = np.asarray(X.sum(1)).ravel()
L = sp.diags(np.median(lib) / np.maximum(lib, 1)) @ X      # scanpy normalize_total default target = median
L = L.tocsr(); L.data = np.log1p(L.data)

# ---------- A. all cells ----------
tracking.stage("all cells")
expressed_any = np.zeros(len(genes), bool)
for lab in np.unique(labels[dis]):
    m = labels == lab
    expressed_any |= np.asarray((X[m] > 0).sum(0)).ravel() > 0.05 * m.sum()
gi = np.where(expressed_any)[0]
ages = ["8months", "13months"]
means = {}
for ag in ages:
    m = dis & (age == ag)
    sub = L[m][:, gi]
    means[ag] = np.vstack([np.asarray(sub[iv[m] == k].mean(0)).ravel() for k in IV]).T   # genes x 5
M = np.vstack([means[ag] for ag in ages])
sd = M.std(1, ddof=1, keepdims=True)
Z = np.where(sd > 0, (M - M.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1), 0)
km = KMeans(6, n_init=25, max_iter=100, random_state=SEED).fit(Z)
peak_of_cluster = {c: int(np.argmax(M[km.labels_ == c][:, :4].sum(0))) for c in range(6)}
rows_all = []
for n_age, ag in enumerate(ages):
    m = dis & (age == ag)
    cl = km.labels_[n_age * len(gi):(n_age + 1) * len(gi)]
    pk = np.array([peak_of_cluster[c] for c in cl])
    dense = L[m][:, gi].toarray(); ivm = iv[m]
    p = np.ones(len(gi))
    for k in range(4):
        sel = np.where(pk == k)[0]
        if len(sel):
            inside = ivm == IV[k]
            p[sel] = ranksum_greater(dense[inside][:, sel], dense[~inside][:, sel])
    padj = holm(p)
    sdeg = (pk <= (2 if args.max_peak_um == 30 else 3)) & (padj < 0.05)
    log(f"all cells {ag}: {len(gi)} genes tested, {int(sdeg.sum())} SDEGs")
    for j in np.where(sdeg)[0]:
        rows_all.append(dict(age=ag, gene=genes[gi[j]], cluster=int(cl[j]), cluster_peak=IV[pk[j]],
                             p=float(p[j]), p_holm=float(padj[j]),
                             **{f"mean_{k}": round(float(means[ag][j, n]), 4) for n, k in enumerate(IV)}))
all_df = pd.DataFrame(rows_all)
all_df.to_csv(OUT / "sdeg_all_cells.csv", index=False)

# ---------- B. cell types ----------
tracking.stage("cell types")
top = obs["top_level_cell_type"].astype(str).to_numpy()
subl = obs["sub_level_cell_type"].astype(str).to_numpy()
maxc = np.asarray(X.max(0).todense()).ravel()
rows_ct = []
for t in ["Micro", "Astro", "Oligo"]:
    m = dis & (top == t)
    dense = X[m].toarray(); ivm = iv[m]
    Mt = np.vstack([dense[ivm == k].mean(0) for k in IV]).T
    order = np.argsort(-Mt, axis=1)
    strict = Mt[np.arange(len(genes)), order[:, 0]] > Mt[np.arange(len(genes)), order[:, 1]]
    pk = np.where(strict, order[:, 0], 4)
    p = np.ones(len(genes))
    for k in range(4):
        sel = np.where(pk == k)[0]
        if len(sel):
            inside = ivm == IV[k]
            p[sel] = ranksum_greater(dense[inside][:, sel], dense[~inside][:, sel])
    allowed = pk <= 2 if t == "Micro" else (pk >= 1) & (pk <= 2)   # their max_int 1-3 only
    sdeg = (p < 0.05) & allowed
    # ambient filter for the figure subset (13-month diseased mice)
    m13 = dis & (age == "13months")
    amb = np.zeros(len(genes), bool)
    for s in sorted(set(subl[m & (age == "13months")])):
        a_in = m13 & (subl == s); a_out = m13 & (subl != s)
        amb |= ((np.asarray((X[a_in] > 0).mean(0)).ravel() > 0.15)
                & (np.asarray((X[a_out] > 0).mean(0)).ravel() < 0.85) & (maxc >= 4))
    fig = sdeg & (p < 0.01) & amb
    log(f"{t}: {int(sdeg.sum())} SDEGs (P < 0.05), {int(fig.sum())} in the figure subset")
    for j in np.where(sdeg)[0]:
        rows_ct.append(dict(cell_type=t, gene=genes[j], peak=IV[pk[j]], p=float(p[j]), figure_subset=bool(fig[j]),
                            **{f"mean_{k}": round(float(Mt[j, n]), 4) for n, k in enumerate(IV)}))
ct_df = pd.DataFrame(rows_ct)
ct_df.to_csv(OUT / "sdeg_cell_types.csv", index=False)

summary = {
    "input": str(H5AD), "shuffled": args.shuffle, "authors_code": "github.com/wanglab-broad/mAD-analysis@4948a99",
    "all_cells_sdegs": all_df.groupby("age").size().to_dict() if len(all_df) else {},
    "all_cells_shared_8_and_13": int(len(set(all_df.gene[all_df.age == "8months"]) & set(all_df.gene[all_df.age == "13months"]))) if len(all_df) else 0,
    "paper_reports_all_cells": {"8months": 49, "13months": 76, "shared": 36},
    "cell_type_sdegs": ct_df.groupby("cell_type").size().to_dict() if len(ct_df) else {},
    "cell_type_figure_subset": ct_df[ct_df.figure_subset].groupby("cell_type").size().to_dict() if len(ct_df) else {},
    "environment": {"python": sys.version.split()[0],
                    **{m: version(m) for m in ("anndata", "numpy", "pandas", "scipy", "scikit-learn")}},
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
record_run(OUT / "summary.json")
log("done")
print(json.dumps({k: v for k, v in summary.items() if k != "environment"}, indent=2))
