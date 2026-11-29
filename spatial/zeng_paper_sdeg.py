"""Zeng 2023 Alzheimer's mouse: the paper's own near-plaque gene test ("SDEGs"), re-implemented.

From the paper's Methods ("Differential expression analysis", "SDEGs analysis"), as far as the
text allows:
  1. Normalize per sample (= per mouse): counts / (median total counts per cell in that sample)
     x (mean over samples of those medians); then log2(x + 1).
  2. Per gene, mean normalized expression in 5 distance intervals: 0-10, 10-20, 20-30, 30-40,
     >40 um. Separately for the 8-month and the 13-month diseased samples (2 mice pooled each).
  3. K-means, 6 clusters, on the gene x interval matrix (row z-scores, as their heatmaps show).
  4. Test per gene: cells in the gene's highest interval vs all other cells, Wilcoxon,
     one-sided (higher). BH-adjusted P < 0.05 for all cells; plain P < 0.05 for cell types
     (the paper uses adjusted P for the all-cell SDEGs and "Wilcoxon P < 0.05" for cell types).
  5. SDEG = gene in a K-means cluster whose average profile peaks within 0-30 um (their
     "clusters 1-3") and passes the test. Cell-type filters from the paper: microglia genes
     peaking at 20-30 um are dropped; astrocyte and oligodendrocyte genes peaking at 0-10 um
     are dropped.

Gaps in the text, and what we chose:
  - "Wilcoxon signed-rank test" is written, but the comparison (cells inside vs outside an
    interval) has no pairs, so we use the rank-sum test (same as their DE section's FindMarkers).
  - Their K-means cluster numbers 1-3 are defined by where the cluster peaks; we label a
    cluster "near" if its centroid's highest interval is 0-10, 10-20 or 20-30.
  - Whether the gene's own peak must also be within 0-30 um is not stated; we require it.
  - Distance: they grow the plaque mask; we use centroid distance minus plaque radius
    (datasets/scripts/convert_zeng.py).
  - No minimum-expression filter is stated for SDEGs; we drop genes with zero counts in a group.

Groups: all cells, Micro, Astro, Oligo (the paper's), plus an extension that is ours, not the
paper's: the sub-level types Micro1, Micro2, Micro3, Astro1, Astro2, Astro3 (does the niche
change cells inside the authors' own clusters?).

Run from the repo root (input made by datasets/scripts/convert_zeng.py):
    python spatial/zeng_paper_sdeg.py
    python spatial/zeng_paper_sdeg.py --shuffle   # null: distances shuffled among cells of the same
                                                  # mouse, so any SDEG found is a false alarm
Output: results/spatial_metacells/zeng2023_starmap_ad/paper_sdeg/ (or paper_sdeg_shuffled/)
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

H5AD = Path("datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad")
ap = argparse.ArgumentParser()
ap.add_argument("--shuffle", action="store_true")
args = ap.parse_args()
OUT = Path("results/spatial_metacells/zeng2023_starmap_ad/paper_sdeg" + ("_shuffled" if args.shuffle else ""))
OUT.mkdir(parents=True, exist_ok=True)

INTERVALS = ["0-10", "10-20", "20-30", "30-40", ">40"]
NEAR = {"0-10", "10-20", "20-30"}
K = 6
SEED = 0
GROUPS = [("all", None, None), ("Micro", "top_level_cell_type", "Micro"),
          ("Astro", "top_level_cell_type", "Astro"), ("Oligo", "top_level_cell_type", "Oligo"),
          ("Micro1", "sub_level_cell_type", "Micro1"), ("Micro2", "sub_level_cell_type", "Micro2"),
          ("Micro3", "sub_level_cell_type", "Micro3"), ("Astro1", "sub_level_cell_type", "Astro1"),
          ("Astro2", "sub_level_cell_type", "Astro2"), ("Astro3", "sub_level_cell_type", "Astro3")]
DROP_PEAK = {"Micro": {"20-30"}, "Astro": {"0-10"}, "Oligo": {"0-10"}}  # paper's cell-type filters

t0 = time.time()
def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}")

tracking.start(OUT, kind="analysis", params=dict(k=K, seed=SEED, shuffle=args.shuffle), stages=["load", "sdeg"])
log("loading")
a = ad.read_h5ad(H5AD)
X = sp.csr_matrix(a.X).astype(np.float64)
genes = np.array(a.var_names)
obs = a.obs
lib = np.asarray(X.sum(1)).ravel()
labels = obs["label"].astype(str).to_numpy()

# step 1: per-sample median scaling, log2(x + 1)
med = pd.Series(lib).groupby(labels).median()
scale = med.mean()
f = scale / med.reindex(labels).to_numpy()
N = sp.diags(f) @ X
N = N.tocsr()
N.data = np.log2(N.data + 1)

dist = obs["plaque_dist_um"].to_numpy(dtype=float)
interval = pd.cut(dist, [-0.001, 10, 20, 30, 40, np.inf], labels=INTERVALS).astype(object)
interval = np.where(np.isnan(dist), "", interval).astype(str)
age = obs["time"].astype(str).to_numpy()
dis = obs["group"].astype(str).eq("disease").to_numpy()
if args.shuffle:
    rng = np.random.default_rng(SEED)
    for lab in np.unique(labels[dis]):
        i = np.where(labels == lab)[0]
        interval[i] = rng.permutation(interval[i])

tracking.stage("sdeg")
rows, counts = [], []
jobs = [(g, ag) for g in GROUPS for ag in ["8months", "13months"]]
for j, ((name, col, val), ag) in enumerate(jobs):
    tracking.progress(j, len(jobs))
    m = dis & (age == ag)
    if col is not None:
        m &= obs[col].astype(str).to_numpy() == val
    idx = np.where(m)[0]
    iv = interval[idx]
    n_per = {k: int((iv == k).sum()) for k in INTERVALS}
    counts.append(dict(group=name, age=ag, **n_per))
    if min(n_per.values()) < 5:
        log(f"{name:6s} {ag:8s}: skipped, an interval has < 5 cells {n_per}")
        continue
    sub = N[idx]
    M = np.vstack([np.asarray(sub[iv == k].mean(0)).ravel() for k in INTERVALS]).T  # genes x 5
    expressed = np.asarray((X[idx] > 0).sum(0)).ravel() > 0
    sd = M.std(1, keepdims=True)
    Z = np.where(sd > 0, (M - M.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1), 0)
    km = KMeans(K, n_init=20, random_state=SEED).fit(Z[expressed])
    cl = np.full(len(genes), -1); cl[expressed] = km.labels_
    cen_peak = {c: INTERVALS[int(np.argmax(km.cluster_centers_[c]))] for c in range(K)}
    peak = np.array(INTERVALS)[M.argmax(1)]
    # test: cells in the gene's peak interval vs the rest, one-sided rank-sum
    p = np.ones(len(genes))
    dense = sub.toarray()
    for k in INTERVALS:
        gi = np.where((peak == k) & expressed)[0]
        if len(gi) == 0:
            continue
        inside = iv == k
        p[gi] = stats.mannwhitneyu(dense[inside][:, gi], dense[~inside][:, gi],
                                   alternative="greater", axis=0).pvalue
    p = np.nan_to_num(p, nan=1.0)
    order = np.argsort(p); q = np.empty_like(p)
    q[order] = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    q = np.minimum(q, 1)
    near_cluster = np.array([cl[i] >= 0 and cen_peak[cl[i]] in NEAR for i in range(len(genes))])
    passes = (q < 0.05) if name == "all" else (p < 0.05)
    drop = np.isin(peak, list(DROP_PEAK.get(name.rstrip("123"), set())))
    sdeg = near_cluster & np.isin(peak, list(NEAR)) & passes & ~drop & expressed
    far = M[:, INTERVALS.index(">40")]
    for gi in np.where(sdeg)[0]:
        rows.append(dict(group=name, age=ag, gene=genes[gi], peak_interval=peak[gi],
                         kmeans_cluster=int(cl[gi]), log2fc_peak_vs_far=round(float(M[gi].max() - far[gi]), 3),
                         p=float(p[gi]), q=float(q[gi]),
                         **{f"mean_{k}": round(float(M[gi, n]), 4) for n, k in enumerate(INTERVALS)}))
    log(f"{name:6s} {ag:8s}: cells per interval {n_per}, {int(sdeg.sum())} SDEGs")

res = pd.DataFrame(rows)
res.to_csv(OUT / "sdeg.csv", index=False)
pd.DataFrame(counts).to_csv(OUT / "cells_per_interval.csv", index=False)
n = res.groupby(["group", "age"]).size().unstack(fill_value=0) if len(res) else pd.DataFrame()
n.to_csv(OUT / "sdeg_counts.csv")

summary = {
    "input": str(H5AD), "shuffled": args.shuffle, "k": K, "seed": SEED, "intervals": INTERVALS,
    "sdegs_per_group_age": {f"{g}/{ag}": int(v) for (g, ag), v in res.groupby(["group", "age"]).size().items()} if len(res) else {},
    "paper_reports_all_cells": {"8months": 49, "13months": 76, "shared": 36},
    "environment": {"python": sys.version.split()[0],
                    **{m: version(m) for m in ("anndata", "numpy", "pandas", "scipy", "scikit-learn")}},
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
record_run(OUT / "summary.json")
log("done")
print(json.dumps({k: v for k, v in summary.items() if k != "environment"}, indent=2))
