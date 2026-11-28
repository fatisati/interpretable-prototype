"""Sun 2025 MERFISH aging mouse brain (coronal cohort): add proximity columns, write a slim .h5ad.

Run from the repo root (after downloading aging_coronal.h5ad, see docs/runbook.md):
    python datasets/scripts/convert_sun.py

Input:  datasets/raw/sun2025_merfish_aging/aging_coronal.h5ad (Zenodo 10.5281/zenodo.13883177)
Output: datasets/processed/sun2025_merfish_aging/sun2025_aging_coronal.h5ad (+ .json sidecar)
  X                 transcript counts, cells x 300 genes. The authors' X is float32 holding whole
                    numbers (row sums equal obs['barcodeCount']); rounded to int32 here.
  obs               mouse_id (20 mice, one coronal section each), age (months), slide_id, batch,
                    celltype (18), region (4), subregion (7)
  obs['dist_T_cell'], obs['dist_NSC']
                    centroid distance in microns to the nearest T cell / neural stem cell in the
                    same mouse section (for a T cell or NSC itself: to the nearest OTHER one).
  obs['T_cell_ring'], obs['NSC_ring']
                    that distance in bins: 0-30, 30-60, 60-100, >100 um.
  obsm['spatial']   centroid coordinates in microns (section-centred)

The bin edges are ours, chosen before reading the paper's exact cutoffs; use the continuous
distance columns to apply the paper's definition (see discovery/controls/sun2025_merfish_aging.md).
No normalization or gene filtering happens here. The authors' PCA, UMAP and graphs are dropped.
"""
import json
import sys
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.run_record import record_run  # noqa: E402

SRC = Path("datasets/raw/sun2025_merfish_aging/aging_coronal.h5ad")
OUT = Path("datasets/processed/sun2025_merfish_aging/sun2025_aging_coronal.h5ad")
OUT.parent.mkdir(parents=True, exist_ok=True)

src = ad.read_h5ad(SRC, backed="r")
X = np.asarray(src.X[:], dtype=np.float32)
assert np.abs(X - np.rint(X)).max() < 1e-3, "X is not whole numbers"
X = sp.csr_matrix(np.rint(X).astype(np.int32))
obs = src.obs[["mouse_id", "slide_id", "batch", "age", "celltype", "region", "subregion",
               "volume", "transcript_count"]].copy()
obs["mouse_id"] = obs["mouse_id"].astype(str)
xy = np.asarray(src.obsm["spatial"], dtype=np.float64)[:, :2]

bins = [-0.001, 30, 60, 100, np.inf]
names = ["0-30", "30-60", "60-100", ">100"]
for label, col in [("T cell", "T_cell"), ("NSC", "NSC")]:
    dist = np.full(len(obs), np.nan)
    is_eff = (obs["celltype"].astype(str) == label).values
    for m in obs["mouse_id"].unique():
        idx = np.where((obs["mouse_id"] == m).values)[0]
        eff = idx[is_eff[idx]]
        if len(eff) < 2:
            continue
        d, _ = NearestNeighbors(n_neighbors=2).fit(xy[eff]).kneighbors(xy[idx])
        dist[idx] = np.where(is_eff[idx], d[:, 1], d[:, 0])   # an effector cell: nearest OTHER one
    obs[f"dist_{col}"] = dist
    obs[f"{col}_ring"] = pd.cut(dist, bins=bins, labels=names).astype(object)
    obs[f"{col}_ring"] = obs[f"{col}_ring"].where(~np.isnan(dist), "").astype(str)
for c in ["mouse_id", "slide_id", "batch", "celltype", "region", "subregion", "T_cell_ring", "NSC_ring"]:
    obs[c] = obs[c].astype(str).astype("category")

a = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=src.var_names.astype(str)))
a.obsm["spatial"] = xy.astype(np.float32)
a.write_h5ad(OUT, compression="gzip")
tot = np.asarray(X.sum(1)).ravel()
side = {
    "source": "Zenodo 10.5281/zenodo.13883177, aging_coronal.h5ad",
    "n_cells": int(a.n_obs), "n_genes": int(a.n_vars), "n_mice": int(obs["mouse_id"].nunique()),
    "median_counts_per_cell": float(np.median(tot)),
    "T_cells_per_mouse": obs[obs["celltype"] == "T cell"].groupby("mouse_id", observed=True).size().to_dict(),
    "cells_per_T_cell_ring": obs["T_cell_ring"].value_counts().to_dict(),
    "cells_per_NSC_ring": obs["NSC_ring"].value_counts().to_dict(),
    "environment": {"python": sys.version.split()[0],
                    **{m: version(m) for m in ("anndata", "numpy", "pandas", "scipy", "scikit-learn")}},
}
OUT.with_suffix(".json").write_text(json.dumps(side, indent=2))
record_run(OUT.with_suffix(".json"))
print(json.dumps(side, indent=2))
