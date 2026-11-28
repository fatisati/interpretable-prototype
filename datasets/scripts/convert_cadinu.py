"""Cadinu 2024 MERFISH mouse colitis: the authors' AnnData -> a slim .h5ad with raw counts.

Run from the repo root (the Dryad files must be downloaded in a browser first, see
docs/runbook.md):
    python datasets/scripts/convert_cadinu.py

Input:  datasets/raw/cadinu2024_colitis/adata.h5ad (18 GB; X is normalized, .raw holds counts)
Output: datasets/processed/cadinu2024_colitis/cadinu2024_colitis.h5ad (+ .json sidecar)
  X               raw transcript counts from the authors' `.raw` (integers), cells x 990 genes
  obs             Mouse_ID, Sample_type (Healthy, DSS3, DSS9, DSS21), Slice_ID, FOV,
                  Tier1 / Tier2 / Tier3 cell types, Leiden_neigh (tissue neighbourhood)
  obsm['spatial'] x, y (per-slice coordinates)

The day-35 file (adata_day35.h5ad, 90,960 cells, no Tier2) is not merged here.
No normalization or gene filtering happens here. The authors' PCA, UMAP and graphs are dropped.
"""
import json
import sys
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.run_record import record_run  # noqa: E402

SRC = Path("datasets/raw/cadinu2024_colitis/adata.h5ad")
OUT = Path("datasets/processed/cadinu2024_colitis/cadinu2024_colitis.h5ad")
OUT.parent.mkdir(parents=True, exist_ok=True)

src = ad.read_h5ad(SRC, backed="r")
X = src.raw.X[:]
X = sp.csr_matrix(X)
assert np.all(X.data == np.round(X.data)), "counts are not integers"
X = X.astype(np.int32)
keep = ["Mouse_ID", "Technical_repeat_number", "Sample_type", "Slice_ID", "FOV", "Cell_ID",
        "Tier1", "Tier2", "Tier3", "Leiden_neigh"]
obs = src.obs[keep].copy()
a = ad.AnnData(X=X, obs=obs, var=src.raw.var[[]].copy())
a.obsm["spatial"] = src.obs[["x", "y"]].to_numpy(dtype=np.float32)
a.write_h5ad(OUT, compression="gzip")

tot = np.asarray(X.sum(1)).ravel()
side = {
    "source": "Dryad 10.5061/dryad.rjdfn2zh3, adata.h5ad (.raw counts)",
    "n_cells": int(a.n_obs), "n_genes": int(a.n_vars),
    "n_mice": int(obs["Mouse_ID"].nunique()), "n_slices": int(obs["Slice_ID"].nunique()),
    "cells_per_condition": obs["Sample_type"].value_counts().to_dict(),
    "mice_per_condition": obs.groupby("Sample_type", observed=True)["Mouse_ID"].nunique().to_dict(),
    "median_counts_per_cell": float(np.median(tot)),
    "median_genes_per_cell": float(np.median(np.diff(X.indptr))),
    "environment": {"python": sys.version.split()[0],
                    **{m: version(m) for m in ("anndata", "numpy", "pandas", "scipy")}},
}
OUT.with_suffix(".json").write_text(json.dumps(side, indent=2))
record_run(OUT.with_suffix(".json"))
print(json.dumps(side, indent=2))
