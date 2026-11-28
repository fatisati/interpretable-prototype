"""Schott 2024 Open-ST, metastatic lymph node of a head and neck cancer in 3D: slim raw-count .h5ad.

Run from the repo root (after downloading and unzipping the GEO file, see docs/runbook.md):
    python datasets/scripts/convert_schott.py

Input:  datasets/raw/schott2024_openst_hnscc/GSE251926_metastatic_lymph_node_3d.h5ad (GEO GSE251926)
Output: datasets/processed/schott2024_openst_hnscc/schott2024_lymph_node_3d.h5ad (+ .json sidecar)
  X               raw counts from the authors' layers['raw'] (integers), cells x 28,943 genes.
                  (The authors' X is log-normalized and is dropped.)
  obs             section (19 serial sections of ONE tumor-bearing lymph node), annotation (the
                  authors' 17 cell-type labels, one of them 'unknown'), total_counts, pct_counts_mt
  obsm['spatial'] 2D coordinates within the section; obsm['spatial_3d_aligned'] as deposited.
No normalization or gene filtering happens here.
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

SRC = Path("datasets/raw/schott2024_openst_hnscc/GSE251926_metastatic_lymph_node_3d.h5ad")
OUT = Path("datasets/processed/schott2024_openst_hnscc/schott2024_lymph_node_3d.h5ad")
OUT.parent.mkdir(parents=True, exist_ok=True)

src = ad.read_h5ad(SRC)
X = sp.csr_matrix(src.layers["raw"])
assert np.all(X.data == np.round(X.data)), "raw layer is not integers"
X = X.astype(np.int32)
obs = src.obs[["n_section", "annotation", "total_counts", "pct_counts_mt"]].copy()
obs["section"] = "section_" + obs["n_section"].astype(str)
obs["section"] = obs["section"].astype("category")
obs["annotation"] = obs["annotation"].astype(str).astype("category")
a = ad.AnnData(X=X, obs=obs.drop(columns="n_section"), var=src.var[[]].copy())
a.obs_names_make_unique()
a.obsm["spatial"] = np.asarray(src.obsm["spatial"], dtype=np.float32)[:, :2]
a.obsm["spatial_3d_aligned"] = np.asarray(src.obsm["spatial_3d_aligned"], dtype=np.float32)
a.write_h5ad(OUT, compression="gzip")
tot = np.asarray(X.sum(1)).ravel()
xy = a.obsm["spatial"]
side = {
    "source": "GEO GSE251926, GSE251926_metastatic_lymph_node_3d.h5ad.gz (layers['raw'])",
    "n_cells": int(a.n_obs), "n_genes": int(a.n_vars), "n_sections": int(obs["section"].nunique()),
    "obs_names_unique_in_source": bool(src.obs_names.is_unique),
    "median_counts_per_cell": float(np.median(tot)), "median_genes_per_cell": float(np.median(np.diff(X.indptr))),
    "cells_per_annotation": obs["annotation"].value_counts().to_dict(),
    "spatial_range": {"x": [float(xy[:, 0].min()), float(xy[:, 0].max())], "y": [float(xy[:, 1].min()), float(xy[:, 1].max())]},
    "environment": {"python": sys.version.split()[0],
                    **{m: version(m) for m in ("anndata", "numpy", "pandas", "scipy")}},
}
OUT.with_suffix(".json").write_text(json.dumps(side, indent=2))
record_run(OUT.with_suffix(".json"))
print(json.dumps(side, indent=2))
