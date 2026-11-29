"""Yates 2025 (Van Allen lab), Xenium 5K, esophageal adenocarcinoma: slim raw-count .h5ad.

Run from the repo root (after downloading and unzipping the Zenodo file, see docs/runbook.md):
    python datasets/scripts/convert_yates.py

Input:  datasets/raw/yates2025_eac/Zenodo_upload/processed/Xenium.h5ad (Zenodo 10.5281/zenodo.15341263)
Output: datasets/processed/yates2025_eac/yates2025_eac_xenium.h5ad (+ .json sidecar)
  X               raw counts from the authors' layers['counts'] (integers), cells x 4,999 genes.
                  (The authors' X is log1p(CP10K) and is dropped.)
  obs             patient (6 patients, one primary tumor section each; also the sample), Cell_type
                  (authors' 17 labels), niche (authors' CellCharter cluster, 'CC1'..'CC8'),
                  area, total_counts, cNMF_1..5 (authors' malignant program scores; NaN outside carcinoma)
  obsm['spatial'] 2D coordinates within the section.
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

SRC = Path("datasets/raw/yates2025_eac/Zenodo_upload/processed/Xenium.h5ad")
OUT = Path("datasets/processed/yates2025_eac/yates2025_eac_xenium.h5ad")
OUT.parent.mkdir(parents=True, exist_ok=True)

src = ad.read_h5ad(SRC)
X = sp.csr_matrix(src.layers["counts"])
assert np.all(X.data == np.round(X.data)), "counts layer is not integers"
X = X.astype(np.int32)
obs = src.obs[["patient", "Cell_type", "cluster_cellcharter", "area", "total_counts",
               "cNMF_1", "cNMF_2", "cNMF_3", "cNMF_4", "cNMF_5"]].copy()
obs["patient"] = obs["patient"].astype(str).astype("category")
obs["Cell_type"] = obs["Cell_type"].astype(str).astype("category")
obs["niche"] = ("CC" + obs["cluster_cellcharter"].astype(str)).astype("category")
a = ad.AnnData(X=X, obs=obs.drop(columns="cluster_cellcharter"), var=src.var[[]].copy())
a.obs_names_make_unique()
a.obsm["spatial"] = np.asarray(src.obsm["spatial"], dtype=np.float32)[:, :2]
a.write_h5ad(OUT, compression="gzip")
tot = np.asarray(X.sum(1)).ravel()
side = {
    "source": "Zenodo 10.5281/zenodo.15341263, Zenodo_upload.zip, processed/Xenium.h5ad (layers['counts'])",
    "n_cells": int(a.n_obs), "n_genes": int(a.n_vars), "n_patients": int(obs["patient"].nunique()),
    "obs_names_unique_in_source": bool(src.obs_names.is_unique),
    "median_counts_per_cell": float(np.median(tot)), "median_genes_per_cell": float(np.median(np.diff(X.indptr))),
    "cells_per_patient": obs["patient"].value_counts().to_dict(),
    "cells_per_cell_type": obs["Cell_type"].value_counts().to_dict(),
    "cells_per_niche": obs["niche"].value_counts().to_dict(),
    "environment": {"python": sys.version.split()[0],
                    **{m: version(m) for m in ("anndata", "numpy", "pandas", "scipy")}},
}
OUT.with_suffix(".json").write_text(json.dumps(side, indent=2))
record_run(OUT.with_suffix(".json"))
print(json.dumps(side, indent=2))
