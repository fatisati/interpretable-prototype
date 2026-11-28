"""Vannan 2025 Xenium lung fibrosis: step 2 of 2, plain files -> one .h5ad.

Run from the repo root (after datasets/scripts/convert_vannan_step1.R):
    python datasets/scripts/convert_vannan_step2.py

Output: datasets/processed/vannan2025_xenium/vannan2025_xenium.h5ad (+ .json sidecar)
  X                raw nucleus-only transcript counts (integers), cells x 343 genes
  obs              the authors' per-cell table (cell type, CNiche, TNiche, patient, ...)
  obs['path_region']    pathologist H&E region for the cell ('' if the cell is in none,
                        'multiple' if it lies in more than one annotated region type)
  obs['path_instance']  which annotated region (e.g. fibroblastic_focus_3), sample-prefixed
  obsm['spatial']       x_centroid, y_centroid (per-sample coordinates)
  obsm['niche_composition']  the object's 47-column 'niche' assay
  obsm['X_pca_authors'], obsm['X_umap_authors']

No normalization or gene filtering happens here (all 343 genes are kept).
"""
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy
import scipy.io
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.run_record import record_run  # noqa: E402

SRC = Path("datasets/processed/vannan2025_xenium/from_rds")
ANN = Path("datasets/raw/vannan2025_xenium/HE_annotations/GSE250346_HE_annotations/"
           "cells_partitioned_by_annotation.csv")
OUT = Path("datasets/processed/vannan2025_xenium/vannan2025_xenium.h5ad")

cells = SRC.joinpath("cells.txt").read_text().split("\n")[:-1]
genes = SRC.joinpath("genes.txt").read_text().split("\n")[:-1]
X = sp.csr_matrix(scipy.io.mmread(SRC / "counts_genes_by_cells.mtx").T)
assert X.shape == (len(cells), len(genes)), X.shape
assert np.all(X.data == np.round(X.data)), "counts are not integers"
X = X.astype(np.int32)

obs = pd.read_csv(SRC / "meta.csv", index_col=0, low_memory=False)
assert list(obs.index) == cells

# Pathologist regions. A cell can sit in several annotated regions.
#
# The annotation table uses the OLD (pre-publication) sample names (e.g. VUILD106,
# TILD028MF) while the object uses the corrected ones (VUILD106MA, TILD028LA), so
# `full_cell_id` matches for the 10 control samples only. Cell barcode + centroid is
# unique in the object and matches every annotated cell (checked 2026-11-28: 100% of
# rows, with identical final_CT and CNiche on both sides), so we join on that.
def _key(d):
    return (d["cell_id"] + "|" + d["x_centroid"].round(1).astype(str)
            + "|" + d["y_centroid"].round(1).astype(str))


ann = pd.read_csv(ANN)
obs_key = _key(obs)
assert not obs_key.duplicated().any()
new_id = pd.Series(obs["full_cell_id"].values, index=obs_key.values)
new_sample = pd.Series(obs["sample"].values, index=obs_key.values)
ann_key = _key(ann)
ann["full_cell_id"] = ann_key.map(new_id).values
ann["sample"] = ann_key.map(new_sample).values
per_cell = ann.dropna(subset=["full_cell_id"]).groupby("full_cell_id").agg(
    n_types=("Annotation_Type", "nunique"),
    path_region=("Annotation_Type", "first"),
    path_instance=("annotation_type_instance", "first"),
    sample=("sample", "first"),
)
per_cell.loc[per_cell.n_types > 1, ["path_region", "path_instance"]] = "multiple"
single = per_cell.n_types == 1
per_cell.loc[single, "path_instance"] = (
    per_cell.loc[single, "sample"] + "_" + per_cell.loc[single, "path_instance"])
key = obs["full_cell_id"]
obs["path_region"] = key.map(per_cell["path_region"]).fillna("").values
obs["path_instance"] = key.map(per_cell["path_instance"]).fillna("").values
n_unmatched = int(ann["full_cell_id"].isna().sum())

for c in obs.columns:
    if obs[c].dtype == object:
        obs[c] = obs[c].fillna("").astype("category")

a = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=genes))
a.obsm["spatial"] = obs[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float32)
niche = sp.csr_matrix(scipy.io.mmread(SRC / "niche_features_by_cells.mtx").T)
a.obsm["niche_composition"] = niche.toarray().astype(np.float32)
a.uns["niche_composition_features"] = SRC.joinpath("niche_features.txt").read_text().split("\n")[:-1]
for r in ("pca", "umap"):
    e = pd.read_csv(SRC / f"{r}.csv", index_col=0)
    assert list(e.index) == cells
    a.obsm[f"X_{r}_authors"] = e.to_numpy(dtype=np.float32)
a.write_h5ad(OUT, compression="gzip")

side = {
    "source": "GEO GSE250346, corrected 08/2024 Seurat object; nucleus-only counts",
    "n_cells": int(a.n_obs), "n_genes": int(a.n_vars),
    "n_patients": int(obs["patient"].nunique()), "n_samples": int(obs["sample"].nunique()),
    "cells_in_a_pathologist_region": int((obs["path_region"] != "").sum()),
    "cells_in_more_than_one_region_type": int((obs["path_region"] == "multiple").sum()),
    "annotation_rows_not_matched_to_object": n_unmatched,
    "environment": {
        "python": sys.version.split()[0], "anndata": __import__("importlib.metadata").metadata.version("anndata"),
        "pandas": pd.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
        "step1": SRC.joinpath("step1_environment.txt").read_text().split("\n")[:-1],
    },
}
OUT.with_suffix(".json").write_text(json.dumps(side, indent=2))
record_run(OUT.with_suffix(".json"))
print(json.dumps(side, indent=2))
