"""Zeng 2023 STARmap PLUS, TauPS2APP Alzheimer's model: CSV files -> one .h5ad.

Copied from Mahmoud's branch `spatial-discovery` (2026-11-29); one change: the string-column
check below also works on pandas 3 (string columns are no longer `object`).

Run from the repo root (after the download in docs/runbook.md):
    python datasets/scripts/convert_zeng.py

Output: datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad (+ .json sidecar)
  X                     raw counts, cells x 2,766 genes
  obs                   the authors' table: sample (`label`), time, group (disease/control),
                        region, top_level_cell_type (13), sub_level_cell_type (33)
  obs['plaque_dist']    distance from the cell to the edge of the nearest amyloid plaque
                        (centroid distance minus the plaque's mean radius, floor 0), in the
                        units of the deposited "scaled" coordinates. NaN in control samples
                        (no plaque files exist for them).
  obs['plaque_dist_um'] the same in microns, using UM_PER_UNIT below.
  obs['plaque_ring']    microns in bins: 0-10, 10-20, 20-30, 30-40, 40-50, >50 (the paper's
                        rings). '' in control samples.
  obsm['spatial']       X-scaled, Y-scaled (per-sample coordinates)

UM_PER_UNIT = 0.3167. The paper gives a voxel size of 95 nm in x/y, and the deposited
scaled coordinates equal the raw ones times 0.3 (e.g. X 6225 -> 1867), so one scaled unit =
95 nm / 0.3 = 0.3167 um. The paper's Methods support this: plaques ">400 pixels (~40 um^2)"
were kept, and 400 x 0.3167^2 = 40.1 um^2 (at 0.095 um per pixel it would be 3.6 um^2).
The paper measures distance from the plaque edge by dilating the plaque mask in 10 um steps;
here the edge is approximated as centroid distance minus the plaque's mean radius.

No normalization or gene filtering happens here.
"""
import json
import sys
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.run_record import record_run  # noqa: E402

RAW = Path("datasets/raw/zeng2023_starmap_ad")
OUT = Path("datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad")
OUT.parent.mkdir(parents=True, exist_ok=True)

# Single Cell Portal format: the second line of every table is a TYPE row.
meta = pd.read_csv(RAW / "metadata.csv", index_col=0, low_memory=False).drop(index="TYPE")
meta.index = meta.index.astype(str)
keep = ["donor_id", "batch", "time", "group", "replicate", "label", "region", "region_merged",
        "top_level_cell_type", "sub_level_cell_type"]
obs = meta[keep].copy()

expr = pd.read_csv(RAW / "expression_matrix_raw.csv", index_col=0)   # genes x cells
expr.columns = expr.columns.astype(str)
assert set(expr.columns) == set(obs.index), "cells differ between counts and metadata"
expr = expr[obs.index]
vals = expr.to_numpy()
assert np.all(vals == np.round(vals)), "counts are not integers"
X = sp.csr_matrix(vals.T.astype(np.int32))

xy = []
for f in sorted(RAW.glob("spatial_*.csv")):
    d = pd.read_csv(f, low_memory=False).iloc[1:]
    xy.append(d.set_index(d["NAME"].astype(str))[["X-scaled", "Y-scaled"]].astype(float))
xy = pd.concat(xy)
assert not xy.index.duplicated().any()
xy = xy.reindex(obs.index)
assert not xy.isna().any().any(), "cells without coordinates"

UM_PER_UNIT = 0.095 / 0.3
obs["plaque_dist"] = np.nan
checks = {}
for f in sorted(RAW.glob("plaque_*.csv")):
    sample = f.stem.replace("plaque_", "")
    pl = pd.read_csv(f)
    cells = obs.index[obs["label"] == sample]
    c = xy.loc[cells].to_numpy()
    d = np.sqrt(((c[:, None, :] - pl[["m.cx", "m.cy"]].to_numpy()[None]) ** 2).sum(-1))
    d = np.clip(d - pl["s.radius.mean"].to_numpy()[None], 0, None)
    obs.loc[cells, "plaque_dist"] = d.min(1)
    inside = ((pl["m.cx"] >= c[:, 0].min()) & (pl["m.cx"] <= c[:, 0].max())
              & (pl["m.cy"] >= c[:, 1].min()) & (pl["m.cy"] <= c[:, 1].max())).mean()
    checks[sample] = dict(plaques=int(len(pl)), frac_plaques_inside_cell_bounding_box=round(float(inside), 3))

bins = [-0.001, 10, 20, 30, 40, 50, np.inf]
names = ["0-10", "10-20", "20-30", "30-40", "40-50", ">50"]
obs["plaque_dist_um"] = obs["plaque_dist"] * UM_PER_UNIT
ring = pd.cut(obs["plaque_dist_um"], bins=bins, labels=names).astype(object)
obs["plaque_ring"] = ring.where(obs["plaque_dist"].notna(), "").astype(str)
for c in obs.columns:
    if pd.api.types.is_object_dtype(obs[c]) or pd.api.types.is_string_dtype(obs[c]):
        obs[c] = obs[c].astype("category")

a = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=expr.index.astype(str)))
a.obsm["spatial"] = xy.to_numpy(dtype=np.float32)
a.write_h5ad(OUT, compression="gzip")

side = {
    "source": "Zenodo 10.5281/zenodo.7332091 (expression_matrix_raw.csv, metadata.csv, spatial_*.csv, plaque_*.csv)",
    "n_cells": int(a.n_obs), "n_genes": int(a.n_vars),
    "samples": obs["label"].value_counts().to_dict(),
    "plaque_files": checks,
    "cells_per_plaque_ring_disease_samples": obs.loc[obs["plaque_ring"] != "", "plaque_ring"].value_counts().to_dict(),
    "um_per_scaled_unit": UM_PER_UNIT, "um_per_scaled_unit_status": "from voxel size and scaling; agrees with the Methods statement that 400 pixels is about 40 um^2",
    "environment": {"python": sys.version.split()[0],
                    **{m: version(m) for m in ("anndata", "numpy", "pandas", "scipy")}},
}
OUT.with_suffix(".json").write_text(json.dumps(side, indent=2))
record_run(OUT.with_suffix(".json"))
print(json.dumps(side, indent=2))
