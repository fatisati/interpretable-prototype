"""Proximity niche label: is a cell next to a cell of a given type, or far from all of them?

A niche label that does not come from expression clustering or from region annotation. For every
cell that is not of the target type: distance to the nearest target-type cell in the same sample,
in units of the sample's median nearest-neighbour distance ("cell spacings", so no assumption
about coordinate units). Labels: 'near' (<= --near spacings), 'far' (> --far spacings), 'mid'
(between); target-type cells get '' and are left out by the downstream scripts' defaults.

Run from the repo root:
    python discovery/proximity_niche.py --h5ad <file> --cell-type <col> --sample-col <col> --target "Tumor cells" --out <csv>
Output: csv with columns cell_id, group, distance_spacings (+ a .json sidecar). Use it with
niche_ground_truth.py / spillover_check.py / signal_kept.py --niche-csv.
"""
import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.run_record import record_run  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--h5ad", required=True)
p.add_argument("--cell-type", required=True)
p.add_argument("--sample-col", required=True)
p.add_argument("--target", required=True)
p.add_argument("--near", type=float, default=2.0)
p.add_argument("--far", type=float, default=10.0)
p.add_argument("--out", required=True)
args = p.parse_args()
a = ad.read_h5ad(args.h5ad, backed="r")
o = a.obs
ct = o[args.cell_type].astype(str).values
sm = o[args.sample_col].astype(str).values
xy = np.asarray(a.obsm["spatial"], dtype=float)[:, :2]
dist = np.full(a.n_obs, np.nan)
spacing = {}
for s in pd.unique(sm):
    idx = np.where(sm == s)[0]
    sp_ = float(np.median(NearestNeighbors(n_neighbors=2).fit(xy[idx]).kneighbors(xy[idx])[0][:, 1]))
    spacing[s] = sp_
    t = idx[ct[idx] == args.target]
    if len(t) == 0:
        continue
    dist[idx] = NearestNeighbors(n_neighbors=1).fit(xy[t]).kneighbors(xy[idx])[0][:, 0] / sp_
grp = np.where(ct == args.target, "", np.where(np.isnan(dist), "", np.where(dist <= args.near, "near", np.where(dist > args.far, "far", "mid"))))
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"cell_id": a.obs_names.astype(str), "group": grp, "distance_spacings": np.round(dist, 2)}).to_csv(out, index=False)
side = dict(params=vars(args), median_nn_distance_per_sample=spacing, counts=pd.Series(grp).value_counts().to_dict(),
            near_by_cell_type=pd.Series(ct[grp == "near"]).value_counts().head(12).to_dict(),
            environment={"python": sys.version.split()[0], **{m: version(m) for m in ("anndata", "numpy", "pandas", "scikit-learn")}})
out.with_suffix(".json").write_text(json.dumps(side, indent=2))
record_run(out.with_suffix(".json"))
print(json.dumps({k: side[k] for k in ("counts", "near_by_cell_type")}, indent=1))
