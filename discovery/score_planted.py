"""Score any method's groups on a planted file from discovery/planted_effect.py (--write-planted).

Same two measures as planted_effect.py, within the planted cell type:
  lift             how much more often planted cells share a group with other planted cells than
                   chance (1 = the grouping ignores the planted program)
  recall_majority  share of planted cells in groups where at least half of that type's cells are planted

Run from the repo root:
    python discovery/score_planted.py --planted <planted_*.h5ad> --groups NAME=<assignments.csv> [...] --out <csv>
"""
import argparse
import sys
from pathlib import Path

import anndata as ad
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--planted", required=True)
p.add_argument("--groups", nargs="+", required=True)
p.add_argument("--out", required=True)
args = p.parse_args()

obs = ad.read_h5ad(args.planted, backed="r").obs
lab = obs["planted"].astype(str)
is_t = lab.isin(["planted", "same type, not planted"]).values
pl = (lab == "planted").values
rows = []
for spec in args.groups:
    name, path = spec.split("=", 1)
    g = pd.read_csv(path, index_col="cell_id")["group"].astype(str)
    g.index = g.index.astype(str)
    g = g.reindex(obs.index.astype(str))
    assert g.notna().all(), f"{path} does not cover every cell"
    d = pd.DataFrame({"g": g.values[is_t], "pl": pl[is_t]})
    tab = d.groupby("g")["pl"].agg(["sum", "size"])
    tab = tab[tab["size"] > 1]
    same = (tab["sum"] * (tab["sum"] - 1) / (tab["size"] - 1)).sum() / max(tab["sum"].sum(), 1)
    base = (pl[is_t].sum() - 1) / (is_t.sum() - 1)
    maj = tab.index[(tab["sum"] / tab["size"]) >= 0.5]
    rows.append(dict(method=name, lift=round(float(same / base), 3),
                     recall_majority=round(float(d.loc[d["g"].isin(maj), "pl"].sum() / pl[is_t].sum()), 3),
                     groups=int(g.nunique()), planted_cells=int(pl.sum())))
res = pd.DataFrame(rows)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
res.to_csv(args.out, index=False)
print(res.to_string(index=False))
