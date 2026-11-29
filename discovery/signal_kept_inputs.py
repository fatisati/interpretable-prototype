"""Turn the output of niche_ground_truth.py into the two input tables of signal_kept.py.

For every (cell type, niche) pair with at least --min-genes ground-truth genes, one comparison:
near = that niche, far = every other niche (minus --exclude-niche). Genes: those that survive the
per-cell spillover check when genes_spillover_checked.csv exists next to genes.csv, otherwise
those without the composition flag.

Run from the repo root:
    python discovery/signal_kept_inputs.py --truth results/spatial_discovery/<dataset>/<niche> \
        --h5ad <file> --cell-type <col> --niche <col> --exclude-niche Excluded
For a proximity niche (discovery/proximity_niche.py) add --target-type "<the neighbour type>": genes
that go UP near the target are then dropped when the target type expresses them at least as
highly as the tested cell type does (mean of log-normalized expression over all cells). The
per-cell spillover check lets some of these through (collagens "up" in T cells next to
fibroblasts), so for contact niches only genes the neighbour does not express more are kept.
Output names then get the suffix _strict.

Writes <truth>/signal_kept_comparisons.csv and <truth>/signal_kept_genes.csv.
"""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

p = argparse.ArgumentParser()
p.add_argument("--truth", required=True)
p.add_argument("--h5ad", required=True)
p.add_argument("--cell-type", required=True)
p.add_argument("--niche", required=True)
p.add_argument("--niche-csv", default=None)
p.add_argument("--only-niche", nargs="*", default=None, help="keep only comparisons whose near niche is one of these")
p.add_argument("--exclude-niche", nargs="*", default=["", "multiple"])
p.add_argument("--min-genes", type=int, default=3)
p.add_argument("--target-type", default=None)
args = p.parse_args()
d = Path(args.truth)
chk = d / "genes_spillover_checked.csv"
if chk.exists():
    g = pd.read_csv(chk)
    g = g[g["survives"].astype(str).str.lower() == "true"]
else:
    g = pd.read_csv(d / "genes.csv")
    g = g[g["spillover_flag"].astype(str).str.lower() != "true"]
if args.niche_csv:
    vals = pd.read_csv(args.niche_csv, dtype=str, keep_default_na=False)["group"].unique()
else:
    vals = ad.read_h5ad(args.h5ad, backed="r").obs[args.niche].astype(str).unique()
niches = [x for x in vals if x not in args.exclude_niche]
if args.only_niche:
    g = g[g["niche"].astype(str).isin(args.only_niche)]
suffix = ""
if args.target_type:
    a = ad.read_h5ad(args.h5ad)
    X = sp.csr_matrix(a.X, dtype=np.float32)
    tot = np.asarray(X.sum(1)).ravel(); tot[tot == 0] = 1
    X = sp.csr_matrix(sp.diags(100.0 / tot) @ X); X.data = np.log1p(X.data)
    ct = a.obs[args.cell_type].astype(str).values
    gi = {x: i for i, x in enumerate(a.var_names)}
    mean_of = {c: np.asarray(X[ct == c].mean(0)).ravel() for c in set(g["cell_type"].astype(str)) | {args.target_type}}
    tm = mean_of[args.target_type]
    drop = [(r.delta > 0) and (tm[gi[r.gene]] >= mean_of[str(r.cell_type)][gi[r.gene]]) for r in g.itertuples()]
    print("dropped as expressed at least as highly by", args.target_type + ":", int(np.sum(drop)), "of", len(g))
    g = g[~np.array(drop)]
    suffix = "_strict"
g = g.assign(group=g["cell_type"].astype(str) + " | " + g["niche"].astype(str))
n = g.groupby("group")["gene"].nunique()
g = g[g["group"].isin(n[n >= args.min_genes].index)]
rows = [dict(name=k, label_col=args.cell_type, label=x.cell_type.iloc[0], near=x.niche.iloc[0],
             far="|".join(v for v in niches if v != str(x.niche.iloc[0])), genes_group=k)
        for k, x in g.groupby("group", sort=False)]
pd.DataFrame(rows).to_csv(d / f"signal_kept_comparisons{suffix}.csv", index=False)
g[["group", "gene", "delta"]].to_csv(d / f"signal_kept_genes{suffix}.csv", index=False)
print(len(rows), "comparisons,", len(g), "genes ->", d)
