"""Turn the output of niche_ground_truth.py into the two input tables of signal_kept.py.

For every (cell type, niche) pair with at least --min-genes ground-truth genes, one comparison:
near = that niche, far = every other niche (minus --exclude-niche). Genes: those that survive the
per-cell spillover check when genes_spillover_checked.csv exists next to genes.csv, otherwise
those without the composition flag.

Run from the repo root:
    python discovery/signal_kept_inputs.py --truth results/spatial_discovery/<dataset>/<niche> \
        --h5ad <file> --cell-type <col> --niche <col> --exclude-niche Excluded
Writes <truth>/signal_kept_comparisons.csv and <truth>/signal_kept_genes.csv.
"""
import argparse
from pathlib import Path

import anndata as ad
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--truth", required=True)
p.add_argument("--h5ad", required=True)
p.add_argument("--cell-type", required=True)
p.add_argument("--niche", required=True)
p.add_argument("--niche-csv", default=None)
p.add_argument("--only-niche", nargs="*", default=None, help="keep only comparisons whose near niche is one of these")
p.add_argument("--exclude-niche", nargs="*", default=["", "multiple"])
p.add_argument("--min-genes", type=int, default=3)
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
g = g.assign(group=g["cell_type"].astype(str) + " | " + g["niche"].astype(str))
n = g.groupby("group")["gene"].nunique()
g = g[g["group"].isin(n[n >= args.min_genes].index)]
rows = [dict(name=k, label_col=args.cell_type, label=x.cell_type.iloc[0], near=x.niche.iloc[0],
             far="|".join(v for v in niches if v != str(x.niche.iloc[0])), genes_group=k)
        for k, x in g.groupby("group", sort=False)]
pd.DataFrame(rows).to_csv(d / "signal_kept_comparisons.csv", index=False)
g[["group", "gene", "delta"]].to_csv(d / "signal_kept_genes.csv", index=False)
print(len(rows), "comparisons,", len(g), "genes ->", d)
