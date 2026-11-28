"""Per-cell spillover check for the genes found by niche_ground_truth.py.

Problem: in imaging data a cell can be credited with transcripts of its neighbours. A gene can
then look "up in cell type c in niche n" only because type-c cells in that niche sit next to
cells that express the gene.

Check, per (cell type, niche, gene) hit:
  1. For every cell, the gene's "neighbour level": mean normalized expression of the gene in the
     cell's --k nearest spatial neighbours (same sample) that are of a DIFFERENT cell type.
  2. Within each patient, cells of type c are binned by neighbour level (zero, then quantile
     bins of the non-zero values). Inside each bin, mean expression in the niche minus outside,
     for bins with at least --min-bin cells on both sides; bins are averaged, weighted by the
     smaller side's cell count. Cells are thus compared only with cells that have the same
     amount of the gene around them.
  3. Across patients: mean adjusted difference, and the share of the original difference that
     is retained.
A hit "survives" if the adjusted difference has the same sign as the original and keeps at
least --retain of its size. A hit that does not survive is explained by what surrounds the
cells; it may still be real biology (a cell can respond to the same neighbours it borrows
transcripts from), so "does not survive" means "cannot be told apart from spillover".

Run from the repo root:
    python discovery/spillover_check.py --h5ad <file> --cell-type final_CT --niche path_region \
        --patient patient --sample-col sample --hits results/spatial_discovery/<dataset>/<niche>/genes.csv

Writes genes_spillover_checked.csv and spillover_check.json next to --hits.
"""
import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.run_record import record_run  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--h5ad", required=True)
p.add_argument("--cell-type", required=True)
p.add_argument("--niche", required=True)
p.add_argument("--niche-csv", default=None,
               help="take the niche label from this csv (columns cell_id, group) instead of an obs column; "
                    "--niche is then only a name. Cells missing from the csv are dropped.")
p.add_argument("--patient", required=True)
p.add_argument("--sample-col", required=True, help="one tissue section; neighbours are searched inside it")
p.add_argument("--hits", required=True)
p.add_argument("--exclude-niche", nargs="*", default=["", "multiple"])
p.add_argument("--k", type=int, default=10)
p.add_argument("--bins", type=int, default=4, help="quantile bins of the non-zero neighbour level")
p.add_argument("--min-bin", type=int, default=5)
p.add_argument("--min-cells", type=int, default=20, help="cells needed inside and outside, per patient")
p.add_argument("--retain", type=float, default=0.5)
args = p.parse_args()

hits = pd.read_csv(args.hits)
hits["niche"] = hits["niche"].astype(str)
hits["cell_type"] = hits["cell_type"].astype(str)
a = ad.read_h5ad(args.h5ad)
if args.niche_csv:      # e.g. groups from a metacell method: test each group against the rest of its cell type
    _g = pd.read_csv(args.niche_csv, index_col="cell_id")["group"].astype(str)
    _g.index = _g.index.astype(str)
    a = a[a.obs_names.isin(_g.index)].copy()
    a.obs[args.niche] = _g.reindex(a.obs_names).values
genes = list(a.var_names)
use_genes = sorted(set(hits["gene"]))
gi = [genes.index(g) for g in use_genes]
X = sp.csr_matrix(a.X, dtype=np.float32)
tot = np.asarray(X.sum(1)).ravel()
tot[tot == 0] = 1
X = sp.csr_matrix(sp.diags(100.0 / tot) @ X)
X.data = np.log1p(X.data)
X = sp.csc_matrix(X)[:, gi].tocsr()                 # cells x hit genes

ct = a.obs[args.cell_type].astype(str).values
ni = a.obs[args.niche].astype(str).values
pt = a.obs[args.patient].astype(str).values
sm = a.obs[args.sample_col].astype(str).values
xy = np.asarray(a.obsm["spatial"], dtype=np.float64)[:, :2]
n = a.n_obs

# neighbour level: mean over the k nearest neighbours of a different cell type
rows, cols = [], []
for s in np.unique(sm):
    idx = np.where(sm == s)[0]
    if len(idx) <= args.k:
        continue
    nb = NearestNeighbors(n_neighbors=args.k + 1).fit(xy[idx]).kneighbors(return_distance=False)[:, 1:]
    r = np.repeat(idx, args.k)
    c = idx[nb.ravel()]
    keep = ct[r] != ct[c]
    rows.append(r[keep])
    cols.append(c[keep])
rows, cols = np.concatenate(rows), np.concatenate(cols)
W = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, n))
deg = np.asarray(W.sum(1)).ravel()
deg[deg == 0] = 1
NB = np.asarray((sp.diags(1.0 / deg) @ W @ X).todense())      # cells x hit genes
Xd = np.asarray(X.todense())
labelled = ~np.isin(ni, args.exclude_niche)

# labelled cells of each (cell type, patient), found once
cells_of = {k: np.asarray(v) for k, v in
            pd.DataFrame({"c": ct[labelled], "p": pt[labelled], "i": np.where(labelled)[0]})
            .groupby(["c", "p"])["i"].apply(list).items()}
gene_pos = {g: i for i, g in enumerate(use_genes)}
out_rows = []
for (c, nn_), grp in hits.groupby(["cell_type", "niche"]):
    pats = [q for (cc, q), idx in cells_of.items() if cc == c and (ni[idx] == nn_).any()]
    for h in grp.itertuples():
        j = gene_pos[h.gene]
        adj, raw = [], []
        for pat in pats:
            m = cells_of[(c, pat)]
            inn = ni[m] == nn_
            if inn.sum() < args.min_cells or (~inn).sum() < args.min_cells:
                continue
            e, v = Xd[m, j], NB[m, j]
            b = np.zeros(len(v), int)
            pos = v > 0
            if pos.sum() > args.bins:
                edges = np.unique(np.quantile(v[pos], np.linspace(0, 1, args.bins + 1)[1:-1]))
                b[pos] = 1 + np.searchsorted(edges, v[pos], side="right")
            num = den = 0.0
            for k in np.unique(b):
                bi, bo = (b == k) & inn, (b == k) & ~inn
                if bi.sum() >= args.min_bin and bo.sum() >= args.min_bin:
                    w = min(bi.sum(), bo.sum())
                    num += w * (e[bi].mean() - e[bo].mean())
                    den += w
            if den > 0:
                adj.append(num / den)
                raw.append(e[inn].mean() - e[~inn].mean())
        if not adj:
            out_rows.append(dict(cell_type=c, niche=nn_, gene=h.gene, delta=h.delta, patients_checked=0))
            continue
        adj_m, raw_m = float(np.mean(adj)), float(np.mean(raw))
        retained = adj_m / raw_m if raw_m != 0 else np.nan
        out_rows.append(dict(
            cell_type=c, niche=nn_, gene=h.gene, delta=h.delta, patients_checked=len(adj),
            delta_same_patients=round(raw_m, 3), delta_adjusted=round(adj_m, 3),
            retained=round(retained, 2),
            frac_patients_adjusted_same_direction=round(float((np.sign(adj) == np.sign(raw_m)).mean()), 2),
            survives=bool(np.sign(adj_m) == np.sign(raw_m) and retained >= args.retain),
            composition_flag=bool(getattr(h, "spillover_flag", False))))

res = pd.DataFrame(out_rows)
if "survives" not in res:
    res["survives"] = np.nan
dst = Path(args.hits).with_name("genes_spillover_checked.csv")
res.to_csv(dst, index=False)
chk = res[(res.patients_checked > 0) & res.survives.notna()]
side = dict(params=vars(args), hits=int(len(res)), checked=int(len(chk)),
            survive=int(chk.survives.sum()), do_not_survive=int((~chk.survives.astype(bool)).sum()),
            environment={"python": sys.version.split()[0],
                         **{m: version(m) for m in ("anndata", "numpy", "pandas", "scipy", "scikit-learn")}})
js = Path(args.hits).with_name("spillover_check.json")
js.write_text(json.dumps(side, indent=2))
record_run(js)
print(json.dumps({k: v for k, v in side.items() if k != "params"}, indent=2))
