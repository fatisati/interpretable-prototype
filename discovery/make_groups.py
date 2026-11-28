"""Group all cells of a dataset into about n/75 groups with a simple reference method.

These are stand-in groupings for the discovery pipeline until the real metacell methods
(SEACells, scProto, MetaQ, ...) write their own `assignments.csv`. Any method's assignments
in the same format (columns cell_id, group) can be used in their place downstream.

Methods (--method):
  pca          Leiden on a kNN graph of expression PCA (expression only).
  banksy       Leiden on a kNN graph of the PCA of the BANKSY matrix (pybanksy; neighbours are
               searched inside each sample, then all samples are pooled). --lam sets lambda.

Run from the repo root:
    python discovery/make_groups.py --h5ad <file> --sample-col <col> --method pca --out <folder>

Preprocessing: normalize each cell to 100 counts, log1p, all genes (or --n-hvg highly variable
genes for whole-transcriptome data); PCA 30 components on the
pooled cells (no batch correction: say so when reading results across samples); kNN 15 (exact up to
--exact-knn-max cells, pynndescent above), unweighted and symmetrized; Leiden (igraph flavour), resolution searched to within 5% of the
target number of groups (cells // --cells-per-group).
Output: <folder>/assignments.csv (cell_id, group) and run.json.
"""
import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.run_record import record_run  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--h5ad", required=True)
p.add_argument("--sample-col", required=True)
p.add_argument("--method", choices=["pca", "banksy"], required=True)
p.add_argument("--lam", type=float, default=0.2)
p.add_argument("--out", required=True)
p.add_argument("--samples", nargs="*", default=None, help="restrict to these samples")
p.add_argument("--cells-per-group", type=int, default=75)
p.add_argument("--n-pcs", type=int, default=30)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--n-hvg", type=int, default=None,
               help="whole-transcriptome data: keep this many highly variable genes (scanpy, seurat flavour, "
                    "on the log-normalized data) before PCA or BANKSY. Default: all genes (panel data).")
p.add_argument("--exact-knn-max", type=int, default=300000,
               help="above this many cells use approximate neighbours (pynndescent)")
args = p.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

a = ad.read_h5ad(args.h5ad)
if args.samples:
    a = a[a.obs[args.sample_col].astype(str).isin(args.samples).values].copy()
sc.pp.normalize_total(a, target_sum=100)
sc.pp.log1p(a)
if args.n_hvg:
    sc.pp.highly_variable_genes(a, n_top_genes=args.n_hvg, flavor="seurat")
    a = a[:, a.var["highly_variable"].values].copy()
sm = a.obs[args.sample_col].astype(str).values
K = a.n_obs // args.cells_per_group


def dense(X):
    return np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)


if args.method == "pca":
    M = a.X
else:
    from banksy.embed_banksy import generate_banksy_matrix
    from banksy.initialize_banksy import initialize_banksy
    parts, order = [], []
    for s in pd.unique(sm):
        idx = np.where(sm == s)[0]
        b = a[idx].copy()
        b.X = dense(b.X)
        b.obsm["xy"] = np.asarray(b.obsm["spatial"], dtype=float)[:, :2]
        d = initialize_banksy(b, ("x", "y", "xy"), num_neighbours=15, nbr_weight_decay="scaled_gaussian",
                              max_m=1, plt_edge_hist=False, plt_nbr_weights=False,
                              plt_agf_angles=False, plt_theta=False)
        d, m = generate_banksy_matrix(b, d, [args.lam], max_m=1, verbose=False)
        parts.append(dense(m.X).astype(np.float32))
        order.append(idx)
    M = np.empty((a.n_obs, parts[0].shape[1]), np.float32)
    for idx, part in zip(order, parts):
        M[idx] = part

b = ad.AnnData(X=M if sp.issparse(M) else np.asarray(M, dtype=np.float32))
sc.pp.pca(b, n_comps=args.n_pcs, random_state=args.seed)
if b.n_obs <= args.exact_knn_max:
    nn = NearestNeighbors(n_neighbors=16).fit(b.obsm["X_pca"])
    idx = nn.kneighbors(b.obsm["X_pca"], return_distance=False)[:, 1:]
else:                                   # approximate neighbours for large data
    from pynndescent import NNDescent
    idx = NNDescent(b.obsm["X_pca"], n_neighbors=16, random_state=args.seed, n_jobs=-1).neighbor_graph[0][:, 1:]
n = b.n_obs
A = sp.csr_matrix((np.ones(idx.size, np.float32), (np.repeat(np.arange(n), idx.shape[1]), idx.ravel())), shape=(n, n))
A = sp.csr_matrix(A.maximum(A.T))
lo, hi, best = 0.1, 5000.0, None
for _ in range(20):
    r = float(np.sqrt(lo * hi))
    sc.tl.leiden(b, resolution=r, flavor="igraph", n_iterations=2, directed=False,
                 random_state=args.seed, adjacency=A)
    k = b.obs["leiden"].nunique()
    if best is None or abs(k - K) < abs(best[1] - K):
        best = (r, k, b.obs["leiden"].astype(str).values.copy())
    if abs(k - K) <= 0.05 * K:
        break
    lo, hi = (r, hi) if k < K else (lo, r)
r, k, groups = best
pd.DataFrame({"group": groups}, index=a.obs_names).to_csv(out / "assignments.csv", index_label="cell_id")
sizes = pd.Series(groups).value_counts()
side = dict(params=vars(args), n_cells=int(n), target_groups=int(K), groups=int(k), leiden_resolution=r,
            median_group_size=float(sizes.median()), largest_group_share=float(sizes.max() / n),
            environment={"python": sys.version.split()[0],
                         **{m: version(m) for m in ("anndata", "scanpy", "pybanksy", "pynndescent", "leidenalg", "igraph",
                                                    "numpy", "pandas", "scipy", "scikit-learn")}})
(out / "run.json").write_text(json.dumps(side, indent=2))
record_run(out / "run.json")
print(json.dumps({k_: v for k_, v in side.items() if k_ not in ("params", "environment")}, indent=2))
