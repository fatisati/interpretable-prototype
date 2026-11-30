"""scVIVA on ONE sample, then Leiden groups on its latent space, for the niche mixing check.

scVIVA (scvi-tools `scvi.external.SCVIVA`; Levy et al. 2025) is the closest published method to
scProto's spatial claim: the encoder sees a cell's own expression only, and the model is
trained to also predict the cell's niche (neighbour cell-type composition and neighbours'
expression embedding). Note that scVIVA is GIVEN the cell-type labels (to describe niches),
which scProto and the other groupings here are not.

A quick stand-alone run, not a pipeline baseline. Steps: scVI on the counts (expression
embedding) -> SCVIVA.preprocessing_anndata (k nearest spatial neighbours) -> SCVIVA -> latent
-> exact kNN 15 -> Leiden to about n/75 groups.

Run from the repo root:
    python discovery/scviva_one_sample.py --h5ad <file> --cell-type <col> --sample-col <col> --sample <value> --out <folder>
    add --shuffle-coords to train on coordinates shuffled among cells of the same type (the null)

Output: <folder>/assignments.csv (cell_id, group), latent.npy, run.json; also assignments_scvi.csv
(Leiden on the scVI latent of the first step, an expression-only baseline).
"""
import argparse
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import scvi
from scvi.external import SCVIVA
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.run_record import record_run  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--h5ad", required=True)
p.add_argument("--cell-type", required=True)
p.add_argument("--sample-col", required=True)
p.add_argument("--sample", required=True)
p.add_argument("--out", required=True)
p.add_argument("--shuffle-coords", action="store_true")
p.add_argument("--labels-from-leiden", type=float, default=None,
               help="do not use --cell-type: give scVIVA unsupervised labels instead (Leiden at this resolution on a "
                    "15-NN graph of the 30-PC PCA of gene-scaled log-normalized expression)")
p.add_argument("--k-nn", type=int, default=20)
p.add_argument("--scvi-epochs", type=int, default=100)
p.add_argument("--scviva-epochs", type=int, default=200)
p.add_argument("--accelerator", default="cpu")
p.add_argument("--cells-per-group", type=int, default=75)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
scvi.settings.seed = args.seed

a = ad.read_h5ad(args.h5ad)
a = a[(a.obs[args.sample_col].astype(str) == args.sample).values].copy()
a.obs_names_make_unique()
a.layers["counts"] = sp.csr_matrix(a.X).astype(np.float32)
a.obs["cell_type"] = a.obs[args.cell_type].astype(str).astype("category")
if args.labels_from_leiden is not None:
    _b = a.copy()
    sc.pp.normalize_total(_b, target_sum=100)
    sc.pp.log1p(_b)
    sc.pp.scale(_b, max_value=10)
    sc.pp.pca(_b, n_comps=30, random_state=args.seed)
    _i = NearestNeighbors(n_neighbors=16).fit(_b.obsm["X_pca"]).kneighbors(_b.obsm["X_pca"], return_distance=False)[:, 1:]
    _A = sp.csr_matrix((np.ones(_i.size, np.float32), (np.repeat(np.arange(_b.n_obs), 15), _i.ravel())), shape=(_b.n_obs, _b.n_obs))
    sc.tl.leiden(_b, resolution=args.labels_from_leiden, flavor="igraph", n_iterations=2, directed=False,
                 random_state=args.seed, adjacency=sp.csr_matrix(_A.maximum(_A.T)))
    a.obs["cell_type"] = ("c" + _b.obs["leiden"].astype(str)).astype("category").values
    print("unsupervised labels:", a.obs["cell_type"].nunique(), flush=True)
a.obs["sample_for_scviva"] = args.sample      # scVIVA needs a sample column even for one sample
xy = np.asarray(a.obsm["spatial"], dtype=np.float64)[:, :2]
if args.shuffle_coords:
    rng = np.random.default_rng(args.seed)
    ct = a.obs["cell_type"].astype(str).values
    for c in np.unique(ct):
        i = np.where(ct == c)[0]
        xy[i] = xy[rng.permutation(i)]
a.obsm["spatial"] = xy

t0 = time.time()
scvi.model.SCVI.setup_anndata(a, layer="counts")
m0 = scvi.model.SCVI(a, n_latent=10)
m0.train(max_epochs=args.scvi_epochs, accelerator=args.accelerator)
a.obsm["X_scVI"] = m0.get_latent_representation()
SCVIVA.preprocessing_anndata(a, k_nn=args.k_nn, sample_key="sample_for_scviva", labels_key="cell_type", cell_coordinates_key="spatial",
                             expression_embedding_key="X_scVI")
SCVIVA.setup_anndata(a, layer="counts", sample_key="sample_for_scviva", labels_key="cell_type", cell_coordinates_key="spatial",
                     expression_embedding_key="X_scVI")
m1 = SCVIVA(a)
m1.train(max_epochs=args.scviva_epochs, accelerator=args.accelerator)
Z = np.asarray(m1.get_latent_representation())
np.save(out / "latent.npy", Z)
minutes = (time.time() - t0) / 60

K = a.n_obs // args.cells_per_group
n = a.n_obs


def leiden_to_k(E):
    idx = NearestNeighbors(n_neighbors=16).fit(E).kneighbors(E, return_distance=False)[:, 1:]
    A = sp.csr_matrix((np.ones(idx.size, np.float32), (np.repeat(np.arange(n), idx.shape[1]), idx.ravel())), shape=(n, n))
    A = sp.csr_matrix(A.maximum(A.T))
    b = ad.AnnData(X=np.asarray(E, dtype=np.float32))
    lo, hi, best = 0.1, 5000.0, None
    for _ in range(20):
        r = float(np.sqrt(lo * hi))
        sc.tl.leiden(b, resolution=r, flavor="igraph", n_iterations=2, directed=False, random_state=args.seed, adjacency=A)
        k = b.obs["leiden"].nunique()
        if best is None or abs(k - K) < abs(best[1] - K):
            best = (r, k, b.obs["leiden"].astype(str).values.copy())
        if abs(k - K) <= 0.05 * K:
            break
        lo, hi = (r, hi) if k < K else (lo, r)
    return best


best = leiden_to_k(Z)
pd.DataFrame({"group": best[2]}, index=a.obs_names).to_csv(out / "assignments.csv", index_label="cell_id")
# by-product: Leiden on the scVI latent that scVIVA starts from (an expression-only baseline, one sample, no batch)
best_scvi = leiden_to_k(np.asarray(a.obsm["X_scVI"]))
pd.DataFrame({"group": best_scvi[2]}, index=a.obs_names).to_csv(out / "assignments_scvi.csv", index_label="cell_id")
side = dict(params=vars(args), n_cells=int(n), target_groups=int(K), groups=int(best[1]),
            leiden_resolution=best[0], training_minutes=round(minutes, 1),
            environment={"python": sys.version.split()[0],
                         **{m: version(m) for m in ("scvi-tools", "torch", "anndata", "scanpy", "leidenalg",
                                                    "igraph", "numpy", "pandas", "scipy", "scikit-learn")}})
(out / "run.json").write_text(json.dumps(side, indent=2))
record_run(out / "run.json")
print(json.dumps({k_: v for k_, v in side.items() if k_ not in ("params", "environment")}, indent=2))
