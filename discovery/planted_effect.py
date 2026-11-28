"""Planted niche effect: how strong must a niche program be before a grouping picks it up?

Tier 0 of docs/roadmap.md. The answer is known by construction, so no labels are needed.

In ONE real sample:
  1. Take one cell type (--cell-type-value, default: the most abundant).
  2. Choose a tissue patch: the --patch-frac of that type's cells nearest to a random cell of
     that type. These are the "planted" cells (a spatially compact niche).
  3. Choose --n-genes genes at random among those the cell type expresses (mean count at least
     --min-gene-mean), and raise them in the planted cells: for each gene, add
     Poisson(mean count of the gene in the cell type x (2^lfc - 1)) counts, so the expected fold
     change at the type's mean is 2^lfc. Everything else in the data is left as measured.
  4. Group all cells of the sample into about n/75 groups (Leiden on expression PCA; Leiden on
     BANKSY embeddings; BANKSY with coordinates shuffled within cell type as the null).
  5. Score, within the cell type:
       lift             as in niche_mixing_check.py: how much more often planted cells share a
                        group with other planted cells than chance (1 = the grouping ignores it).
       recall_majority  share of planted cells that sit in a group where at least half of that
                        type's cells are planted (the planted state "has its own groups").
     lfc = 0 is included as the baseline: any lift there comes from the patch being a real
     piece of tissue (for expression PCA: real local expression differences; for BANKSY:
     position itself), not from the planted program.

Run from the repo root:
    python discovery/planted_effect.py --h5ad <file> --cell-type <col> --sample-col <col> --sample <value> --out <folder>

Output: <folder>/curve.csv (one row per lfc x n_genes x seed x method) and run.json.
Groups from another method cannot be passed in here, because the planted data must be given to
the method itself: use --write-planted <folder> to save each planted AnnData (counts in X, the
planted cells in obs['planted']) for a method to train on, then score its assignments with
niche_mixing_check.py --extra-groups (niche column 'planted').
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
p.add_argument("--cell-type", required=True)
p.add_argument("--sample-col", required=True)
p.add_argument("--sample", required=True)
p.add_argument("--out", required=True)
p.add_argument("--cell-type-value", default=None)
p.add_argument("--patch-frac", type=float, default=0.10)
p.add_argument("--lfcs", nargs="*", type=float, default=[0, 0.25, 0.5, 1.0, 1.5, 2.0])
p.add_argument("--n-genes", nargs="*", type=int, default=[5, 20])
p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
p.add_argument("--lambdas", nargs="*", type=float, default=[0.2])
p.add_argument("--min-gene-mean", type=float, default=0.05)
p.add_argument("--cells-per-group", type=int, default=75)
p.add_argument("--write-planted", default=None)
args = p.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

a0 = ad.read_h5ad(args.h5ad)
a0 = a0[(a0.obs[args.sample_col].astype(str) == args.sample).values].copy()
a0.obs_names_make_unique()
a0.X = sp.csr_matrix(a0.X).astype(np.float32)
ct = a0.obs[args.cell_type].astype(str).values
target = args.cell_type_value or pd.Series(ct).value_counts().index[0]
is_t = ct == target
xy = np.asarray(a0.obsm["spatial"], dtype=float)[:, :2]
K = a0.n_obs // args.cells_per_group
gene_mean_t = np.asarray(a0.X[is_t].mean(0)).ravel()
eligible = np.where(gene_mean_t >= args.min_gene_mean)[0]


def dense(X):
    return np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)


def leiden_to_k(M, seed):
    b = ad.AnnData(X=np.asarray(M, dtype=np.float32))
    sc.pp.pca(b, n_comps=20, random_state=seed)
    idx = NearestNeighbors(n_neighbors=16).fit(b.obsm["X_pca"]).kneighbors(b.obsm["X_pca"], return_distance=False)[:, 1:]
    n = b.n_obs
    A = sp.csr_matrix((np.ones(idx.size, np.float32), (np.repeat(np.arange(n), idx.shape[1]), idx.ravel())), shape=(n, n))
    A = sp.csr_matrix(A.maximum(A.T))
    lo, hi, best = 0.1, 2000.0, None
    for _ in range(18):
        r = float(np.sqrt(lo * hi))
        sc.tl.leiden(b, resolution=r, flavor="igraph", n_iterations=2, directed=False, random_state=seed, adjacency=A)
        k = b.obs["leiden"].nunique()
        if best is None or abs(k - K) < abs(best[0] - K):
            best = (k, b.obs["leiden"].astype(str).values.copy())
        if abs(k - K) <= 0.05 * K:
            break
        lo, hi = (r, hi) if k < K else (lo, r)
    return best[1]


def banksy_matrix(a, coords, lam):
    from banksy.embed_banksy import generate_banksy_matrix
    from banksy.initialize_banksy import initialize_banksy
    b = a.copy()
    b.X = dense(b.X)
    b.obsm["xy"] = np.asarray(coords, dtype=float)
    d = initialize_banksy(b, ("x", "y", "xy"), num_neighbours=15, nbr_weight_decay="scaled_gaussian", max_m=1,
                          plt_edge_hist=False, plt_nbr_weights=False, plt_agf_angles=False, plt_theta=False)
    d, m = generate_banksy_matrix(b, d, [lam], max_m=1, verbose=False)
    return dense(m.X)


def score(groups, planted):
    g = pd.DataFrame({"g": groups[is_t], "pl": planted[is_t]})
    tab = g.groupby("g")["pl"].agg(["sum", "size"])
    tab = tab[tab["size"] > 1]
    same = (tab["sum"] * (tab["sum"] - 1) / (tab["size"] - 1)).sum() / max(tab["sum"].sum(), 1)
    base = (planted[is_t].sum() - 1) / (is_t.sum() - 1)
    maj = tab.index[(tab["sum"] / tab["size"]) >= 0.5]
    recall = float(g.loc[g["g"].isin(maj), "pl"].sum() / max(planted[is_t].sum(), 1))
    return float(same / base), recall


rows = []
for seed in args.seeds:
    rng = np.random.default_rng(seed)
    t_idx = np.where(is_t)[0]
    centre = rng.choice(t_idx)
    n_pl = max(20, int(round(args.patch_frac * len(t_idx))))
    near = NearestNeighbors(n_neighbors=n_pl).fit(xy[t_idx]).kneighbors(xy[[centre]], return_distance=False)[0]
    planted = np.zeros(a0.n_obs, bool)
    planted[t_idx[near]] = True
    shuf = xy.copy()
    for c in np.unique(ct):
        i = np.where(ct == c)[0]
        shuf[i] = shuf[rng.permutation(i)]
    for ng in args.n_genes:
        genes = rng.choice(eligible, size=min(ng, len(eligible)), replace=False)
        for lfc in args.lfcs:
            a = a0.copy()
            if lfc > 0:
                X = sp.lil_matrix(a.X)
                pl_idx = np.where(planted)[0]
                for gidx in genes:
                    extra = rng.poisson(gene_mean_t[gidx] * (2 ** lfc - 1), size=len(pl_idx)).astype(np.float32)
                    X[pl_idx, gidx] = dense(a.X[pl_idx, gidx]).ravel() + extra
                a.X = sp.csr_matrix(X)
            if args.write_planted:
                w = a.copy()
                w.obs["planted"] = np.where(planted, "planted", np.where(is_t, "same type, not planted", ""))
                Path(args.write_planted).mkdir(parents=True, exist_ok=True)
                w.write_h5ad(Path(args.write_planted) / f"planted_seed{seed}_genes{ng}_lfc{lfc}.h5ad", compression="gzip")
            sc.pp.normalize_total(a, target_sum=100)
            sc.pp.log1p(a)
            methods = {"expression PCA": lambda: dense(a.X)}
            for lam in args.lambdas:
                methods[f"BANKSY lambda {lam}"] = (lambda lam=lam: banksy_matrix(a, xy, lam))
                methods[f"BANKSY lambda {lam}, coordinates shuffled within cell type"] = \
                    (lambda lam=lam: banksy_matrix(a, shuf, lam))
            for name, make in methods.items():
                groups = leiden_to_k(make(), seed)
                lift, recall = score(groups, planted)
                rows.append(dict(seed=seed, n_genes=ng, lfc=lfc, method=name, lift=round(lift, 3),
                                 recall_majority=round(recall, 3), planted_cells=int(planted.sum()),
                                 cells_of_type=int(is_t.sum()), groups=int(len(set(groups)))))
                print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(out / "curve.csv", index=False)

res = pd.DataFrame(rows)
res.to_csv(out / "curve.csv", index=False)
summary = res.groupby(["method", "n_genes", "lfc"])[["lift", "recall_majority"]].agg(["mean", "min", "max"]).round(2)
summary.to_csv(out / "summary.csv")
side = dict(params=vars(args), n_cells=int(a0.n_obs), target_cell_type=target, cells_of_type=int(is_t.sum()),
            eligible_genes=int(len(eligible)), target_groups=int(K),
            environment={"python": sys.version.split()[0],
                         **{m: version(m) for m in ("anndata", "scanpy", "pybanksy", "leidenalg", "igraph",
                                                    "numpy", "pandas", "scipy", "scikit-learn")}})
(out / "run.json").write_text(json.dumps(side, indent=2))
record_run(out / "run.json")
print(summary.to_string())
