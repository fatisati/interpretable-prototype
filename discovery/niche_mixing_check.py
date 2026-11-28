"""First look at the gap: do expression-only cell groups mix niches within a cell type?

Not a benchmark and not a metacell method comparison (that is the job of the baselines in
`baselines/` and the pipeline in `evaluation/`). This is a quick check on ONE sample:
group the cells into about n/75 groups by Leiden on (a) expression PCA and (b) BANKSY
embeddings at several lambda, then ask, for each (cell type, niche): do cells of that type
in that niche share a group with other cells of the same type from the same niche more
often than chance?

Run from the repo root:
    python discovery/niche_mixing_check.py --h5ad <file> --cell-type celltypes --niche niches_3D \
        --sample-col section --sample section_28 --exclude-niche Excluded \
        --truth-pairs results/spatial_discovery/<dataset>/<niche>/pairs.csv --out <folder>

Measure, per (cell type c, niche n) with at least --min-cells cells:
  same_niche_share  for a cell of type c in niche n: among the OTHER type-c cells in its
                    group, the fraction that are in niche n; averaged over those cells.
  base              the same fraction if groups ignored niche: (N_cn - 1) / (N_c - 1).
  lift              same_niche_share / base. 1 = the grouping ignores the niche.
  shuffled_lift     the lift after shuffling coordinates among cells of the same type
                    (BANKSY recomputed); should fall to about 1. It tells how much of a
                    BANKSY lift is carried by the cell's own expression (what survives)
                    versus by its position (what vanishes). Only run with --shuffle-null.
Groups from another method on the same sample can be scored too (--extra-groups), e.g. SEACells
from discovery/seacells_one_sample.py.
Also per method: number of groups, median group size, cell-type purity (mean share of the
majority cell type per group, weighted by group size).

Reading: lift near 1 for expression PCA on a pair whose single-cell ground truth shows a
change = the expression-only grouping mixes that niche state with the rest (a gap).
A lift above 1 for BANKSY is expected by construction, because BANKSY uses position directly;
it is the upper reference, not evidence about expression.

Preprocessing here: normalize each cell to 100 counts, log1p, all genes (panel data).
BANKSY: pybanksy, k_geom 15, scaled-gaussian decay, max_m 1; PCA 20 components; exact kNN 15
(unweighted, symmetrized); Leiden (igraph flavour) with the resolution searched to reach the target number of groups.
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
p.add_argument("--niche", required=True)
p.add_argument("--sample-col", required=True)
p.add_argument("--sample", required=True)
p.add_argument("--out", required=True)
p.add_argument("--exclude-niche", nargs="*", default=["", "multiple"])
p.add_argument("--truth-pairs", default=None, help="pairs.csv from niche_ground_truth.py")
p.add_argument("--lambdas", nargs="*", type=float, default=[0.2, 0.8])
p.add_argument("--cells-per-group", type=int, default=75)
p.add_argument("--min-cells", type=int, default=50)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--shuffle-null", action="store_true")
p.add_argument("--extra-groups", nargs="*", default=[],
               help="NAME=assignments.csv from another method (columns cell_id, group), same sample")
args = p.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

a = ad.read_h5ad(args.h5ad)
a = a[(a.obs[args.sample_col].astype(str) == args.sample).values].copy()
a.obs_names_make_unique()
sc.pp.normalize_total(a, target_sum=100)
sc.pp.log1p(a)
ct = a.obs[args.cell_type].astype(str).values
ni = a.obs[args.niche].astype(str).values
K = a.n_obs // args.cells_per_group
rng = np.random.default_rng(args.seed)


def leiden_to_k(X):
    """Leiden on a kNN graph of X, resolution searched until the group count is within 5% of K."""
    b = ad.AnnData(X=np.asarray(X, dtype=np.float32))
    sc.pp.pca(b, n_comps=20, random_state=args.seed)
    # Exact kNN graph built here (scanpy 1.11.5's neighbour helper fails with scipy 1.17 sparse
    # arrays). Edges are unweighted and symmetrized: i-j if either is among the other's 15 nearest.
    nn = NearestNeighbors(n_neighbors=16).fit(b.obsm["X_pca"])
    idx = nn.kneighbors(return_distance=False, X=b.obsm["X_pca"])[:, 1:]
    n = b.n_obs
    A = sp.csr_matrix((np.ones(idx.size, np.float32), (np.repeat(np.arange(n), idx.shape[1]), idx.ravel())),
                      shape=(n, n))
    A = sp.csr_matrix(A.maximum(A.T))
    lo, hi, best = 0.1, 2000.0, None
    for _ in range(18):
        r = float(np.sqrt(lo * hi))
        sc.tl.leiden(b, resolution=r, flavor="igraph", n_iterations=2, directed=False,
                     random_state=args.seed, adjacency=A)
        k = b.obs["leiden"].nunique()
        if best is None or abs(k - K) < abs(best[1] - K):
            best = (r, k, b.obs["leiden"].astype(str).values.copy())
        if abs(k - K) <= 0.05 * K:
            break
        lo, hi = (r, hi) if k < K else (lo, r)
    return best


def banksy_matrix(coords, lam):
    from banksy.embed_banksy import generate_banksy_matrix
    from banksy.initialize_banksy import initialize_banksy
    b = a.copy()
    b.X = np.asarray(b.X.todense()) if hasattr(b.X, "todense") else np.asarray(b.X)
    b.obsm["xy"] = np.asarray(coords, dtype=float)[:, :2]
    d = initialize_banksy(b, ("x", "y", "xy"), num_neighbours=15, nbr_weight_decay="scaled_gaussian",
                          max_m=1, plt_edge_hist=False, plt_nbr_weights=False, plt_agf_angles=False,
                          plt_theta=False)
    d, m = generate_banksy_matrix(b, d, [lam], max_m=1, verbose=False)
    X = m.X
    return np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)


def score(groups):
    df = pd.DataFrame({"g": groups, "c": ct, "n": ni})
    n_gc = df.groupby(["g", "c"]).size()
    purity = float(n_gc.groupby("g").max().sum() / len(df))
    use = ~df["n"].isin(args.exclude_niche)
    n_gcn = df[use].groupby(["g", "c", "n"]).size().rename("k").reset_index()
    n_gcn["m"] = n_gc.reindex(pd.MultiIndex.from_frame(n_gcn[["g", "c"]])).values
    n_gcn = n_gcn[n_gcn["m"] > 1]
    n_gcn["w"] = n_gcn["k"] * (n_gcn["k"] - 1) / (n_gcn["m"] - 1)
    same = n_gcn.groupby(["c", "n"])["w"].sum() / n_gcn.groupby(["c", "n"])["k"].sum()
    N_c = df.groupby("c").size()
    N_cn = df[use].groupby(["c", "n"]).size()
    res = pd.DataFrame({"cells": N_cn, "same_niche_share": same})
    res["base"] = (res["cells"] - 1) / (N_c.reindex(res.index.get_level_values("c")).values - 1)
    res["lift"] = res["same_niche_share"] / res["base"]
    res = res[res["cells"] >= args.min_cells].reset_index().rename(columns={"c": "cell_type", "n": "niche"})
    sizes = df.groupby("g").size()
    return res, dict(groups=int(len(sizes)), median_group_size=float(sizes.median()),
                     largest_group_share=float(sizes.max() / len(df)), cell_type_purity=round(purity, 3))


coords = a.obsm["spatial"]
methods = {"expression PCA": lambda: np.asarray(a.X.todense()) if hasattr(a.X, "todense") else np.asarray(a.X)}
for lam in args.lambdas:
    methods[f"BANKSY lambda {lam}"] = (lambda lam=lam: banksy_matrix(coords, lam))
if args.shuffle_null:
    shuf = np.array(coords, dtype=float)
    for c in np.unique(ct):                      # shuffle positions among cells of one type
        idx = np.where(ct == c)[0]
        shuf[idx] = shuf[rng.permutation(idx)]
    for lam in args.lambdas:
        methods[f"BANKSY lambda {lam}, coordinates shuffled within cell type"] = \
            (lambda lam=lam: banksy_matrix(shuf, lam))

per_pair, summary = [], []
for name, make in methods.items():
    r, k, groups = leiden_to_k(make())
    res, info = score(groups)
    res.insert(0, "method", name)
    per_pair.append(res)
    summary.append(dict(method=name, leiden_resolution=round(r, 3), **info))
    print(name, info, flush=True)

a_names = pd.Index(a.obs_names)
for spec in args.extra_groups:           # groups made elsewhere, e.g. discovery/seacells_one_sample.py
    name, path = spec.split("=", 1)
    g = pd.read_csv(path, index_col="cell_id")["group"].astype(str)
    g.index = g.index.astype(str)
    assert a_names.isin(g.index).all(), f"{path} does not cover every cell of this sample"
    res, info = score(g.reindex(a_names).values)
    res.insert(0, "method", name)
    per_pair.append(res)
    summary.append(dict(method=name, leiden_resolution=np.nan, **info))
    print(name, info, flush=True)

per_pair = pd.concat(per_pair)
if args.truth_pairs:
    t = pd.read_csv(args.truth_pairs)
    t["changes_at_single_cell_level"] = t["genes_changed_not_flagged"].fillna(0) > 0
    per_pair = per_pair.merge(t[["cell_type", "niche", "tested", "changes_at_single_cell_level",
                                 "genes_changed_not_flagged"]], on=["cell_type", "niche"], how="left")
per_pair.to_csv(out / "per_pair.csv", index=False)
summary = pd.DataFrame(summary)
med = per_pair.groupby("method")["lift"].median().rename("median_lift_all_pairs")
summary = summary.merge(med, left_on="method", right_index=True)
if args.truth_pairs:
    for flag, col in [(True, "median_lift_pairs_that_change"), (False, "median_lift_pairs_that_do_not")]:
        m = per_pair[per_pair["changes_at_single_cell_level"] == flag].groupby("method")["lift"].median().rename(col)
        summary = summary.merge(m, left_on="method", right_index=True, how="left")
summary.to_csv(out / "summary.csv", index=False)
side = dict(params=vars(args), n_cells=int(a.n_obs), target_groups=int(K),
            environment={"python": sys.version.split()[0],
                         **{m: version(m) for m in ("anndata", "scanpy", "pybanksy", "leidenalg", "igraph",
                                                    "numpy", "pandas", "scipy", "scikit-learn")}})
(out / "run.json").write_text(json.dumps(side, indent=2))
record_run(out / "run.json")
print(summary.to_string(index=False))
