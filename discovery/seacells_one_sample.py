"""SEACells metacells for ONE sample, on expression only, for the niche mixing check.

With --banksy-lam the kernel is built on BANKSY instead (the task file's 'SEACells on the
same BANKSY graph' comparison).

A quick stand-alone run, not the pipeline baseline (`baselines/seacells_baseline.py` is the
one that reads the shared split, affinity graph and cluster count). Same library calls as that
baseline; the kernel here is SEACells' own, built on expression PCA.

Run from the repo root:
    python discovery/seacells_one_sample.py --h5ad <file> --sample-col section --sample section_28 --out <folder>

Output: <folder>/assignments.csv (cell id, group = SEACell id) and run.json.
Preprocessing: normalize each cell to 100 counts, log1p, all genes, PCA 50 components.
n_SEACells = number of cells // 75 (the repo's convention).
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
import SEACells

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.run_record import record_run  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--h5ad", required=True)
p.add_argument("--sample-col", required=True)
p.add_argument("--sample", required=True)
p.add_argument("--out", required=True)
p.add_argument("--cells-per-group", type=int, default=75)
p.add_argument("--n-waypoint-eigs", type=int, default=10)
p.add_argument("--min-iter", type=int, default=10)
p.add_argument("--max-iter", type=int, default=50)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--scale", action="store_true", help="z-score every gene (clipped at 10) before the expression PCA")
p.add_argument("--fast", action="store_true",
               help="the repo baseline's settings (baselines/seacells_baseline.py): kernel built sparse by "
                    "evaluation/affinity.build_affinity_graph (k=15, union) and handed to SEACells, convergence 1e-3. "
                    "Minutes instead of hours; without it SEACells builds its own kernel and uses 1e-5.")
p.add_argument("--banksy-lam", type=float, default=None,
               help="build SEACells' kernel on the PCA of the BANKSY matrix at this lambda instead of expression PCA")
args = p.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

a = ad.read_h5ad(args.h5ad)
a = a[(a.obs[args.sample_col].astype(str) == args.sample).values].copy()
a.obs_names_make_unique()
sc.pp.normalize_total(a, target_sum=100)
sc.pp.log1p(a)
if args.banksy_lam is None:
    if args.scale:
        _b = a.copy()
        sc.pp.scale(_b, max_value=10)
        sc.pp.pca(_b, n_comps=50, random_state=args.seed)
        a.obsm["X_pca"] = _b.obsm["X_pca"]
    else:
        sc.pp.pca(a, n_comps=50, random_state=args.seed)
else:                          # same BANKSY settings as discovery/niche_mixing_check.py
    from banksy.embed_banksy import generate_banksy_matrix
    from banksy.initialize_banksy import initialize_banksy
    b = a.copy()
    b.X = np.asarray(b.X.todense()) if hasattr(b.X, "todense") else np.asarray(b.X)
    b.obsm["xy"] = np.asarray(b.obsm["spatial"], dtype=float)[:, :2]
    d = initialize_banksy(b, ("x", "y", "xy"), num_neighbours=15, nbr_weight_decay="scaled_gaussian", max_m=1,
                          plt_edge_hist=False, plt_nbr_weights=False, plt_agf_angles=False, plt_theta=False)
    d, m = generate_banksy_matrix(b, d, [args.banksy_lam], max_m=1, verbose=False)
    M = m.X
    M = np.asarray(M.todense()) if hasattr(M, "todense") else np.asarray(M)
    bb = ad.AnnData(X=M.astype(np.float32))
    sc.pp.pca(bb, n_comps=50, random_state=args.seed)
    a.obsm["X_pca"] = bb.obsm["X_pca"]
K = a.n_obs // args.cells_per_group
t0 = time.time()
model = SEACells.core.SEACells(a, build_kernel_on="X_pca", n_SEACells=int(K),
                               n_waypoint_eigs=args.n_waypoint_eigs, convergence_epsilon=1e-3 if args.fast else 1e-5)
if args.fast:
    from evaluation.affinity import build_affinity_graph
    model.add_precomputed_kernel_matrix(build_affinity_graph(a.obsm["X_pca"], k=15, graph_construction="union"))
else:
    model.construct_kernel_matrix()
model.initialize_archetypes()
converged = True
try:
    model.fit(min_iter=args.min_iter, max_iter=args.max_iter)
except RuntimeWarning:            # SEACells raises when not converged, after labelling the cells
    converged = False
    print(f"SEACells did not converge in {args.max_iter} iterations; assignments are kept and marked", flush=True)
groups = a.obs["SEACell"].astype(str)
pd.DataFrame({"group": groups}, index=a.obs_names).to_csv(out / "assignments.csv", index_label="cell_id")
side = dict(params=vars(args), n_cells=int(a.n_obs), n_seacells_requested=int(K),
            n_seacells_used=int(groups.nunique()), converged=converged, minutes=round((time.time() - t0) / 60, 1),
            environment={"python": sys.version.split()[0],
                         **{m: version(m) for m in ("anndata", "scanpy", "SEACells", "numpy", "pandas", "scipy")}})
(out / "run.json").write_text(json.dumps(side, indent=2))
record_run(out / "run.json")
print(json.dumps({k: v for k, v in side.items() if k != "params"}, indent=2))
