"""SEACells metacells for ONE sample, on expression only, for the niche mixing check.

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
args = p.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

a = ad.read_h5ad(args.h5ad)
a = a[(a.obs[args.sample_col].astype(str) == args.sample).values].copy()
a.obs_names_make_unique()
sc.pp.normalize_total(a, target_sum=100)
sc.pp.log1p(a)
sc.pp.pca(a, n_comps=50, random_state=args.seed)
K = a.n_obs // args.cells_per_group
t0 = time.time()
model = SEACells.core.SEACells(a, build_kernel_on="X_pca", n_SEACells=int(K),
                               n_waypoint_eigs=args.n_waypoint_eigs, convergence_epsilon=1e-5)
model.construct_kernel_matrix()
model.initialize_archetypes()
model.fit(min_iter=args.min_iter, max_iter=args.max_iter)
groups = a.obs["SEACell"].astype(str)
pd.DataFrame({"group": groups}, index=a.obs_names).to_csv(out / "assignments.csv", index_label="cell_id")
side = dict(params=vars(args), n_cells=int(a.n_obs), n_seacells_requested=int(K),
            n_seacells_used=int(groups.nunique()), minutes=round((time.time() - t0) / 60, 1),
            environment={"python": sys.version.split()[0],
                         **{m: version(m) for m in ("anndata", "scanpy", "SEACells", "numpy", "pandas", "scipy")}})
(out / "run.json").write_text(json.dumps(side, indent=2))
record_run(out / "run.json")
print(json.dumps({k: v for k, v in side.items() if k != "params"}, indent=2))
