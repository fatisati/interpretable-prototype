"""Zeng 2023: SEACells metacells per diseased mouse, then: do metacells keep near-plaque cells apart?

SEACells: same settings as baselines/seacells_baseline.py (the rare-cell task's adapter):
  - PCA: evaluation/common.compute_pca, 50 PCs (normalize 1e4, log1p).
  - Kernel: evaluation/affinity.build_affinity_graph (k=15, union), SEACells' own recipe built
    sparse-native, handed to the SEACells library via add_precomputed_kernel_matrix. This is the
    "efficient" part: the library's own kernel builder is a slow per-row Python loop.
  - n_SEACells = cells / 75 (rounded), as prepare_eval.py's cells_per_cluster=75.
  - waypoint eigs 10, convergence 1e-3, 10-100 iterations (baseline defaults).
Run per diseased mouse (about 8-10k cells each): the usual way to use SEACells, and it keeps
the mouse batch effect (results/.../batch_check/) out of the comparison.

Scoring: spatial/zeng_metacell_score.py (shared with zeng_scvi.py, so both are scored identically):
within one mouse x one brain region, enrichment / near_in_near_majority / signal_kept / purity.

Run from the repo root:
    python spatial/zeng_seacells.py                # fit SEACells (~12 min) and score
    python spatial/zeng_seacells.py --score-only   # re-score saved assignments (needs zeng_deseq2.py output)
Output: runs/spatial_metacells/zeng2023_starmap_ad/seacells/assignments.csv (per cell) and
        results/spatial_metacells/zeng2023_starmap_ad/seacells/ (scores)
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "evaluation")); sys.path.insert(0, str(ROOT / "baselines"))
from evaluation.run_record import record_run  # noqa: E402
from spatial.zeng_metacell_score import score_metacells  # noqa: E402

H5AD = Path("datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad")
GENES = Path("results/spatial_metacells/zeng2023_starmap_ad/deseq2/genes.csv")
RUN = Path("runs/spatial_metacells/zeng2023_starmap_ad/seacells")
OUT = Path("results/spatial_metacells/zeng2023_starmap_ad/seacells")
RUN.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
NPC, K, CELLS_PER_MC = 50, 15, 75
ap = argparse.ArgumentParser()
ap.add_argument("--score-only", action="store_true", help="re-score saved assignments, don't refit SEACells")
args = ap.parse_args()

t0 = time.time()
def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}")

a = ad.read_h5ad(H5AD)
o = a.obs
mice = sorted(o.loc[o["group"].astype(str) == "disease", "label"].astype(str).unique())


def fit_seacells():
    import tracking
    from affinity import build_affinity_graph
    from common import compute_pca
    from seacells_baseline import run_seacells
    tracking.start(RUN, kind="baseline", params=dict(n_pcs=NPC, k=K, cells_per_metacell=CELLS_PER_MC),
                   stages=["seacells"])
    tracking.stage("seacells")
    assign = []
    for j, m in enumerate(mice):
        tracking.progress(j, len(mice))
        sub = a[o["label"].astype(str).to_numpy() == m].copy()
        sub.obsm["X_pca"] = compute_pca(sub, None, NPC)
        kernel = build_affinity_graph(sub.obsm["X_pca"], k=K, graph_construction="union")
        n_mc = int(round(sub.n_obs / CELLS_PER_MC))
        log(f"{m}: {sub.n_obs} cells -> {n_mc} metacells, fitting")
        hard = run_seacells(sub, kernel, n_mc, n_waypoint_eigs=10, convergence_epsilon=1e-3, min_iter=10, max_iter=100)
        assign.append(pd.DataFrame({"cell_id": sub.obs_names, "mouse": m,
                                    "metacell": m + ":" + hard.reindex(sub.obs_names).astype(str).to_numpy()}))
        log(f"{m}: done")
    tracking.progress(len(mice), len(mice))
    A = pd.concat(assign).set_index("cell_id")
    A.to_csv(RUN / "assignments.csv")
    return A


A = pd.read_csv(RUN / "assignments.csv", index_col=0, dtype={"cell_id": str}) if args.score_only else fit_seacells()

summ, purity = score_metacells(a, A, GENES, OUT)
print(summ.to_string(index=False))
print("cell-type purity per mouse:", purity.round(3).to_dict())
summary = {"settings": dict(n_pcs=NPC, k=K, cells_per_metacell=CELLS_PER_MC, per="mouse",
                            scoring_strata="mouse x region_merged", genes=str(GENES)),
           "score_only": args.score_only,
           "metacells_per_mouse": A.groupby("mouse")["metacell"].nunique().to_dict(),
           "cell_type_purity_per_mouse": purity.round(3).to_dict(),
           "groups": summ.to_dict(orient="records"),
           "environment": {"python": sys.version.split()[0],
                           **{p: version(p) for p in ("SEACells", "anndata", "scanpy", "numpy", "pandas", "scikit-learn")}}}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
record_run(OUT / "summary.json")
log("done")
