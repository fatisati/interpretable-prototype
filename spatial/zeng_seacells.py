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

Scoring, per group (cell type or sub-type + near ring vs far '>50' um) and mouse; only near and
far cells of that type count (same groups and rules as zeng_pca_check.py):
  - enrichment: for each near cell, share of the OTHER cells of that type in its metacell that are
    near, divided by chance (near share of that type in that mouse). Same scale as the PCA check:
    1 = metacells mix near and far; 1 / chance = perfectly separated (reported as `max_possible`).
  - near_in_near_majority: share of near cells that sit in a metacell whose cells of that type are
    mostly (> 50%) near.
  - cell_type_purity (per mouse): mean share of a metacell's cells that are its majority type.

Run from the repo root:
    python spatial/zeng_seacells.py
Output: runs/spatial_metacells/zeng2023_starmap_ad/seacells/assignments.csv (per cell) and
        results/spatial_metacells/zeng2023_starmap_ad/seacells/ (scores)
"""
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
import tracking  # noqa: E402
from affinity import build_affinity_graph  # noqa: E402
from common import compute_pca  # noqa: E402
from seacells_baseline import run_seacells  # noqa: E402

H5AD = Path("datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad")
RUN = Path("runs/spatial_metacells/zeng2023_starmap_ad/seacells")
OUT = Path("results/spatial_metacells/zeng2023_starmap_ad/seacells")
RUN.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
NPC, K, CELLS_PER_MC = 50, 15, 75
GROUPS = [
    ("Micro 0-10", "top_level_cell_type", "Micro", ["0-10"]),
    ("Micro1 0-10", "sub_level_cell_type", "Micro1", ["0-10"]),
    ("Micro2 0-10", "sub_level_cell_type", "Micro2", ["0-10"]),
    ("Micro3 0-10", "sub_level_cell_type", "Micro3", ["0-10"]),
    ("Astro 10-30", "top_level_cell_type", "Astro", ["10-20", "20-30"]),
]
MIN_NEAR, MIN_FAR = 5, 20

t0 = time.time()
def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}")

a = ad.read_h5ad(H5AD)
o = a.obs
mice = sorted(o.loc[o["group"].astype(str) == "disease", "label"].astype(str).unique())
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
    assign.append(pd.DataFrame({"cell_id": sub.obs_names, "mouse": m, "metacell": m + ":" + hard.reindex(sub.obs_names).astype(str).to_numpy()}))
    log(f"{m}: done")
tracking.progress(len(mice), len(mice))
A = pd.concat(assign).set_index("cell_id")
A.to_csv(RUN / "assignments.csv")

# ---------- scoring ----------
d = o.loc[A.index].copy()
d["metacell"] = A["metacell"]
ring = d["plaque_ring"].astype(str)
purity = (d.groupby("metacell")["top_level_cell_type"]
          .agg(lambda s: s.value_counts(normalize=True).iloc[0]).groupby(d.groupby("metacell")["label"].first()).mean())
rows = []
for name, col, val, near_rings in GROUPS:
    for m in mice:
        g = d[(d["label"].astype(str) == m) & (d[col].astype(str) == val) & (ring.isin(near_rings) | (ring == ">50"))]
        near = g["plaque_ring"].astype(str).isin(near_rings).to_numpy()
        if near.sum() < MIN_NEAR or (~near).sum() < MIN_FAR:
            continue
        chance = (near.sum() - 1) / (len(near) - 1)
        mc = g["metacell"].to_numpy()
        tab = pd.crosstab(mc, near)
        n_near_mc = tab.get(True, 0).reindex(mc).to_numpy(); n_all_mc = tab.sum(1).reindex(mc).to_numpy()
        mates = n_all_mc[near] - 1
        share = np.where(mates > 0, (n_near_mc[near] - 1) / np.maximum(mates, 1), np.nan)
        enr = float(np.nanmean(share) / chance)
        maj = float(((n_near_mc[near] / n_all_mc[near]) > 0.5).mean())
        rows.append(dict(group=name, mouse=m, near_cells=int(near.sum()), far_cells=int((~near).sum()),
                         metacells_with_near=int(len(set(mc[near]))), enrichment=round(enr, 2),
                         max_possible=round(1 / chance, 1), near_in_near_majority=round(maj, 2),
                         near_cells_alone_in_metacell=int((mates == 0).sum())))
        log(f"{name:12s} {m:30s} near {near.sum():4d}: enrichment {enr:5.2f} (max {1 / chance:5.1f}), "
            f"near cells in near-majority metacells {maj:4.0%}")
res = pd.DataFrame(rows)
res.to_csv(OUT / "niche_mixing_by_mouse.csv", index=False)
summ = res.groupby("group").apply(lambda x: pd.Series(dict(
    mice=len(x), near_cells=int(x.near_cells.sum()),
    enrichment=round(float(np.average(x.enrichment, weights=x.near_cells)), 2),
    max_possible=round(float(np.average(x.max_possible, weights=x.near_cells)), 1),
    near_in_near_majority=round(float(np.average(x.near_in_near_majority, weights=x.near_cells)), 2)))).reset_index()
summ.to_csv(OUT / "niche_mixing_summary.csv", index=False)
print(summ.to_string(index=False))
print("cell-type purity per mouse:", purity.round(3).to_dict())
summary = {"settings": dict(n_pcs=NPC, k=K, cells_per_metacell=CELLS_PER_MC, per="mouse"),
           "metacells_per_mouse": A.groupby("mouse")["metacell"].nunique().to_dict(),
           "cell_type_purity_per_mouse": purity.round(3).to_dict(),
           "groups": summ.to_dict(orient="records"),
           "environment": {"python": sys.version.split()[0],
                           **{p: version(p) for p in ("SEACells", "anndata", "scanpy", "numpy", "pandas", "scikit-learn")}}}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
record_run(OUT / "summary.json")
log("done")
