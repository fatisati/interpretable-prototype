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

Scoring, per group (cell type or sub-type + near ring vs far '>50' um) and stratum = one mouse x
one brain region (`region_merged`), so cortex-vs-hippocampus can't create separation. Only near
and far cells of that type count (same groups and rules as zeng_pca_check.py):
  - enrichment: for each near cell, share of the OTHER cells of that type in its metacell (same
    stratum) that are near, divided by chance. Same scale as the PCA check: 1 = metacells mix near
    and far; 1 / chance = perfectly separated (`max_possible`).
  - near_in_near_majority: share of near cells whose metacell's cells of that type (same stratum)
    are mostly (> 50%) near.
  - signal_kept: how much of the niche signal survives metacell averaging. Replace each cell by its
    metacell's mean raw counts, add up near and far cells as in pseudobulk, and compare log2 fold
    changes with those from the cells themselves, over the DESeq2 niche genes of the top-level type
    (zeng_deseq2.py): sum(sign(lfc_cells) * lfc_metacells) / sum(|lfc_cells|). 1 = all kept, 0 = all lost.
  - cell_type_purity (per mouse): mean share of a metacell's cells that are its majority type.
Group numbers = averages over strata (>= 5 near and >= 20 far cells), weighted by near cells.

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
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "evaluation")); sys.path.insert(0, str(ROOT / "baselines"))
from evaluation.run_record import record_run  # noqa: E402

H5AD = Path("datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad")
GENES = Path("results/spatial_metacells/zeng2023_starmap_ad/deseq2/genes.csv")
RUN = Path("runs/spatial_metacells/zeng2023_starmap_ad/seacells")
OUT = Path("results/spatial_metacells/zeng2023_starmap_ad/seacells")
RUN.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
NPC, K, CELLS_PER_MC = 50, 15, 75
MIN_NEAR, MIN_FAR = 5, 20
GROUPS = [  # (name, label column, label, near rings, DESeq2 gene list)
    ("Micro 0-10", "top_level_cell_type", "Micro", ["0-10"], "Micro 0-10"),
    ("Micro1 0-10", "sub_level_cell_type", "Micro1", ["0-10"], "Micro 0-10"),
    ("Micro2 0-10", "sub_level_cell_type", "Micro2", ["0-10"], "Micro 0-10"),
    ("Micro3 0-10", "sub_level_cell_type", "Micro3", ["0-10"], "Micro 0-10"),
    ("Astro 10-30", "top_level_cell_type", "Astro", ["10-20", "20-30"], "Astro 10-30"),
]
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

# ---------- scoring ----------
d = o.loc[A.index].copy()
d["metacell"] = A["metacell"].to_numpy()
ring = d["plaque_ring"].astype(str).to_numpy()
reg = d["region_merged"].astype(str).to_numpy()
labs = d["label"].astype(str).to_numpy()
mcs = d["metacell"].to_numpy()
purity = (d.groupby("metacell")["top_level_cell_type"]
          .agg(lambda x: x.value_counts(normalize=True).iloc[0]).groupby(d.groupby("metacell")["label"].first()).mean())

X = sp.csr_matrix(a[A.index].X).astype(np.float64)
codes, _ = pd.factorize(mcs)
onehot = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))))
mc_mean = sp.diags(1 / np.asarray(onehot.sum(1)).ravel()) @ onehot @ X      # metacells x genes
smoothed = sp.csr_matrix(mc_mean[codes])                                       # each cell -> its metacell's mean
gidx = {g: i for i, g in enumerate(a.var_names)}
deseq = pd.read_csv(GENES)


def lfc(M, near):
    sn = np.asarray(M[near].sum(0)).ravel(); sf = np.asarray(M[~near].sum(0)).ravel()
    return np.log2((sn + 0.5) / (sn.sum() + 1) * 1e6) - np.log2((sf + 0.5) / (sf.sum() + 1) * 1e6)


rows = []
for name, col, val, near_rings, glist in GROUPS:
    gl = [gidx[g] for g in deseq[(deseq.group == glist) & deseq.hit].gene]
    lab_col = d[col].astype(str).to_numpy()
    for m, r in sorted(set(zip(labs, reg))):
        idx = np.where((labs == m) & (reg == r) & (lab_col == val) & (np.isin(ring, near_rings) | (ring == ">50")))[0]
        near = np.isin(ring[idx], near_rings)
        if near.sum() < MIN_NEAR or (~near).sum() < MIN_FAR:
            continue
        chance = (near.sum() - 1) / (len(near) - 1)
        mc = mcs[idx]
        n_all = pd.Series(mc).map(pd.Series(mc).value_counts()).to_numpy()
        n_near = pd.Series(mc).map(pd.Series(mc[near]).value_counts()).fillna(0).to_numpy()
        mates = n_all[near] - 1
        share = np.where(mates > 0, (n_near[near] - 1) / np.maximum(mates, 1), np.nan)
        enr = float(np.nanmean(share) / chance) if np.isfinite(share).any() else np.nan
        maj = float(((n_near[near] / n_all[near]) > 0.5).mean())
        kept = np.nan
        if gl:
            l_cells = lfc(X[idx][:, gl], near); l_mc = lfc(smoothed[idx][:, gl], near)
            kept = float((np.sign(l_cells) * l_mc).sum() / np.abs(l_cells).sum())
        rows.append(dict(group=name, mouse=m, region=r, near_cells=int(near.sum()), far_cells=int((~near).sum()),
                         enrichment=round(enr, 2), max_possible=round(1 / chance, 1),
                         near_in_near_majority=round(maj, 2), signal_kept=round(kept, 2)))
res = pd.DataFrame(rows)
res.to_csv(OUT / "niche_mixing_by_stratum.csv", index=False)


def wmean(x, c):
    v = x[c].to_numpy(float); w = x.near_cells.to_numpy(float); ok = np.isfinite(v)
    return round(float(np.average(v[ok], weights=w[ok])), 2) if ok.any() else np.nan


summ = res.groupby("group", sort=False).apply(lambda x: pd.Series(dict(
    strata=len(x), mice=x.mouse.nunique(), near_cells=int(x.near_cells.sum()),
    enrichment=wmean(x, "enrichment"), max_possible=wmean(x, "max_possible"),
    near_in_near_majority=wmean(x, "near_in_near_majority"), signal_kept=wmean(x, "signal_kept")))).reset_index()
summ.to_csv(OUT / "niche_mixing_summary.csv", index=False)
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
