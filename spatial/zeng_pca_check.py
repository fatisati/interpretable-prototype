"""Zeng 2023, step 4: can PCA (genes only, no positions) separate near-plaque from far cells?

PCA: evaluation/common.compute_pca, the same function the SEACells baseline uses
(normalize to 1e4, log1p, 50 PCs, all cells, all genes). So "what PCA sees" = what SEACells sees.

For each group (cell type or sub-type + near ring, vs far ring '>50' um) and each diseased mouse:
  cells     = cells of that type in that mouse that are near or far (middle rings left out)
  neighbours: each near cell's K most similar cells among those cells (PCA space)
  enrichment = (share of its neighbours that are near) / (share expected by chance)
               ~1 -> PCA mixes near and far (a gap for scProto); >>1 -> PCA separates them
  shuffled  = same with near/far labels shuffled 200 times (mean and 95th percentile)
  ceiling   = same, but the space is only the niche genes from zeng_niche_genes.py for that
              group (log-normalized, z-scored). Optimistic: those genes were picked with these
              same labels. Caveat: on sparse cells z-scoring lets rare genes dominate distances.
  niche_auc = one number per cell, niche score = mean log expression of the up genes minus mean
              of the down genes; AUC = chance a random near cell scores higher than a random far
              cell (0.5 = no difference, 1 = perfect). Also optimistic, same reason.
Within one mouse because of the batch effect (results/.../batch_check/).

Extra, for near Micro1/Micro2 cells: share of their K neighbours (among all microglia of the
mouse, any ring) that are Micro3, vs the same share for far Micro1/Micro2 cells. High for near
cells = they look like attack-mode microglia; similar to far = they sit among normal microglia.

Run from the repo root (needs zeng_niche_genes.py output):
    python spatial/zeng_pca_check.py
Output: results/spatial_metacells/zeng2023_starmap_ad/pca_check/
"""
import json
import sys
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "evaluation"))
from evaluation.run_record import record_run  # noqa: E402
from common import compute_pca  # noqa: E402

H5AD = Path("datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad")
GENES = Path("results/spatial_metacells/zeng2023_starmap_ad/niche_genes/genes.csv")
OUT = Path("results/spatial_metacells/zeng2023_starmap_ad/pca_check")
OUT.mkdir(parents=True, exist_ok=True)
K, NPC, SEED, NSHUF = 15, 50, 0, 200
MIN_NEAR, MIN_FAR = 5, 20
# (name, label column, label, near rings, niche-gene source: (level, cell_type, rings))
GROUPS = [
    ("Micro 0-10", "top_level_cell_type", "Micro", ["0-10"], ("top", "Micro", ["0-10"])),
    ("Micro1 0-10", "sub_level_cell_type", "Micro1", ["0-10"], ("sub", "Micro1", ["0-10"])),
    ("Micro2 0-10", "sub_level_cell_type", "Micro2", ["0-10"], ("sub", "Micro2", ["0-10"])),
    ("Micro3 0-10", "sub_level_cell_type", "Micro3", ["0-10"], ("sub", "Micro3", ["0-10"])),
    ("Astro 10-30", "top_level_cell_type", "Astro", ["10-20", "20-30"], ("top", "Astro", ["10-20", "20-30"])),
]

a = ad.read_h5ad(H5AD)
P = compute_pca(a, None, NPC)
L = a.copy(); sc.pp.normalize_total(L, target_sum=1e4); sc.pp.log1p(L)
o = a.obs
lab = o["label"].astype(str).to_numpy()
ring = o["plaque_ring"].astype(str).to_numpy()
dis = o["group"].astype(str).eq("disease").to_numpy()
mice = sorted(set(lab[dis]))
genes_df = pd.read_csv(GENES)
rng = np.random.default_rng(SEED)

def enrichment(space, near):
    k = min(K, len(near) - 1)
    nb = NearestNeighbors(n_neighbors=k + 1).fit(space).kneighbors(space, return_distance=False)[:, 1:]
    n_near = near.sum()
    chance = (n_near - 1) / (len(near) - 1)
    return float(near[nb[near]].mean() / chance), nb

rows = []
for name, col, val, near_rings, (glv, gct, grings) in GROUPS:
    hits = genes_df[(genes_df.level == glv) & (genes_df.cell_type == gct) & genes_df.ring.isin(grings) & genes_df.hit]
    niche_genes = sorted(set(hits.gene))
    for m in mice:
        sel = np.where((lab == m) & (o[col].astype(str).to_numpy() == val) & (np.isin(ring, near_rings) | (ring == ">50")))[0]
        near = np.isin(ring[sel], near_rings)
        if near.sum() < MIN_NEAR or (~near).sum() < MIN_FAR:
            continue
        e, nb = enrichment(P[sel], near)
        shuf = []
        for _ in range(NSHUF):
            s = rng.permutation(near)
            shuf.append(s[nb[s]].mean() / ((s.sum() - 1) / (len(s) - 1)))
        ceil = np.nan
        if len(niche_genes) >= 2:
            G = L[sel, niche_genes].X
            G = G.toarray() if hasattr(G, "toarray") else np.asarray(G)
            sd = G.std(0); G = (G - G.mean(0)) / np.where(sd > 0, sd, 1)
            ceil, _ = enrichment(G, near)
        auc = np.nan
        if len(niche_genes) >= 1:
            up = sorted(set(hits.gene[hits.mean_lfc > 0])); dn = sorted(set(hits.gene[hits.mean_lfc < 0]))
            def mean_expr(gl):
                if not gl:
                    return np.zeros(len(sel))
                X = L[sel, gl].X
                return np.asarray((X.toarray() if hasattr(X, "toarray") else X).mean(1)).ravel()
            score = mean_expr(up) - mean_expr(dn)
            from scipy.stats import mannwhitneyu
            auc = mannwhitneyu(score[near], score[~near]).statistic / (near.sum() * (~near).sum())
        rows.append(dict(group=name, mouse=m, niche_score_auc=round(float(auc), 3), near_cells=int(near.sum()), far_cells=int((~near).sum()),
                         enrichment_pca=round(e, 2), shuffled_mean=round(float(np.mean(shuf)), 2),
                         shuffled_95pct=round(float(np.quantile(shuf, 0.95)), 2),
                         enrichment_niche_genes=round(float(ceil), 2), n_niche_genes=len(niche_genes)))
        print(f"{name:12s} {m:30s} near {near.sum():4d} far {(~near).sum():5d}  PCA {e:5.2f}  "
              f"shuffled {np.mean(shuf):4.2f} (95% {np.quantile(shuf, .95):4.2f})  niche genes {ceil:5.2f}  niche AUC {auc:4.2f}")
res = pd.DataFrame(rows)
res.to_csv(OUT / "enrichment_by_mouse.csv", index=False)

# Where do near Micro1/2 cells sit: share of Micro3 among their neighbours (all microglia of the mouse)
sub = o["sub_level_cell_type"].astype(str).to_numpy()
top = o["top_level_cell_type"].astype(str).to_numpy()
rows3 = []
for m in mice:
    sel = np.where((lab == m) & (top == "Micro"))[0]
    nb = NearestNeighbors(n_neighbors=K + 1).fit(P[sel]).kneighbors(P[sel], return_distance=False)[:, 1:]
    is3 = sub[sel] == "Micro3"
    for s in ["Micro1", "Micro2"]:
        for where, rr in [("near 0-10", ["0-10"]), ("far >50", [">50"])]:
            c = (sub[sel] == s) & np.isin(ring[sel], rr)
            if c.sum() >= MIN_NEAR:
                rows3.append(dict(mouse=m, subtype=s, where=where, cells=int(c.sum()),
                                  micro3_share_of_neighbours=round(float(is3[nb[c]].mean()), 3),
                                  micro3_share_of_all_microglia=round(float(is3.mean()), 3)))
res3 = pd.DataFrame(rows3)
res3.to_csv(OUT / "micro12_neighbours_micro3.csv", index=False)
print(res3.to_string(index=False))

def wmean(d, c):
    return round(float(np.average(d[c], weights=d.near_cells)), 2)
summ = res.groupby("group").apply(lambda d: pd.Series(dict(
    mice=len(d), near_cells=int(d.near_cells.sum()), enrichment_pca=wmean(d, "enrichment_pca"),
    shuffled_95pct=wmean(d, "shuffled_95pct"), enrichment_niche_genes=wmean(d, "enrichment_niche_genes"),
    niche_score_auc=wmean(d, "niche_score_auc")))).reset_index()
summ.to_csv(OUT / "enrichment_summary.csv", index=False)
print(summ.to_string(index=False))
summary = {"k": K, "n_pcs": NPC, "pca": "evaluation/common.compute_pca (same as SEACells baseline)",
           "groups": summ.to_dict(orient="records"),
           "environment": {"python": sys.version.split()[0],
                           **{p: version(p) for p in ("anndata", "scanpy", "numpy", "pandas", "scikit-learn")}}}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
record_run(OUT / "summary.json")
