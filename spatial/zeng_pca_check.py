"""Zeng 2023: can PCA (genes only, no positions) separate near-plaque from far cells?

PCA: evaluation/common.compute_pca, the same function the SEACells baseline uses
(normalize to 1e4, log1p, 50 PCs, all cells, all genes). So "what PCA sees" = what SEACells sees.

Scoring is done inside one stratum = one diseased mouse x one brain region (`region_merged`),
so neither the mouse batch effect nor cortex-vs-hippocampus can create the separation.
For each group (cell type or sub-type + near ring, vs far ring '>50' um) and stratum:
  cells      = cells of that type in the stratum that are near or far (middle rings left out)
  enrichment = for each near cell, share of its K most similar cells (PCA) that are near,
               divided by chance (near share in the stratum). ~1 = PCA mixes near and far.
  shuffled   = the same with near/far labels shuffled 200 times (95th percentile = noise level)
  niche AUC  = per cell, niche score = mean log expression of the DESeq2 up genes minus the down
               genes (zeng_deseq2.py, top-level cell type's list); AUC = chance a random near cell
               scores higher than a random far cell (0.5 = no difference). Optimistic, because the
               genes were picked with these labels.
Strata need >= 5 near and >= 20 far cells. Group numbers = averages over strata, weighted by near cells.

Extra, near vs far Micro1/Micro2: share of their K PCA neighbours (all microglia of the mouse)
that are Micro3 (attack mode).

Run from the repo root (needs zeng_deseq2.py output):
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
from scipy.stats import mannwhitneyu
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "evaluation"))
from evaluation.run_record import record_run  # noqa: E402
from common import compute_pca  # noqa: E402

H5AD = Path("datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad")
GENES = Path("results/spatial_metacells/zeng2023_starmap_ad/deseq2/genes.csv")
OUT = Path("results/spatial_metacells/zeng2023_starmap_ad/pca_check")
OUT.mkdir(parents=True, exist_ok=True)
K, NPC, SEED, NSHUF = 15, 50, 0, 200
MIN_NEAR, MIN_FAR = 5, 20
GROUPS = [  # (name, label column, label, near rings, DESeq2 gene list)
    ("Micro 0-10", "top_level_cell_type", "Micro", ["0-10"], "Micro 0-10"),
    ("Micro1 0-10", "sub_level_cell_type", "Micro1", ["0-10"], "Micro 0-10"),
    ("Micro2 0-10", "sub_level_cell_type", "Micro2", ["0-10"], "Micro 0-10"),
    ("Micro3 0-10", "sub_level_cell_type", "Micro3", ["0-10"], "Micro 0-10"),
    ("Astro 10-30", "top_level_cell_type", "Astro", ["10-20", "20-30"], "Astro 10-30"),
]

a = ad.read_h5ad(H5AD)
P = compute_pca(a, None, NPC)
L = a.copy(); sc.pp.normalize_total(L, target_sum=1e4); sc.pp.log1p(L)
o = a.obs
lab = o["label"].astype(str).to_numpy()
reg = o["region_merged"].astype(str).to_numpy()
ring = o["plaque_ring"].astype(str).to_numpy()
dis = o["group"].astype(str).eq("disease").to_numpy()
strata = sorted(set(zip(lab[dis], reg[dis])))
deseq = pd.read_csv(GENES)
rng = np.random.default_rng(SEED)

def mean_expr(cells, gl):
    if not gl:
        return np.zeros(len(cells))
    X = L[cells, gl].X
    return np.asarray((X.toarray() if hasattr(X, "toarray") else X).mean(1)).ravel()

rows = []
for name, col, val, near_rings, glist in GROUPS:
    hits = deseq[(deseq.group == glist) & deseq.hit]
    up, dn = sorted(hits.gene[hits.log2fc > 0]), sorted(hits.gene[hits.log2fc < 0])
    for m, r in strata:
        sel = np.where((lab == m) & (reg == r) & (o[col].astype(str).to_numpy() == val)
                       & (np.isin(ring, near_rings) | (ring == ">50")))[0]
        near = np.isin(ring[sel], near_rings)
        if near.sum() < MIN_NEAR or (~near).sum() < MIN_FAR:
            continue
        k = min(K, len(sel) - 1)
        nb = NearestNeighbors(n_neighbors=k + 1).fit(P[sel]).kneighbors(P[sel], return_distance=False)[:, 1:]
        chance = (near.sum() - 1) / (len(near) - 1)
        e = near[nb[near]].mean() / chance
        shuf = [s[nb[s]].mean() / chance for s in (rng.permutation(near) for _ in range(NSHUF))]
        score = mean_expr(sel, up) - mean_expr(sel, dn)
        auc = mannwhitneyu(score[near], score[~near]).statistic / (near.sum() * (~near).sum())
        rows.append(dict(group=name, mouse=m, region=r, near_cells=int(near.sum()), far_cells=int((~near).sum()),
                         enrichment_pca=round(float(e), 2), shuffled_95pct=round(float(np.quantile(shuf, 0.95)), 2),
                         niche_score_auc=round(float(auc), 3), niche_genes_up=len(up), niche_genes_down=len(dn)))
res = pd.DataFrame(rows)
res.to_csv(OUT / "enrichment_by_stratum.csv", index=False)

def wmean(d, c):
    return round(float(np.average(d[c], weights=d.near_cells)), 2)
summ = res.groupby("group", sort=False).apply(lambda d: pd.Series(dict(
    strata=len(d), mice=d.mouse.nunique(), near_cells=int(d.near_cells.sum()),
    enrichment_pca=wmean(d, "enrichment_pca"), shuffled_95pct=wmean(d, "shuffled_95pct"),
    niche_score_auc=wmean(d, "niche_score_auc")))).reset_index()
summ.to_csv(OUT / "enrichment_summary.csv", index=False)
print(summ.to_string(index=False))

# near vs far Micro1/2: share of Micro3 among their PCA neighbours (all microglia of the mouse)
sub = o["sub_level_cell_type"].astype(str).to_numpy(); top = o["top_level_cell_type"].astype(str).to_numpy()
rows3 = []
for m in sorted(set(lab[dis])):
    sel = np.where((lab == m) & (top == "Micro"))[0]
    nb = NearestNeighbors(n_neighbors=K + 1).fit(P[sel]).kneighbors(P[sel], return_distance=False)[:, 1:]
    is3 = sub[sel] == "Micro3"
    for s in ["Micro1", "Micro2"]:
        for where, rr in [("near 0-10", ["0-10"]), ("far >50", [">50"])]:
            c = (sub[sel] == s) & np.isin(ring[sel], rr)
            if c.sum() >= MIN_NEAR:
                rows3.append(dict(mouse=m, subtype=s, where=where, cells=int(c.sum()),
                                  micro3_share_of_neighbours=round(float(is3[nb[c]].mean()), 3)))
pd.DataFrame(rows3).to_csv(OUT / "micro12_neighbours_micro3.csv", index=False)

summary = {"k": K, "n_pcs": NPC, "strata": "mouse x region_merged", "genes": str(GENES),
           "pca": "evaluation/common.compute_pca (same as SEACells baseline)",
           "groups": summ.to_dict(orient="records"),
           "environment": {"python": sys.version.split()[0],
                           **{p: version(p) for p in ("anndata", "scanpy", "numpy", "pandas", "scikit-learn")}}}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
record_run(OUT / "summary.json")
