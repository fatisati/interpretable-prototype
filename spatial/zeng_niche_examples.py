"""Zeng 2023: show the numbers behind the niche-gene test (zeng_niche_genes.py), and try the
per-mouse single-cell alternative.

Groups: microglia 0-10 um vs >50 um; astrocytes 10-30 um vs >50 um. Diseased mice only.

Writes (results/spatial_metacells/zeng2023_starmap_ad/niche_examples/):
  cells_per_mouse.csv   cells added up per mouse and group, and % of them in cortex
  gene_numbers.csv      per gene and mouse: summed counts, CPM near/far, log2FC, % cells with >= 1 count
  per_mouse_sc_dge.csv  alternative: single-cell Wilcoxon test inside each mouse (BH FDR < 0.05,
                        |log2FC| >= 0.5), then genes found in every mouse vs in our test
  (the figures moved to zeng_figures.py)

Run from the repo root (needs zeng_niche_genes.py output):
    python spatial/zeng_niche_examples.py
"""
import json
import sys
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.run_record import record_run  # noqa: E402

H5AD = Path("datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad")
GENES = Path("results/spatial_metacells/zeng2023_starmap_ad/niche_genes/genes.csv")
OUT = Path("results/spatial_metacells/zeng2023_starmap_ad/niche_examples")
OUT.mkdir(parents=True, exist_ok=True)
GROUPS = {"Micro 0-10": ("Micro", ["0-10"]), "Astro 10-30": ("Astro", ["10-20", "20-30"])}
SHOW = {"Micro 0-10": ["Cst7", "Apoe", "Trem2", "Gpnmb", "Ccl3", "Cd9", "Ctsb", "Tyrobp", "Spp1", "C1qa", "P2ry12", "Sparc"],
        "Astro 10-30": ["Gfap", "Vim", "Gsn", "Stat3", "Mt1", "Cd9", "Clu", "Slc1a3"]}

a = ad.read_h5ad(H5AD)
X = sp.csr_matrix(a.X)
genes = np.array(a.var_names); gidx = {g: i for i, g in enumerate(genes)}
o = a.obs
lab = o["label"].astype(str).to_numpy(); top = o["top_level_cell_type"].astype(str).to_numpy()
ring = o["plaque_ring"].astype(str).to_numpy(); region = o["region"].astype(str).to_numpy()
mice = sorted(set(lab[o["group"].astype(str).to_numpy() == "disease"]))
short = {m: m.replace("months-disease-replicate_", "mo rep") for m in mice}
lib = np.asarray(X.sum(1)).ravel()
logn = sp.diags(1e4 / np.maximum(lib, 1)) @ X; logn = logn.tocsr(); logn.data = np.log1p(logn.data)

def cells(m, t, rings):
    return np.where((lab == m) & (top == t) & np.isin(ring, rings))[0]

rows_c, rows_g, rows_d = [], [], []
lfc = {}
ours = pd.read_csv(GENES)
for gname, (t, near_r) in GROUPS.items():
    hits_ours = set(ours[(ours.level == "top") & (ours.cell_type == t) & ours.ring.isin(near_r) & ours.hit].gene)
    per_mouse_sig = []
    for m in mice:
        n, f = cells(m, t, near_r), cells(m, t, [">50"])
        rows_c.append(dict(group=gname, mouse=m, near_cells=len(n), far_cells=len(f),
                           near_pct_cortex=round(100 * float((region[n] == "Cortex").mean()), 0) if len(n) else np.nan,
                           far_pct_cortex=round(100 * float((region[f] == "Cortex").mean()), 0)))
        sn = np.asarray(X[n].sum(0)).ravel(); sf = np.asarray(X[f].sum(0)).ravel()
        cpm_n = (sn + 0.5) / (sn.sum() + 1) * 1e6; cpm_f = (sf + 0.5) / (sf.sum() + 1) * 1e6
        l2 = np.log2(cpm_n / cpm_f)
        if len(n) >= 10:
            lfc[(gname, m)] = l2
        for g in SHOW[gname]:
            i = gidx[g]
            rows_g.append(dict(group=gname, gene=g, mouse=m, near_cells=len(n), far_cells=len(f),
                               counts_near=int(sn[i]), counts_far=int(sf[i]),
                               cpm_near=round(float(cpm_n[i]), 1), cpm_far=round(float(cpm_f[i]), 1),
                               log2fc=round(float(l2[i]), 2),
                               pct_cells_near=round(100 * float((X[n][:, i] > 0).mean()), 1),
                               pct_cells_far=round(100 * float((X[f][:, i] > 0).mean()), 1)))
        # alternative: single-cell Wilcoxon inside this mouse
        if len(n) >= 10:
            A, B = logn[n].toarray(), logn[f].toarray()
            p = np.nan_to_num(stats.mannwhitneyu(A, B, axis=0).pvalue, nan=1.0)
            o_ = np.argsort(p); q = np.empty_like(p)
            q[o_] = np.minimum.accumulate((p[o_] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
            sig = set(genes[(q < 0.05) & (np.abs(l2) >= 0.5)])
            per_mouse_sig.append(sig)
            rows_d.append(dict(group=gname, mouse=m, near_cells=len(n), genes_found=len(sig)))
    in_all = set.intersection(*per_mouse_sig) if per_mouse_sig else set()
    in_3 = {g for g in set.union(*per_mouse_sig) if sum(g in s for s in per_mouse_sig) >= len(per_mouse_sig) - 1}
    rows_d.append(dict(group=gname, mouse="found in every mouse", near_cells=np.nan, genes_found=len(in_all)))
    rows_d.append(dict(group=gname, mouse="found in all but one mouse", near_cells=np.nan, genes_found=len(in_3)))
    rows_d.append(dict(group=gname, mouse="our test (zeng_niche_genes.py)", near_cells=np.nan, genes_found=len(hits_ours)))
    rows_d.append(dict(group=gname, mouse="overlap: every mouse AND our test", near_cells=np.nan, genes_found=len(in_all & hits_ours)))
pd.DataFrame(rows_c).to_csv(OUT / "cells_per_mouse.csv", index=False)
G = pd.DataFrame(rows_g); G.to_csv(OUT / "gene_numbers.csv", index=False)
D = pd.DataFrame(rows_d); D.to_csv(OUT / "per_mouse_sc_dge.csv", index=False)
print(pd.DataFrame(rows_c).to_string(index=False)); print(D.to_string(index=False))

side = OUT / "summary.json"
side.write_text(json.dumps({"environment": {"python": sys.version.split()[0],
                **{p: version(p) for p in ("anndata", "numpy", "pandas", "scipy")}}}, indent=2))
record_run(side)
