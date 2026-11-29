"""Zeng 2023: niche genes with the standard pseudobulk + DESeq2 recipe.

Recipe (as in the decoupler pseudobulk tutorial + PyDESeq2 docs; Squair 2021, Crowell 2020):
  1. Pseudobulk: sum RAW counts per (mouse x region x niche) for one cell type, diseased mice only.
     Niche = near ring(s) vs far ('>50' um). Region = `region_merged` (Cortex, Hippocampus,
     Corpus Callosum). A profile is kept only with >= 10 cells (decoupler default min_cells).
  2. Gene filter like edgeR filterByExpr: CPM >= 10 / (median library size in millions) in at
     least n samples (n = size of the smaller niche group), and >= 15 counts in total.
  3. DESeq2 (PyDESeq2): design "~ mouse + region + niche" (mouse = paired factor: near and far
     come from the same mouse; region = brain area, because near cells sit more often in cortex).
     If only one region survives the cell filter, region is dropped from the design.
     Wald test, contrast niche near vs far; size factors = median of ratios; refit_cooks=True.
  4. Niche gene = padj < 0.05 and |log2FC| >= 0.5 (>= 1.4-fold).
Also, per group, the same without region ("~ mouse + niche") to show what region changes.

--shuffle: rings shuffled among cells of the same mouse and region before pseudobulking. Every
hit is then a false alarm.

Run from the repo root:
    python spatial/zeng_deseq2.py
    python spatial/zeng_deseq2.py --shuffle
Output: results/spatial_metacells/zeng2023_starmap_ad/deseq2/ (or deseq2_shuffled/)
"""
import argparse
import json
import sys
import warnings
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pydeseq2.dds import DeseqDataSet, DefaultInference
from pydeseq2.ds import DeseqStats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.run_record import record_run  # noqa: E402

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--shuffle", action="store_true")
args = ap.parse_args()
H5AD = Path("datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad")
OUT = Path("results/spatial_metacells/zeng2023_starmap_ad/deseq2" + ("_shuffled" if args.shuffle else ""))
OUT.mkdir(parents=True, exist_ok=True)
MIN_CELLS, PADJ, MIN_LFC = 10, 0.05, 0.5
NEAR10, NEAR1030 = ["0-10"], ["10-20", "20-30"]
GROUPS = [  # (name, label column, label, near rings)
    ("Micro 0-10", "top_level_cell_type", "Micro", NEAR10),
    ("Micro 10-30", "top_level_cell_type", "Micro", NEAR1030),
    ("Astro 10-30", "top_level_cell_type", "Astro", NEAR1030),
    ("Oligo 10-30", "top_level_cell_type", "Oligo", NEAR1030),
    ("OPC 10-30", "top_level_cell_type", "OPC", NEAR1030),
    ("Endo 10-30", "top_level_cell_type", "Endo", NEAR1030),
    ("CTX-Ex 10-30", "top_level_cell_type", "CTX-Ex", NEAR1030),
    ("Micro1 0-10", "sub_level_cell_type", "Micro1", NEAR10),
    ("Micro2 0-10", "sub_level_cell_type", "Micro2", NEAR10),
    ("Micro3 0-10", "sub_level_cell_type", "Micro3", NEAR10),
    ("Astro1 10-30", "sub_level_cell_type", "Astro1", NEAR1030),
    ("Astro2 10-30", "sub_level_cell_type", "Astro2", NEAR1030),
    ("Astro3 10-30", "sub_level_cell_type", "Astro3", NEAR1030),
]
inference = DefaultInference(n_cpus=4)

a = ad.read_h5ad(H5AD)
a = a[a.obs["group"].astype(str) == "disease"].copy()
X = sp.csr_matrix(a.X)
genes = np.array(a.var_names)
o = a.obs
mouse = o["label"].astype(str).to_numpy()
region = o["region_merged"].astype(str).to_numpy()
ring = o["plaque_ring"].astype(str).to_numpy()
if args.shuffle:
    rng = np.random.default_rng(0)
    for key in np.unique(np.char.add(np.char.add(mouse.astype(str), "|"), region.astype(str))):
        i = np.where(np.char.add(np.char.add(mouse.astype(str), "|"), region.astype(str)) == key)[0]
        ring[i] = rng.permutation(ring[i])

def pseudobulk(cells, near_rings):
    niche = np.where(np.isin(ring[cells], near_rings), "near", np.where(ring[cells] == ">50", "far", ""))
    keep = niche != ""
    cells, niche = cells[keep], niche[keep]
    key = pd.Series(list(zip(mouse[cells], region[cells], niche)))
    rows, meta = [], []
    for (m, r, n), idx in key.groupby(key).groups.items():
        if len(idx) >= MIN_CELLS:
            rows.append(np.asarray(X[cells[np.asarray(idx)]].sum(0)).ravel())
            meta.append(dict(mouse=m, region=r, niche=n, cells=len(idx)))
    if not rows:
        return None, None
    meta = pd.DataFrame(meta)
    meta.index = meta.mouse + "|" + meta.region + "|" + meta.niche
    return pd.DataFrame(np.vstack(rows), index=meta.index, columns=genes), meta

def filter_by_expr(counts, meta):
    lib = counts.sum(1)
    n = int(min((meta.niche == "near").sum(), (meta.niche == "far").sum()))
    cpm_cut = 10 / (np.median(lib) / 1e6)
    cpm = counts.div(lib, axis=0) * 1e6
    return counts.columns[((cpm >= cpm_cut).sum(0) >= max(n, 1)) & (counts.sum(0) >= 15)]

def run_deseq(counts, meta, design):
    md = meta[["mouse", "region", "niche"]].astype(str).copy()
    dds = DeseqDataSet(counts=counts.astype(int), metadata=md, design=design,
                       refit_cooks=True, inference=inference, quiet=True)
    dds.deseq2()
    st = DeseqStats(dds, contrast=["niche", "near", "far"], inference=inference, quiet=True)
    st.summary()
    return st.results_df

all_rows, pairs = [], []
for name, col, val, near_rings in GROUPS:
    cells = np.where(o[col].astype(str).to_numpy() == val)[0]
    counts, meta = pseudobulk(cells, near_rings)
    if counts is None:
        continue
    # keep mice that have both a near and a far profile (paired design)
    both = meta.groupby("mouse").niche.nunique()
    meta = meta[meta.mouse.isin(both[both == 2].index)]
    counts = counts.loc[meta.index]
    n_mice = meta.mouse.nunique()
    if n_mice < 3:
        print(f"{name:14s} skipped: only {n_mice} mice with near and far profiles")
        continue
    g = filter_by_expr(counts, meta)
    regions = sorted(meta.region.unique())
    design = "~ mouse + region + niche" if len(regions) > 1 else "~ mouse + niche"
    res = run_deseq(counts[g], meta, design)
    res_nr = run_deseq(counts[g], meta, "~ mouse + niche") if len(regions) > 1 else res
    hit = (res.padj < PADJ) & (res.log2FoldChange.abs() >= MIN_LFC)
    hit_nr = (res_nr.padj < PADJ) & (res_nr.log2FoldChange.abs() >= MIN_LFC)
    for gene in res.index:
        all_rows.append(dict(group=name, gene=gene, log2fc=round(float(res.at[gene, "log2FoldChange"]), 3),
                             padj=float(res.at[gene, "padj"]) if pd.notna(res.at[gene, "padj"]) else np.nan,
                             base_mean=round(float(res.at[gene, "baseMean"]), 1), hit=bool(hit[gene]),
                             log2fc_no_region=round(float(res_nr.at[gene, "log2FoldChange"]), 3),
                             hit_no_region=bool(hit_nr[gene])))
    pairs.append(dict(group=name, design=design, mice=n_mice, regions=" ".join(regions),
                      profiles=len(meta), near_cells=int(meta[meta.niche == "near"].cells.sum()),
                      far_cells=int(meta[meta.niche == "far"].cells.sum()), genes_tested=len(g),
                      hits=int(hit.sum()), hits_up=int((hit & (res.log2FoldChange > 0)).sum()),
                      hits_down=int((hit & (res.log2FoldChange < 0)).sum()), hits_without_region=int(hit_nr.sum())))
    meta.assign(group=name).to_csv(OUT / f"profiles_{name.replace(' ', '_')}.csv")
    top = res[hit].sort_values("log2FoldChange", key=abs, ascending=False).head(10)
    print(f"{name:14s} {design:26s} {n_mice} mice, {len(meta)} profiles, {len(g)} genes: {int(hit.sum())} hits "
          f"(without region {int(hit_nr.sum())}) | " + ", ".join(f"{i}({r:+.1f})" for i, r in top.log2FoldChange.items()))
pd.DataFrame(all_rows).to_csv(OUT / "genes.csv", index=False)
P = pd.DataFrame(pairs); P.to_csv(OUT / "groups.csv", index=False)
summary = {"shuffled": args.shuffle, "rules": dict(min_cells_per_profile=MIN_CELLS, padj=PADJ, min_abs_log2fc=MIN_LFC,
           design="~ mouse + region + niche", region_column="region_merged"),
           "hits_per_group": dict(zip(P.group, P.hits)) if len(P) else {},
           "environment": {"python": sys.version.split()[0],
                           **{p: version(p) for p in ("pydeseq2", "formulaic", "anndata", "numpy", "pandas", "scipy")}}}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
record_run(OUT / "summary.json")
