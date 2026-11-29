"""Zeng 2023: shared scoring of metacells / clusters. Do they keep near-plaque cells apart?

Used by zeng_seacells.py (SEACells) and zeng_scvi.py (Leiden on scVI), so both baselines are
scored by exactly the same code. Input: the dataset AnnData (raw counts) and a table with one
row per cell (index = cell id) and a `metacell` column (group id, unique across mice).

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
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

MIN_NEAR, MIN_FAR = 5, 20
GROUPS = [  # (name, label column, label, near rings, DESeq2 gene list)
    ("Micro 0-10", "top_level_cell_type", "Micro", ["0-10"], "Micro 0-10"),
    ("Micro1 0-10", "sub_level_cell_type", "Micro1", ["0-10"], "Micro 0-10"),
    ("Micro2 0-10", "sub_level_cell_type", "Micro2", ["0-10"], "Micro 0-10"),
    ("Micro3 0-10", "sub_level_cell_type", "Micro3", ["0-10"], "Micro 0-10"),
    ("Astro 10-30", "top_level_cell_type", "Astro", ["10-20", "20-30"], "Astro 10-30"),
]


def _lfc(M, near):
    sn = np.asarray(M[near].sum(0)).ravel(); sf = np.asarray(M[~near].sum(0)).ravel()
    return np.log2((sn + 0.5) / (sn.sum() + 1) * 1e6) - np.log2((sf + 0.5) / (sf.sum() + 1) * 1e6)


def _wmean(x, c):
    v = x[c].to_numpy(float); w = x.near_cells.to_numpy(float); ok = np.isfinite(v)
    return round(float(np.average(v[ok], weights=w[ok])), 2) if ok.any() else np.nan


def score_metacells(a, A, genes_path, out_dir):
    """Score assignment table A (index cell id, column `metacell`) on AnnData a.
    Writes niche_mixing_by_stratum.csv and niche_mixing_summary.csv to out_dir.
    Returns (summary DataFrame, cell-type purity per mouse as a Series)."""
    d = a.obs.loc[A.index].copy()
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
    deseq = pd.read_csv(genes_path)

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
                l_cells = _lfc(X[idx][:, gl], near); l_mc = _lfc(smoothed[idx][:, gl], near)
                kept = float((np.sign(l_cells) * l_mc).sum() / np.abs(l_cells).sum())
            rows.append(dict(group=name, mouse=m, region=r, near_cells=int(near.sum()), far_cells=int((~near).sum()),
                             enrichment=round(enr, 2), max_possible=round(1 / chance, 1),
                             near_in_near_majority=round(maj, 2), signal_kept=round(kept, 2)))
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "niche_mixing_by_stratum.csv", index=False)

    summ = res.groupby("group", sort=False).apply(lambda x: pd.Series(dict(
        strata=len(x), mice=x.mouse.nunique(), near_cells=int(x.near_cells.sum()),
        enrichment=_wmean(x, "enrichment"), max_possible=_wmean(x, "max_possible"),
        near_in_near_majority=_wmean(x, "near_in_near_majority"), signal_kept=_wmean(x, "signal_kept")))).reset_index()
    summ.to_csv(out_dir / "niche_mixing_summary.csv", index=False)
    return summ, purity
