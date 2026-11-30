"""How much of a niche gene signal survives when cells are replaced by their group's mean?

Generalizes spatial/zeng_metacell_score.py (Fatemeh, PR #9) to any dataset and any method that
writes assignments.csv, and adds the reference rows the measure needs to be read:
  floor     random groups within cell type; random groups with cell types mixed
  ceilings  groups made with the niche label (within cell type);
            cells of a type sorted by their niche-gene score and cut into groups (expression
            only, but it is told which genes matter: an optimistic upper bound for any method
            that assigns cells from expression)

One COMPARISON = cells with <label_col> == <label>, near niche values against far niche values,
and a list of ground-truth niche genes. Comparisons come from a small csv (--comparisons):
    name,label_col,label,near,far,genes_group
    Astro 10-30,top_level_cell_type,Astro,10-20|20-30,>50,Astro 10-30
The genes come from --genes (csv with columns group, gene and optionally hit; rows with
hit == False are dropped), where group == genes_group.

Scores are computed inside each STRATUM (--strata columns, e.g. mouse and brain region), for
strata with at least --min-near near and --min-far far cells, then averaged weighted by near cells:
  signal_kept               sum_g sign(l_cells) * l_groups / sum_g |l_cells|, where l = log2 of
                            (summed counts of the gene / summed total counts of the cells), near
                            minus far; "groups" replaces each cell by the mean of ALL cells in
                            its group. 1 = all kept, 0 = all lost.
  signal_kept_same_type     the same, but a cell is replaced by the mean of the cells in its group
                            that share its <label_col> value. The difference to signal_kept is
                            what is lost to other cell types in the group, not to near/far mixing.
                            Caution: when a group holds only a few cells of that label, each cell
                            is mostly replaced by itself and the value drifts to 1 (random mixed
                            groups reach 0.2 to 0.6). Compare it only between methods of similar purity.
  signal_kept_list_norm     as in zeng_metacell_score.py (normalized by the sum over the listed
                            genes, not by the cells' total counts); kept for comparison.
  enrichment, max_possible  share of a near cell's same-label group mates (same stratum) that are
                            near, over chance; 1 = mixed.
  near_in_near_majority     share of near cells whose same-label group mates are mostly near.
Per method also: number of groups, median group size, purity for --purity-col.

Run from the repo root:
    python discovery/signal_kept.py --h5ad <file> --comparisons <csv> --genes <csv> \
        --niche plaque_ring --strata label region_merged --sample-col label --purity-col top_level_cell_type \
        --groups "SEACells=runs/.../assignments.csv" --out <folder>
Output: <folder>/summary.csv (method x comparison), by_stratum.csv, methods.csv, run.json.
"""
import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.run_record import record_run  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--h5ad", required=True)
p.add_argument("--comparisons", required=True)
p.add_argument("--genes", required=True)
p.add_argument("--niche", required=True)
p.add_argument("--niche-csv", default=None, help="take the niche label from this csv (cell_id, group); --niche is then only a name")
p.add_argument("--strata", nargs="+", required=True)
p.add_argument("--sample-col", required=True, help="reference groupings are built inside each sample")
p.add_argument("--purity-col", required=True)
p.add_argument("--groups", nargs="*", default=[], help='NAME=assignments.csv (columns cell_id and group or metacell); join one file per sample with +')
p.add_argument("--keep", nargs="*", default=None, help='restrict cells: one or more COLUMN=VALUE or COLUMN=V1|V2 (all must hold)')
p.add_argument("--cells-per-group", type=int, default=75)
p.add_argument("--min-near", type=int, default=5)
p.add_argument("--min-far", type=int, default=20)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--no-references", action="store_true")
p.add_argument("--out", required=True)
args = p.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

a = ad.read_h5ad(args.h5ad)
if args.keep:
    for cond in args.keep:                       # every condition must hold; values separated by |
        col, val = cond.split("=", 1)
        a = a[a.obs[col].astype(str).isin(val.split("|")).values].copy()
a.obs_names = a.obs_names.astype(str)
if args.niche_csv:
    _g = pd.read_csv(args.niche_csv, dtype=str, keep_default_na=False).set_index("cell_id")["group"]
    a.obs[args.niche] = _g.reindex(a.obs_names).fillna("").values
o = a.obs
n = a.n_obs
X = sp.csr_matrix(a.X).astype(np.float64)
lib = np.asarray(X.sum(1)).ravel()
niche = o[args.niche].astype(str).values
sample = o[args.sample_col].astype(str).values
stratum = o[args.strata].astype(str).agg("|".join, axis=1).values
purity_lab = o[args.purity_col].astype(str).values
comps = pd.read_csv(args.comparisons, dtype=str)
genes = pd.read_csv(args.genes)
if "hit" in genes:
    genes = genes[genes["hit"].astype(str).str.lower().isin(["true", "1"])]
gidx = {g: i for i, g in enumerate(a.var_names)}
comp = []
for c in comps.itertuples():
    gl = [gidx[g] for g in genes.loc[genes["group"] == c.genes_group, "gene"] if g in gidx]
    lab = o[c.label_col].astype(str).values
    near = np.isin(niche, c.near.split("|"))
    far = np.isin(niche, c.far.split("|"))
    comp.append(dict(name=c.name, label_col=c.label_col, lab=lab, is_lab=lab == c.label, near=near, far=far, genes=gl))
union = sorted({g for c in comp for g in c["genes"]})
upos = {g: i for i, g in enumerate(union)}
G = sp.csc_matrix(X)[:, union].tocsr()            # cells x listed genes, raw counts
rng = np.random.default_rng(args.seed)

# niche-gene score per cell, for the expression-only ceiling: mean log-normalized expression of the
# genes that are up near minus those that are down, with the direction taken from the cells themselves
L = sp.csr_matrix(sp.diags(100.0 / np.maximum(lib, 1)) @ G)
L.data = np.log1p(L.data)


def chunks(keys, order_val, mask=None):
    """Cut the cells of each key (only cells in mask), in the order of order_val, into groups of
    about cells-per-group. Cells outside mask get None."""
    g = np.empty(n, dtype=object)
    sel = np.arange(n) if mask is None else np.where(mask)[0]
    for k, i in pd.Series(sel).groupby(keys[sel]).groups.items():
        i = sel[np.asarray(i)]
        i = i[np.argsort(order_val[i], kind="stable")]
        for j, part in enumerate(np.array_split(i, max(1, round(len(i) / args.cells_per_group)))):
            g[part] = f"{k}|{j}"
    return g


def lfc(counts, libs, near):
    sn, sf = counts[near].sum(0), counts[~near].sum(0)
    return np.log2((sn + 0.5) / (libs[near].sum() + 1) * 1e6) - np.log2((sf + 0.5) / (libs[~near].sum() + 1) * 1e6)


def lfc_list(counts, near):
    sn, sf = counts[near].sum(0), counts[~near].sum(0)
    return np.log2((sn + 0.5) / (sn.sum() + 1) * 1e6) - np.log2((sf + 0.5) / (sf.sum() + 1) * 1e6)


def smooth(codes):
    """Mean listed-gene counts and mean total counts of each cell's group."""
    k = codes.max() + 1
    oh = sp.csr_matrix((np.ones(n), (codes, np.arange(n))), shape=(k, n))
    size = np.asarray(oh.sum(1)).ravel()
    mean_g = sp.diags(1 / size) @ (oh @ G)
    mean_lib = (oh @ lib) / size
    return np.asarray(mean_g[codes].todense()), mean_lib[codes]


def kept(l_cells, l_groups):
    return float((np.sign(l_cells) * l_groups).sum() / np.abs(l_cells).sum())


def score(name, groups, only=None):
    rows = []
    codes_all = pd.factorize(groups)[0]
    S_all, lib_all = smooth(codes_all)
    for c in comp:
        if only is not None and c["name"] != only:
            continue
        cols = [upos[g] for g in c["genes"]]
        codes_same = pd.factorize(pd.Series(groups).astype(str) + "\t" + c["lab"])[0]
        S_same, lib_same = smooth(codes_same)
        use = c["is_lab"] & (c["near"] | c["far"])
        for s in np.unique(stratum[use]):
            idx = np.where(use & (stratum == s))[0]
            near = c["near"][idx]
            if near.sum() < args.min_near or (~near).sum() < args.min_far:
                continue
            g = pd.Series(groups[idx])
            n_all = g.map(g.value_counts()).to_numpy()
            n_near = g.map(g[near].value_counts()).fillna(0).to_numpy()
            mates = n_all[near] - 1
            share = np.where(mates > 0, (n_near[near] - 1) / np.maximum(mates, 1), np.nan)
            chance = (near.sum() - 1) / (len(near) - 1)
            row = dict(method=name, comparison=c["name"], stratum=s, near_cells=int(near.sum()),
                       far_cells=int((~near).sum()),
                       enrichment=float(np.nanmean(share) / chance) if np.isfinite(share).any() and chance > 0 else np.nan,
                       max_possible=1 / chance if chance > 0 else np.nan,
                       near_in_near_majority=float(((n_near[near] / n_all[near]) > 0.5).mean()))
            if cols:
                Gc = np.asarray(G[idx][:, cols].todense())
                l_cells = lfc(Gc, lib[idx], near)
                row["signal_kept"] = kept(l_cells, lfc(S_all[idx][:, cols], lib_all[idx], near))
                row["signal_kept_same_type"] = kept(l_cells, lfc(S_same[idx][:, cols], lib_same[idx], near))
                lc = lfc_list(Gc, near)
                row["signal_kept_list_norm"] = kept(lc, lfc_list(S_all[idx][:, cols], near))
                row["mean_abs_log2fc_cells"] = float(np.abs(l_cells).mean())
            rows.append(row)
    gs = pd.Series(groups)
    size = gs.value_counts()
    pur = pd.DataFrame({"g": groups, "l": purity_lab}).groupby("g")["l"].agg(lambda x: x.value_counts(normalize=True).iloc[0])
    meta = dict(method=name, groups=int(len(size)), median_group_size=float(size.median()),
                largest_group_share=float(size.max() / n), purity=float(pur.mean()),
                purity_cell_weighted=float((pur * size.reindex(pur.index)).sum() / n))
    return rows, meta


methods = {}        # name -> groups, or name -> {comparison: groups} for the comparison-specific ceilings
F_MIX, F_TYPE = "reference: random groups (cell types mixed; floor)", "reference: random groups within cell type (floor)"
C_LAB = "reference: groups by the niche label (ceiling)"
C_SORT = "reference: cells sorted by niche-gene score (expression only; optimistic ceiling)"
if not args.no_references:
    r = rng.random(n)
    by_type = np.char.add(np.char.add(sample.astype(str), "|"), purity_lab.astype(str))
    methods[F_MIX] = chunks(sample, r)
    methods[F_TYPE] = chunks(by_type, r)
    # Ceilings are made per comparison: its cells are regrouped, all other cells keep the
    # random-within-type groups. Each is scored on its own comparison only.
    methods[C_LAB], methods[C_SORT] = {}, {}
    for c in comp:
        m = c["is_lab"]
        cols = [upos[g] for g in c["genes"]]
        g1 = methods[F_TYPE].copy()
        key = np.char.add(np.char.add(sample.astype(str), "|" + c["name"] + "|"),
                          np.where(c["near"], "near", np.where(c["far"], "far", "mid")))
        g1[m] = chunks(key, r, m)[m]
        methods[C_LAB][c["name"]] = g1
        if cols:
            use = m & (c["near"] | c["far"])
            sign = np.sign(lfc(np.asarray(G[use][:, cols].todense()), lib[use], c["near"][use]))
            sc_ = np.asarray(L[:, cols].todense()) @ sign / len(cols)
            g2 = methods[F_TYPE].copy()
            g2[m] = chunks(np.char.add(sample.astype(str), "|" + c["name"]), sc_ + 1e-9 * r, m)[m]
            methods[C_SORT][c["name"]] = g2
for spec in args.groups:
    name, path = spec.split("=", 1)
    parts = []                      # several files (one per sample) can be joined with "+"
    for k, one in enumerate(path.split("+")):
        t = pd.read_csv(one, dtype=str)
        idc = "cell_id" if "cell_id" in t else t.columns[0]
        gc = "group" if "group" in t else "metacell"
        s = t.set_index(idc)[gc]
        parts.append(s if "+" not in path else str(k) + ":" + s)
    g = pd.concat(parts).reindex(a.obs_names)
    missing = int(g.isna().sum())
    if missing:
        print(f"WARNING {name}: {missing} of {n} cells have no group; each becomes its own group", flush=True)
        g[g.isna()] = ["__none__" + str(i) for i in range(missing)]
    methods[name] = g.to_numpy(dtype=object)

rows, metas = [], []
for name, g in methods.items():
    if isinstance(g, dict):
        for cname, gg in g.items():
            r_, m_ = score(name, gg, only=cname)
            rows += r_
        m_["note"] = "one grouping per comparison; these numbers are for the last one"
    else:
        r_, m_ = score(name, g)
        rows += r_
    metas.append(m_)
    print(name, "done", flush=True)
by = pd.DataFrame(rows)
by.to_csv(out / "by_stratum.csv", index=False)
val = [c for c in ("enrichment", "max_possible", "near_in_near_majority", "signal_kept", "signal_kept_same_type",
                   "signal_kept_list_norm", "mean_abs_log2fc_cells") if c in by]


def wmean(x):
    w = x["near_cells"].to_numpy(float)
    d = {"strata": len(x), "near_cells": int(w.sum())}
    for c in val:
        v = x[c].to_numpy(float)
        ok = np.isfinite(v)
        d[c] = round(float(np.average(v[ok], weights=w[ok])), 3) if ok.any() else np.nan
    if "signal_kept" in x:
        v = x["signal_kept"].to_numpy(float)
        d["signal_kept_min_stratum"], d["signal_kept_max_stratum"] = round(float(np.nanmin(v)), 2), round(float(np.nanmax(v)), 2)
    return pd.Series(d)


summ = by.groupby(["method", "comparison"], sort=False).apply(wmean).reset_index()
summ.to_csv(out / "summary.csv", index=False)
pd.DataFrame(metas).round(4).to_csv(out / "methods.csv", index=False)
side = dict(params=vars(args), n_cells=int(n), comparisons=[dict(name=c["name"], genes=len(c["genes"])) for c in comp],
            environment={"python": sys.version.split()[0],
                         **{m: version(m) for m in ("anndata", "numpy", "pandas", "scipy")}})
(out / "run.json").write_text(json.dumps(side, indent=2))
record_run(out / "run.json")
print(summ.pivot(index="method", columns="comparison", values="signal_kept").round(2).to_string())
print(pd.DataFrame(metas).round(3).to_string(index=False))
