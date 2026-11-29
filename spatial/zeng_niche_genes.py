"""Zeng 2023 Alzheimer's mouse: steps 2-3 of the spatial plan (tasks/spatial_metacells.txt).

Step 2: how many cells of each cell type sit in each plaque-distance ring, per mouse.
Step 3: which genes change near plaques, inside one cell type (the "niche genes").

Niche = `plaque_ring` (distance from the cell to the nearest amyloid plaque edge, from the plaque
stain, not from expression). Only the 4 diseased mice have plaques. A tested pair is
(cell type, near ring) vs (same cell type, far ring '>50' um), in diseased mice.

Test, per gene (pseudobulk, so cells of one mouse are not treated as independent samples):
  - per mouse: sum counts of all cells of the type in the ring -> log2 CPM; mouse LFC = near - far
  - mean LFC over mice, how many mice agree in sign, paired t-test over mice (weak with 3-4 mice)
  - pooled per-cell Mann-Whitney test (overstates confidence; used only as an extra filter)
Hit = |mean LFC| >= 0.5, same sign in every usable mouse (>= 3 mice), pooled-cell FDR < 0.05,
      and >= 20 counts summed over the higher group.
Two label levels: top_level_cell_type (e.g. Micro) and sub_level_cell_type (e.g. Micro3).
Sub-level hits are the interesting ones for the task: genes that change with the niche even
inside a cluster the authors already found from expression.

Checks per hit:
  - spillover: re-fit near-vs-far per cell with a covariate = that gene's counts in neighbouring
    cells of other types (within 15 um). Survives if the near effect keeps its sign and >= half
    its size. Catches e.g. astrocyte Gfap RNA landing on a microglia cell.
  - control mice: LFC of near cells vs the same type in control mice (no plaques), and far vs
    control. A plaque-niche gene should differ near vs control, and far should be close to control.

Run from the repo root (input made by datasets/scripts/convert_zeng.py):
    python spatial/zeng_niche_genes.py
    python spatial/zeng_niche_genes.py --shuffle   # false-alarm count (rings shuffled within each mouse)
    python spatial/zeng_niche_genes.py --region Cortex   # near and far cells from the same region only
Output: results/spatial_metacells/zeng2023_starmap_ad/niche_genes/
"""
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from evaluation.run_record import record_run  # noqa: E402
import tracking  # noqa: E402  live progress page: python evaluation/dashboard.py

H5AD = Path("datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad")
import argparse  # noqa: E402
_ap = argparse.ArgumentParser()
_ap.add_argument("--shuffle", action="store_true",
                 help="shuffle plaque rings among cells of the same mouse: every hit is then a false alarm")
_ap.add_argument("--region", default=None,
                 help="use only cells of this brain region (e.g. Cortex): near and far cells then come from the same region")
ARGS = _ap.parse_args()
OUT = Path("results/spatial_metacells/zeng2023_starmap_ad/niche_genes" + ("_shuffled" if ARGS.shuffle else "")
           + (f"_{ARGS.region.lower().replace(' ', '_')}" if ARGS.region else ""))
OUT.mkdir(parents=True, exist_ok=True)

NEAR_RINGS = ["0-10", "10-20", "20-30"]
FAR = ">50"
RINGS = ["0-10", "10-20", "20-30", "30-40", "40-50", ">50"]
MIN_CELLS = 10        # per mouse, per group, for that mouse to count
MIN_MICE = 3
MIN_LFC = 0.5
MIN_COUNTS = 20
NEIGH_UM = 15.0
MAX_FAR = 5000        # far cells subsampled for the per-cell test (speed only)
UM_PER_UNIT = 0.095 / 0.3

# Genes the paper names (discovery/controls/zeng2023_starmap_ad.md on branch spatial-discovery).
PAPER = {
    ("Micro", "0-10"): ["Trem2", "Apoe", "Cst7", "Ctsb", "Cd9", "C1qa", "Ctsd", "Ccl3", "Cd63", "Cd83", "Grn"],
    ("Astro", "10-20"): ["Gfap", "Vim", "Clu"],
    ("Oligo", "10-20"): ["C4b", "Klk6", "Mobp", "Plp1", "Mbp", "Tspan2", "Cd9"],
}

t0 = time.time()
def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}")

tracking.start(OUT, kind="analysis", params=dict(min_cells=MIN_CELLS, min_mice=MIN_MICE, min_lfc=MIN_LFC),
               stages=["load", "counts", "niche genes", "checks"])
log("loading")
a = ad.read_h5ad(H5AD)
if ARGS.region:
    a = a[a.obs["region"].astype(str) == ARGS.region].copy()
X = sp.csr_matrix(a.X)
genes = np.array(a.var_names)
obs = a.obs.copy()
obs["ring"] = obs["plaque_ring"].astype(str)
if ARGS.shuffle:
    _rng = np.random.default_rng(0)
    _r = obs["ring"].to_numpy().copy(); _lab = obs["label"].astype(str).to_numpy()
    for _m in np.unique(_lab):
        _i = np.where(_lab == _m)[0]
        _r[_i] = _rng.permutation(_r[_i])
    obs["ring"] = _r
lib = np.asarray(X.sum(1)).ravel()
logn = X.multiply(1e4 / np.maximum(lib, 1)[:, None]).tocsr()
logn.data = np.log1p(logn.data)
dis = obs["group"].astype(str).eq("disease").to_numpy()
mice = sorted(obs.loc[dis, "label"].astype(str).unique())

# ---------- Step 2: counts ----------
tracking.stage("counts")
log("step 2: counting cells per cell type x ring x mouse")
rows = []
for level in ["top_level_cell_type", "sub_level_cell_type"]:
    d = obs.loc[dis]
    ct = d.groupby([level, "label", "ring"], observed=True).size().rename("cells").reset_index()
    ct = ct.rename(columns={level: "cell_type"})
    ct["level"] = level.split("_")[0]
    rows.append(ct)
counts_long = pd.concat(rows)
counts_long.to_csv(OUT / "counts_by_mouse.csv", index=False)

def wide(level):
    c = counts_long[counts_long.level == level]
    tot = c.pivot_table(index="cell_type", columns="ring", values="cells", aggfunc="sum", fill_value=0)
    mn = c.pivot_table(index="cell_type", columns="ring", values="cells", aggfunc="min", fill_value=0)
    nm = c.groupby(["cell_type", "ring"]).label.nunique().unstack(fill_value=0)
    mn = mn.where(nm.reindex_like(mn).fillna(0) == len(mice), 0)  # missing mouse -> min 0
    out = pd.DataFrame(index=tot.index)
    for r in RINGS:
        out[r] = tot.get(r, 0).astype(int).astype(str) + " (" + mn.get(r, 0).astype(int).astype(str) + ")"
    ctrl = obs.loc[~dis, f"{level}_level_cell_type"].astype(str).value_counts()
    out["control mice"] = ctrl.reindex(out.index).fillna(0).astype(int)
    return out
for lv in ["top", "sub"]:
    wide(lv).to_csv(OUT / f"counts_{lv}_level.csv")

# ---------- Step 3: niche genes ----------
xy = a.obsm["spatial"].astype(float) * UM_PER_UNIT
labels = obs["label"].astype(str).to_numpy()
neigh = {}  # per mouse: sparse cells x cells adjacency within NEIGH_UM

def adjacency(m):
    if m not in neigh:
        idx = np.where(labels == m)[0]
        tree = cKDTree(xy[idx])
        pairs = tree.query_pairs(NEIGH_UM, output_type="ndarray")
        A = sp.coo_matrix((np.ones(len(pairs) * 2), (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])),
                          shape=(len(idx), len(idx))).tocsr()
        neigh[m] = (idx, A)
    return neigh[m]

def pseudobulk(cells):
    s = np.asarray(X[cells].sum(0)).ravel()
    return s, np.log2((s + 0.5) / (s.sum() + 1) * 1e6)

def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)

def spillover_kept(ct_col, ct, ring, gi, cells_near, cells_far):
    """Fraction of the near effect left after adjusting for the gene in other-type neighbours."""
    cells = np.r_[cells_near, cells_far]
    y = logn[cells, gi].toarray().ravel()
    near = np.r_[np.ones(len(cells_near)), np.zeros(len(cells_far))]
    other = obs[ct_col].astype(str).to_numpy() != ct
    g = np.asarray(X[:, gi].todense()).ravel() * other
    s = np.zeros(len(cells))
    for m in np.unique(labels[cells]):
        idx, A = adjacency(m)
        pos = {c: i for i, c in enumerate(idx)}
        sel = np.where(labels[cells] == m)[0]
        loc = np.array([pos[c] for c in cells[sel]])
        s[sel] = np.log1p(A[loc] @ g[idx])
    mouse = pd.get_dummies(labels[cells]).to_numpy(float)
    b0 = np.linalg.lstsq(np.c_[near, mouse], y, rcond=None)[0][0]
    b1 = np.linalg.lstsq(np.c_[near, s, mouse], y, rcond=None)[0][0]
    return float(b1 / b0) if b0 != 0 else np.nan

rng = np.random.default_rng(0)
results = []
tested = []
jobs = [(level, ct, ring) for level in ["top_level_cell_type", "sub_level_cell_type"]
        for ct in sorted(obs.loc[dis, level].astype(str).unique()) for ring in NEAR_RINGS]
tracking.stage("niche genes")
for j, (level, ct, ring) in enumerate(jobs):
    tracking.progress(j, len(jobs))
    lv = level.split("_")[0]
    per_mouse = []
    for m in mice:
        base = dis & (labels == m) & (obs[level].astype(str).to_numpy() == ct)
        near = np.where(base & (obs["ring"].to_numpy() == ring))[0]
        far = np.where(base & (obs["ring"].to_numpy() == FAR))[0]
        if len(near) >= MIN_CELLS and len(far) >= MIN_CELLS:
            per_mouse.append((m, near, far))
    if len(per_mouse) < MIN_MICE:
        continue
    lfcs, cnt_near, cnt_far = [], 0, 0
    for m, near, far in per_mouse:
        sn, ln = pseudobulk(near); sf, lf = pseudobulk(far)
        lfcs.append(ln - lf); cnt_near = cnt_near + sn; cnt_far = cnt_far + sf
    L = np.vstack(lfcs)
    mean_lfc = L.mean(0)
    agree = (np.sign(L) == np.sign(mean_lfc)).sum(0)
    p_mouse = stats.ttest_1samp(L, 0, axis=0).pvalue
    all_near = np.concatenate([n for _, n, _ in per_mouse])
    all_far = np.concatenate([f for _, _, f in per_mouse])
    far_s = all_far if len(all_far) <= MAX_FAR else rng.choice(all_far, MAX_FAR, replace=False)
    p_cell = stats.mannwhitneyu(logn[all_near].toarray(), logn[far_s].toarray(), axis=0).pvalue
    p_cell = np.nan_to_num(p_cell, nan=1.0)
    q_cell = bh(p_cell)
    hi = np.where(mean_lfc > 0, cnt_near, cnt_far)
    hit = (np.abs(mean_lfc) >= MIN_LFC) & (agree == len(per_mouse)) & (q_cell < 0.05) & (hi >= MIN_COUNTS)
    tested.append(dict(level=lv, cell_type=ct, ring=ring, mice=len(per_mouse),
                       near_cells=len(all_near), far_cells=len(all_far), hits=int(hit.sum()),
                       hits_up=int((hit & (mean_lfc > 0)).sum()), hits_down=int((hit & (mean_lfc < 0)).sum())))
    log(f"step 3: {lv:3s} {ct:10s} ring {ring:5s}: {len(per_mouse)} mice, "
        f"{len(all_near)} near vs {len(all_far)} far cells, {int(hit.sum())} hits")
    paper = set(PAPER.get((ct, ring), [])) if lv == "top" else set()
    keep = np.where(hit | np.isin(genes, list(paper)))[0]
    for gi in keep:
        results.append(dict(level=lv, cell_type=ct, ring=ring, gene=genes[gi],
                            mean_lfc=round(float(mean_lfc[gi]), 3),
                            mice_agree=f"{int(agree[gi])}/{len(per_mouse)}",
                            p_mouse_ttest=float(p_mouse[gi]), q_cell=float(q_cell[gi]),
                            counts_near=int(cnt_near[gi]), counts_far=int(cnt_far[gi]),
                            hit=bool(hit[gi]), paper_gene=genes[gi] in paper,
                            _gi=int(gi), _near=all_near, _far=all_far, _ct_col=level))

log(f"checks on {len(results)} genes: spillover + control mice")
tracking.stage("checks")
ctrl_mask = ~dis
for k, r in enumerate(results):
    tracking.progress(k, len(results))
    gi, ct, level = r.pop("_gi"), r["cell_type"], r.pop("_ct_col")
    near, far = r.pop("_near"), r.pop("_far")
    r["spillover_kept"] = round(spillover_kept(level, ct, r["ring"], gi, near, far), 2)
    r["survives_spillover"] = bool(r["spillover_kept"] >= 0.5)
    # control mice, same age as each diseased mouse, pooled
    ctrl = np.where(ctrl_mask & (obs[level].astype(str).to_numpy() == ct))[0]
    if len(ctrl) >= MIN_CELLS:
        _, lc = pseudobulk(ctrl); _, ln = pseudobulk(near); _, lf = pseudobulk(far)
        r["lfc_near_vs_control"] = round(float(ln[gi] - lc[gi]), 3)
        r["lfc_far_vs_control"] = round(float(lf[gi] - lc[gi]), 3)

res = pd.DataFrame(results)
res.to_csv(OUT / "genes.csv", index=False)
pd.DataFrame(tested).to_csv(OUT / "tested_pairs.csv", index=False)

# sub-level composition of near vs far cells (is the niche change just "more Micro3 near plaques"?)
comp = (obs.loc[dis & obs["ring"].isin(RINGS)]
        .groupby(["top_level_cell_type", "ring"], observed=True)["sub_level_cell_type"]
        .value_counts(normalize=True).rename("share").reset_index())
comp = comp[comp.share > 0]
comp.to_csv(OUT / "subtype_share_by_ring.csv", index=False)

summary = {
    "input": str(H5AD), "diseased_mice": mice,
    "rules": dict(near_rings=NEAR_RINGS, far=FAR, min_cells_per_mouse=MIN_CELLS, min_mice=MIN_MICE,
                  min_abs_mean_lfc=MIN_LFC, min_counts_higher_group=MIN_COUNTS, cell_fdr=0.05,
                  spillover_radius_um=NEIGH_UM, max_far_cells_for_cell_test=MAX_FAR, seed=0),
    "pairs_tested": len(tested),
    "hits_total": int(res["hit"].sum()) if len(res) else 0,
    "hits_surviving_spillover": int((res["hit"] & res["survives_spillover"]).sum()) if len(res) else 0,
    "environment": {"python": sys.version.split()[0],
                    **{m: version(m) for m in ("anndata", "numpy", "pandas", "scipy")}},
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
record_run(OUT / "summary.json")
log("done")
print(json.dumps({k: v for k, v in summary.items() if k != "environment"}, indent=2))
