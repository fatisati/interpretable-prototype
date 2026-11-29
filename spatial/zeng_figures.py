"""Zeng 2023: the five figures of datasets/zeng2023_starmap_ad.md.

fig1_tissue_map.png    what "niche" means: one mouse, plaques, microglia/astrocytes coloured near vs far
fig2_volcano.png       DESeq2 niche genes (real distances) next to the same test on shuffled distances
fig3_niche_score.png   per-cell niche score, near vs far: cells differ but overlap a lot
fig4_umap_mixing.png   cells laid out by expression similarity (UMAP of the baseline PCA): near cells
                       sit scattered among far cells, not in their own group
fig5_averaging.png     gene by gene: near/far fold change in single cells vs after SEACells and Leiden-on-scVI
                       averaging (each cell replaced by its group's mean raw counts; same maths as
                       signal_kept in zeng_metacell_score.py). Idea taken from branch zeng-doc-clarity.
fig6_signal_kept.png   SEACells vs Leiden-on-scVI: share of the niche signal that survives averaging

Inputs: the processed .h5ad and the results of zeng_deseq2.py (+ --shuffle), zeng_seacells.py and
zeng_scvi.py. Colours: near = blue, far = orange (validated pair); SEACells = aqua, scVI = violet.

Run from the repo root:
    python spatial/zeng_figures.py
Output: results/spatial_metacells/zeng2023_starmap_ad/figures/
"""
import json
import sys
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "evaluation"))
from evaluation.run_record import record_run  # noqa: E402
from common import compute_pca  # noqa: E402

H5AD = Path("datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad")
RAW = Path("datasets/raw/zeng2023_starmap_ad")
R = Path("results/spatial_metacells/zeng2023_starmap_ad")
OUT = R / "figures"
OUT.mkdir(parents=True, exist_ok=True)
UM = 0.095 / 0.3                      # um per coordinate unit (convert_zeng.py)
MOUSE = "13months-disease-replicate_1"
NEAR, FAR, MID, BG = "#2a78d6", "#eb6834", "#c9c9c4", "#e4e4e0"
SEA, SCVI = "#1baf7a", "#6250d6"
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e3"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})


def clean(ax, grid="y"):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
        ax.set_axisbelow(True)


a = ad.read_h5ad(H5AD)
o = a.obs
lab = o["label"].astype(str).to_numpy(); top = o["top_level_cell_type"].astype(str).to_numpy()
sub = o["sub_level_cell_type"].astype(str).to_numpy(); ring = o["plaque_ring"].astype(str).to_numpy()
reg = o["region_merged"].astype(str).to_numpy(); dis = o["group"].astype(str).eq("disease").to_numpy()
xy = a.obsm["spatial"].astype(float) * UM
deseq = pd.read_csv(R / "deseq2/genes.csv"); shuf = pd.read_csv(R / "deseq2_shuffled/genes.csv")
L = a.copy(); sc.pp.normalize_total(L, target_sum=1e4); sc.pp.log1p(L)
GROUPS = {"Microglia, 0–10 µm vs >50 µm": ("Micro", ["0-10"], "Micro 0-10"),
          "Astrocytes, 10–30 µm vs >50 µm": ("Astro", ["10-20", "20-30"], "Astro 10-30")}


def niche_score(cells, glist):
    h = deseq[(deseq.group == glist) & deseq.hit]
    def m(gl):
        if not len(gl):
            return np.zeros(len(cells))
        X = L[cells, list(gl)].X
        return np.asarray((X.toarray() if hasattr(X, "toarray") else X).mean(1)).ravel()
    return m(h.gene[h.log2fc > 0]) - m(h.gene[h.log2fc < 0])


# ---------- fig 1: tissue map ----------
pl = pd.read_csv(RAW / f"plaque_{MOUSE}.csv")
pl_xy = pl[["m.cx", "m.cy"]].to_numpy() * UM; pl_r = pl["s.radius.mean"].to_numpy() * UM
mm = lab == MOUSE
micro_near = np.where(mm & (top == "Micro") & (ring == "0-10"))[0]
d2 = ((xy[micro_near][:, None, :] - pl_xy[None]) ** 2).sum(-1)
best = np.bincount(d2.argmin(1), minlength=len(pl)).argmax()        # plaque with most touching microglia
cx, cy = pl_xy[best]; W = 160
win = mm & (np.abs(xy[:, 0] - cx) < W) & (np.abs(xy[:, 1] - cy) < W)
fig, axes = plt.subplots(1, 2, figsize=(12, 6.2))
for ax, (ct, near_r, title) in zip(axes, [("Micro", ["0-10"], "Microglia: near = within 10 µm of a plaque"),
                                          ("Astro", ["10-20", "20-30"], "Astrocytes: near = 10–30 µm from a plaque")]):
    ax.scatter(xy[win, 0], xy[win, 1], s=6, color=BG, lw=0, label="other cells")
    for (px, py), pr in zip(pl_xy, pl_r):
        if abs(px - cx) < W + 60 and abs(py - cy) < W + 60:
            ax.add_patch(Circle((px, py), pr, facecolor="#444444", edgecolor="none", alpha=0.85, zorder=2))
            for d in ([10] if ct == "Micro" else [10, 30]):
                ax.add_patch(Circle((px, py), pr + d, fill=False, ls="--", lw=0.8, edgecolor=MUTED, zorder=2))
    t = win & (top == ct)
    for rr, col, size, name in [([r for r in ["0-10", "10-20", "20-30", "30-40", "40-50"] if r not in near_r], MID, 14, "in between (not used)"),
                                ([">50"], FAR, 18, "far (> 50 µm)"), (near_r, NEAR, 30, "near")]:
        c = t & np.isin(ring, rr)
        ax.scatter(xy[c, 0], xy[c, 1], s=size, color=col, edgecolor="white", lw=0.6, zorder=3, label=f"{ct.lower()}: {name}")
    ax.scatter([], [], s=60, color="#444444", label="plaque (from the stain)")
    ax.set_xlim(cx - W, cx + W); ax.set_ylim(cy - W, cy + W); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, loc="left")
    ax.plot([cx - W + 15, cx - W + 65], [cy - W + 15] * 2, color=INK, lw=2); ax.text(cx - W + 40, cy - W + 22, "50 µm", ha="center", color=INK)
    ax.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.9)
fig.suptitle(f"What a niche is: one patch of brain ({MOUSE}). Dashed rings = 10 and 30 µm from the plaque edge.",
             x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "fig1_tissue_map.png", dpi=150); plt.close(fig)

# ---------- fig 2: volcano, real vs shuffled ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
for ax, (title, (ct, near_r, gl)) in zip(axes, GROUPS.items()):
    s_ = shuf[shuf.group == gl].dropna(subset=["padj"]); r_ = deseq[deseq.group == gl].dropna(subset=["padj"])
    ax.scatter(s_.log2fc, -np.log10(s_.padj), s=10, color=MID, lw=0, label="shuffled distances (pure noise)")
    nh = r_[~r_.hit]; up = r_[r_.hit & (r_.log2fc > 0)]; dn = r_[r_.hit & (r_.log2fc < 0)]
    ax.scatter(nh.log2fc, -np.log10(nh.padj), s=10, color="#9db8d8", lw=0, label="real distances, not significant")
    ax.scatter(up.log2fc, -np.log10(up.padj), s=28, color=NEAR, edgecolor="white", lw=0.6, label=f"higher near plaque ({len(up)})")
    ax.scatter(dn.log2fc, -np.log10(dn.padj), s=28, color=FAR, edgecolor="white", lw=0.6, label=f"lower near plaque ({len(dn)})")
    for k, (_, g) in enumerate(r_[r_.hit].nsmallest(9, "padj").iterrows()):
        ax.annotate(g.gene, (g.log2fc, -np.log10(g.padj)), xytext=(5, 6 if k % 2 == 0 else -10),
                    textcoords="offset points", fontsize=8, color=INK)
    ax.axhline(-np.log10(0.05), color=MUTED, ls="--", lw=0.8); ax.axvline(0.5, color=MUTED, ls=":", lw=0.8); ax.axvline(-0.5, color=MUTED, ls=":", lw=0.8)
    ax.text(ax.get_xlim()[1], -np.log10(0.05) + 0.25, "adjusted P = 0.05 ", fontsize=8, color=MUTED, ha="right")
    ax.set_xlabel("log2 fold change, near vs far  (1 = 2× higher near)"); ax.set_ylabel("evidence: −log10 adjusted P")
    ax.set_title(title, loc="left"); ax.legend(fontsize=8, frameon=False, loc="upper left"); clean(ax, None)
fig.suptitle("Niche genes (DESeq2, one profile per mouse × region × near/far). Shuffled distances give no hits at all.",
             x=0.01, ha="left", color=INK)
fig.tight_layout(); fig.savefig(OUT / "fig2_volcano.png", dpi=150); plt.close(fig)

# ---------- fig 3: niche score per cell ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, (title, (ct, near_r, gl)) in zip(axes, GROUPS.items()):
    n = np.where(dis & (top == ct) & np.isin(ring, near_r))[0]; f = np.where(dis & (top == ct) & (ring == ">50"))[0]
    sn, sf = niche_score(n, gl), niche_score(f, gl)
    auc = mannwhitneyu(sn, sf).statistic / (len(sn) * len(sf))
    bins = np.linspace(min(sn.min(), sf.min()), max(sn.max(), sf.max()), 40)
    ax.hist(sf, bins=bins, density=True, color=FAR, alpha=0.55, label=f"far ({len(f)} cells)")
    ax.hist(sn, bins=bins, density=True, color=NEAR, alpha=0.55, label=f"near ({len(n)} cells)")
    ax.set_xlabel("niche score of one cell (its niche genes: up minus down)"); ax.set_ylabel("share of cells")
    ax.set_title(f"{title}\nnear cells score higher, but the two groups overlap (AUC {auc:.2f})", loc="left")
    ax.legend(frameon=False, fontsize=8); clean(ax)
fig.suptitle("One cell at a time: the niche signal is real but weak (AUC: 0.5 = no difference, 1 = perfect split)",
             x=0.01, ha="left", color=INK)
fig.tight_layout(); fig.savefig(OUT / "fig3_niche_score.png", dpi=150); plt.close(fig)

# ---------- fig 4: UMAP of the baseline PCA ----------
P = compute_pca(a, None, 50)
fig, axes = plt.subplots(2, 2, figsize=(11.5, 10))
panels = [("Astrocytes", (top == "Astro"), ["10-20", "20-30"], "Astro 10-30"),
          ("Normal microglia (Micro1+2)", np.isin(sub, ["Micro1", "Micro2"]), ["0-10"], "Micro 0-10")]
for row, (title, mask, near_r, gl) in zip(axes, panels):
    cells = np.where(mm & (reg == "Cortex") & mask)[0]
    b = ad.AnnData(np.zeros((len(cells), 1)), obsm={"X_pca": P[cells]})
    sc.pp.neighbors(b, n_neighbors=15, use_rep="X_pca", random_state=0); sc.tl.umap(b, random_state=0)
    U = b.obsm["X_umap"]; rr = ring[cells]
    is_near = np.isin(rr, near_r); is_far = rr == ">50"
    ax = row[0]
    ax.scatter(U[~is_near & ~is_far, 0], U[~is_near & ~is_far, 1], s=8, color=MID, lw=0, label="in between")
    ax.scatter(U[is_far, 0], U[is_far, 1], s=10, color=FAR, lw=0, label=f"far ({is_far.sum()})")
    ax.scatter(U[is_near, 0], U[is_near, 1], s=34, color=NEAR, edgecolor="white", lw=0.6, label=f"near ({is_near.sum()})")
    ax.set_title(f"{title}, coloured by distance\nnear cells are spread out, not one tight group", loc="left")
    ax.legend(frameon=False, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    ax = row[1]
    s = niche_score(cells, gl)
    im = ax.scatter(U[:, 0], U[:, 1], s=10, c=s, cmap="Blues", vmin=np.quantile(s, 0.02), vmax=np.quantile(s, 0.98), lw=0)
    plt.colorbar(im, ax=ax, fraction=0.04, label="niche score")
    ax.set_title(f"{title}, coloured by niche score\nthe niche program does not organise the map", loc="left")
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle(f"Cells laid out by expression similarity (UMAP of the PCA that SEACells uses); {MOUSE}, cortex only",
             x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT / "fig4_umap_mixing.png", dpi=150); plt.close(fig)


# ---------- fig 5: what averaging does, gene by gene (same maths as signal_kept) ----------
import scipy.sparse as sp  # noqa: E402
from spatial.zeng_metacell_score import GROUPS as SC_GROUPS, MIN_FAR, MIN_NEAR, _lfc  # noqa: E402
RUNS = Path("runs/spatial_metacells/zeng2023_starmap_ad")
Xc = sp.csr_matrix(a.X).astype(np.float64)
gidx = {g: i for i, g in enumerate(a.var_names)}
cell_pos = pd.Series(np.arange(a.n_obs), index=a.obs_names.astype(str))


def smoothed(path):
    """Each cell's row -> mean raw counts of its metacell / cluster (as zeng_metacell_score.py)."""
    A = pd.read_csv(path, dtype={"cell_id": str})
    pos = cell_pos[A.cell_id].to_numpy()
    codes, _ = pd.factorize(A.metacell)
    oh = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))))
    mean = sp.diags(1 / np.asarray(oh.sum(1)).ravel()) @ oh @ Xc[pos]
    idx = np.full(Xc.shape[0], -1); idx[pos] = np.arange(len(pos))
    return sp.csr_matrix(mean[codes]), idx


views = {"single cells": (Xc, np.arange(a.n_obs)),
         "SEACells": smoothed(RUNS / "seacells/assignments.csv"),
         "Leiden on scVI": smoothed(RUNS / "scvi/assignments.csv")}
show = [("Astro 10-30", "Astrocytes 10�30 �m (all 7 niche genes)", 7),
        ("Micro1 0-10", "Normal microglia (Micro1), 0�10 �m (top 10 niche genes)", 10)]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, (gname, title, k) in zip(axes, show):
    _, col, val, near_rings, glist = next(g for g in SC_GROUPS if g[0] == gname)
    labcol = top if col == "top_level_cell_type" else sub
    hits = deseq[(deseq.group == glist) & deseq.hit]
    gl = [gidx[g] for g in hits.gene]
    per = {v: [] for v in views}; w = []
    for m_, r_ in sorted(set(zip(lab[dis], reg[dis]))):
        idx = np.where((lab == m_) & (reg == r_) & (labcol == val) & (np.isin(ring, near_rings) | (ring == ">50")))[0]
        near = np.isin(ring[idx], near_rings)
        if near.sum() < MIN_NEAR or (~near).sum() < MIN_FAR:
            continue
        w.append(near.sum())
        for v, (M, S) in views.items():
            per[v].append(_lfc(M[S[idx]][:, gl], near))
    lf = {v: np.average(np.array(per[v]), axis=0, weights=w) for v in views}
    order = np.argsort(-np.abs(lf["single cells"]))[:k][::-1]
    yy = np.arange(len(order))
    for j, gi in enumerate(order):
        ax.plot([lf["single cells"][gi], 0], [j, j], color=GRID, lw=6, solid_capstyle="round", zorder=1)
    for v, c, mk in (("single cells", INK, "o"), ("SEACells", SEA, "s"), ("Leiden on scVI", SCVI, "D")):
        ax.scatter(lf[v][order], yy, color=c, marker=mk, s=55, zorder=3, label=v, edgecolor="white", lw=1)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(yy); ax.set_yticklabels(hits.gene.to_numpy()[order]); ax.tick_params(axis="y", length=0)
    ticks = np.arange(-2, 4).astype(float)
    ax.set_xticks(ticks); ax.set_xticklabels([f"{2 ** t:g}�" for t in ticks]); ax.set_xlim(-2.2, 3.3)
    ax.set_xlabel("near � far  (1� = no difference)"); ax.set_title(title, loc="left"); clean(ax, "x")
axes[0].legend(loc="lower right", frameon=False)
fig.suptitle("Averaging pulls each niche gene's near/far difference back towards 1� (= signal lost)",
             x=0.01, ha="left", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(OUT / "fig5_averaging.png", dpi=150); plt.close(fig)

# ---------- fig 6: signal kept, SEACells vs scVI ----------
se = pd.read_csv(R / "seacells/niche_mixing_summary.csv").set_index("group")
sv = pd.read_csv(R / "scvi/niche_mixing_summary.csv").set_index("group")
order = [("Astro 10-30", "Astrocytes 10–30 µm"), ("Micro1 0-10", "Micro1 ('normal') 0–10 µm"),
         ("Micro2 0-10", "Micro2 ('normal') 0–10 µm"), ("Micro 0-10", "All microglia 0–10 µm *"), ("Micro3 0-10", "Micro3 (attack mode) 0–10 µm *")]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
y = np.arange(len(order))[::-1]
for ax, col, xlabel, title in [(axes[0], "signal_kept", "share of the niche signal kept after averaging",
                                "Signal kept (100% = nothing lost)"),
                               (axes[1], "near_in_near_majority", "share of near cells in a group that is mostly near cells",
                                "Near cells kept together")]:
    for off, (df, colr, name) in zip([0.18, -0.18], [(se, SEA, "SEACells"), (sv, SCVI, "Leiden on scVI")]):
        v = [df.at[g, col] for g, _ in order]
        ax.barh(y + off, v, height=0.34, color=colr, label=name, edgecolor="white", linewidth=2)
        for yy, vv in zip(y + off, v):
            ax.text(vv + 0.01, yy, f"{vv:.0%}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, 1.05); ax.axvline(1, color=MUTED, ls="--", lw=0.8)
    ax.set_xlabel(xlabel); ax.set_title(title, loc="left"); clean(ax, "x")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
axes[0].set_yticks(y); axes[0].set_yticklabels([n for _, n in order]); axes[0].legend(frameon=False, fontsize=9, loc="lower right")
fig.suptitle("Standard metacells average most of the niche signal away (scored within one mouse and one brain region)",
             x=0.01, ha="left", color=INK)
fig.text(0.01, 0.01, "* 'Kept together' is high by chance here: near cells are about half of these cells in 13-month mice.",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT / "fig6_signal_kept.png", dpi=150); plt.close(fig)

side = OUT / "summary.json"
side.write_text(json.dumps({"mouse_for_maps": MOUSE, "plaque_centre_um": [round(float(cx), 1), round(float(cy), 1)],
                            "environment": {"python": sys.version.split()[0],
                                            **{p: version(p) for p in ("anndata", "scanpy", "numpy", "pandas", "matplotlib", "umap-learn")}}},
                           indent=2))
record_run(side)
print("figures written to", OUT)
