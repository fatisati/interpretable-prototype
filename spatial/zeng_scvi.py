"""Zeng 2023: Leiden on scVI, the second standard metacell baseline. Does it keep near-plaque cells apart?

scVI (same settings as baselines/scvi_baseline.py, the rare-cell task's adapter):
  - One model on all 8 mice, batch = mouse (`label`): the usual way to use scVI, and it tests
    batch removal (results/.../batch_check/ found a strong mouse effect).
  - Raw counts, negative binomial likelihood, 10 latent dimensions, at most 100 epochs with
    early stopping, seed 0. No train/test split: this task has no held-out cells.
Leiden, per diseased mouse (as SEACells, zeng_seacells.py):
  - 15-nearest-neighbour graph on the scVI latent of that mouse's cells.
  - Resolution searched (bisection) until the cluster count is cells / 75, the SEACells metacell
    count, so group sizes match on average and neither baseline wins by having smaller groups.
Scoring: spatial/zeng_metacell_score.py, identical to SEACells.

Two checks of scVI itself (all 8 mice, scVI latent vs the 30-PC PCA of zeng_batch_check.py):
  - batch: batch_score per replicate pair x cell type, same definition as zeng_batch_check.py
    (0 = the two twin mice mix, 1 = every neighbour from its own mouse). Should drop.
  - disease_pull: does batch correction push disease-only cell states onto control cells? For
    microglia of each age, 30 nearest microglia among all 4 mice of that age; control_share =
    share of those from control mice, for near-plaque (0-10 um) and far (>50 um) disease cells.
    expected = control mice's share of that age's microglia (what full mixing gives).

Run from the repo root:
    python spatial/zeng_scvi.py               # train scVI (~20-40 min CPU), Leiden, score
    python spatial/zeng_scvi.py --skip-train  # reuse the saved latent, redo Leiden + scoring
Output: runs/spatial_metacells/zeng2023_starmap_ad/scvi/ (latent.csv, assignments.csv) and
        results/spatial_metacells/zeng2023_starmap_ad/scvi/ (scores)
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
import scanpy as sc
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "evaluation"))
from evaluation.run_record import record_run  # noqa: E402
from spatial.zeng_metacell_score import score_metacells  # noqa: E402

H5AD = Path("datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad")
GENES = Path("results/spatial_metacells/zeng2023_starmap_ad/deseq2/genes.csv")
RUN = Path("runs/spatial_metacells/zeng2023_starmap_ad/scvi")
OUT = Path("results/spatial_metacells/zeng2023_starmap_ad/scvi")
RUN.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
SEED, N_LATENT, MAX_EPOCHS, K, CELLS_PER_MC = 0, 10, 100, 15, 75
K_CHECK, NPC_CHECK, MIN_CELLS = 30, 30, 50  # as zeng_batch_check.py

ap = argparse.ArgumentParser()
ap.add_argument("--skip-train", action="store_true", help="reuse runs/.../scvi/latent.csv")
ap.add_argument("--accelerator", default="auto")
ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS, help="for quick tests only")
args = ap.parse_args()

t0 = time.time()
def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

a = ad.read_h5ad(H5AD)
a.X = a.X.astype(np.float32)
o = a.obs
lab = o["label"].astype(str).to_numpy()
mice = sorted(o.loc[o["group"].astype(str) == "disease", "label"].astype(str).unique())

# ---------- scVI ----------
train_info = {}
if args.skip_train:
    Z = pd.read_csv(RUN / "latent.csv", index_col=0, dtype={"cell_id": str}).loc[a.obs_names].to_numpy()
else:
    import scvi
    scvi.settings.seed = SEED
    scvi.model.SCVI.setup_anndata(a, batch_key="label")
    model = scvi.model.SCVI(a, n_latent=N_LATENT, gene_likelihood="nb")
    log("training scVI")
    model.train(max_epochs=args.max_epochs, accelerator=args.accelerator, early_stopping=True)
    train_info = dict(epochs_trained=len(model.history["elbo_train"]), device=str(model.device),
                      final_elbo_train=float(model.history["elbo_train"].iloc[-1, 0]),
                      final_elbo_validation=float(model.history["elbo_validation"].iloc[-1, 0]))
    log(f"trained: {train_info}")
    Z = model.get_latent_representation(a)
    del model
    pd.DataFrame(Z, index=pd.Index(a.obs_names, name="cell_id"),
                 columns=[f"latent_{i}" for i in range(Z.shape[1])]).to_csv(RUN / "latent.csv")
    (RUN / "train_info.json").write_text(json.dumps(train_info, indent=2))

# ---------- Leiden per diseased mouse, cluster count = SEACells metacell count ----------
def leiden_n(sub, target):
    lo, hi = 0.5, 50.0
    for _ in range(30):
        res = (lo * hi) ** 0.5  # bisection on log scale
        sc.tl.leiden(sub, resolution=res, flavor="igraph", n_iterations=2, random_state=SEED, key_added="leiden")
        n = sub.obs["leiden"].nunique()
        if abs(n - target) <= max(1, round(0.02 * target)):
            break
        lo, hi = (res, hi) if n < target else (lo, res)
    return sub.obs["leiden"].astype(str), res, n


assign, leiden_info = [], {}
for m in mice:
    sub = ad.AnnData(obs=o.loc[lab == m, []].copy())
    sub.obsm["X_scVI"] = Z[lab == m]
    sc.pp.neighbors(sub, n_neighbors=K, use_rep="X_scVI", random_state=SEED)
    target = int(round(sub.n_obs / CELLS_PER_MC))
    cl, res, n = leiden_n(sub, target)
    sizes = cl.value_counts()
    leiden_info[m] = dict(cells=sub.n_obs, target_clusters=target, clusters=int(n), resolution=round(res, 3),
                          size_median=int(sizes.median()), size_min=int(sizes.min()), size_max=int(sizes.max()))
    log(f"{m}: {leiden_info[m]}")
    assign.append(pd.DataFrame({"cell_id": sub.obs_names, "mouse": m, "metacell": m + ":" + cl.to_numpy()}))
A = pd.concat(assign).set_index("cell_id")
A.to_csv(RUN / "assignments.csv")

summ, purity = score_metacells(a, A, GENES, OUT)
print(summ.to_string(index=False))
print("cell-type purity per mouse:", purity.round(3).to_dict())

# ---------- checks of scVI itself: batch removal and disease pull ----------
p = a.copy()
sc.pp.normalize_total(p); sc.pp.log1p(p); sc.pp.scale(p, max_value=10)
# covariance_eigh: exact PCA via the small genes x genes covariance; the default arpack copies the
# dense matrix as float64 (1.5 GB) and ran out of memory
sc.tl.pca(p, n_comps=NPC_CHECK, random_state=SEED, svd_solver="covariance_eigh")
spaces = {"pca": p.obsm["X_pca"], "scvi": Z}
top = o["top_level_cell_type"].astype(str).to_numpy()
pair = (o["time"].astype(str) + "-" + o["group"].astype(str)).to_numpy()
age = o["time"].astype(str).to_numpy()
is_ctrl = (o["group"].astype(str) == "control").to_numpy()
ring = o["plaque_ring"].astype(str).to_numpy()


def knn(E, idx):
    return NearestNeighbors(n_neighbors=K_CHECK + 1).fit(E[idx]).kneighbors(E[idx], return_distance=False)[:, 1:]


brows = []
for pr in sorted(set(pair)):
    for t in sorted(set(top)):
        idx = np.where((pair == pr) & (top == t))[0]
        mm = lab[idx]
        if len(set(mm)) < 2 or pd.Series(mm).value_counts().min() < MIN_CELLS:
            continue
        share = pd.Series(mm).map(pd.Series(mm).value_counts(normalize=True)).to_numpy()
        row = dict(pair=pr, cell_type=t, cells=len(idx))
        for sname, E in spaces.items():
            own = (mm[knn(E, idx)] == mm[:, None]).mean(1)
            row[f"batch_score_{sname}"] = round(float(((own - share) / (1 - share)).mean()), 3)
        brows.append(row)
batch = pd.DataFrame(brows)
batch.to_csv(OUT / "batch_scores.csv", index=False)
log(f"batch score median: PCA {batch.batch_score_pca.median():.2f}, scVI {batch.batch_score_scvi.median():.2f}")

prows = []
for ag in sorted(set(age)):
    idx = np.where((age == ag) & (top == "Micro"))[0]
    expected = float(is_ctrl[idx].mean())
    for sname, E in spaces.items():
        ctrl_share = is_ctrl[idx][knn(E, idx)].mean(1)
        for rname, rsel in (("near 0-10", ring[idx] == "0-10"), ("far >50", ring[idx] == ">50")):
            sel = rsel & ~is_ctrl[idx]
            prows.append(dict(age=ag, space=sname, disease_cells=rname, n=int(sel.sum()),
                              control_share=round(float(ctrl_share[sel].mean()), 3), expected=round(expected, 3)))
pull = pd.DataFrame(prows)
pull.to_csv(OUT / "disease_pull.csv", index=False)
print(pull.to_string(index=False))

summary = {"settings": dict(model="one scVI on all 8 mice", batch_key="label", n_latent=N_LATENT,
                            gene_likelihood="nb", max_epochs=args.max_epochs, early_stopping=True, seed=SEED,
                            leiden=dict(per="diseased mouse", n_neighbors=K, cells_per_cluster=CELLS_PER_MC,
                                        flavor="igraph", n_iterations=2),
                            scoring_strata="mouse x region_merged", genes=str(GENES)),
           "skip_train": args.skip_train,
           "train": train_info or json.loads((RUN / "train_info.json").read_text()),
           "leiden_per_mouse": leiden_info,
           "cell_type_purity_per_mouse": purity.round(3).to_dict(),
           "groups": summ.to_dict(orient="records"),
           "batch_score_median": dict(pca=float(batch.batch_score_pca.median()),
                                      scvi=float(batch.batch_score_scvi.median())),
           "disease_pull": pull.to_dict(orient="records"),
           "environment": {"python": sys.version.split()[0],
                           **{q: version(q) for q in ("scvi-tools", "torch", "anndata", "scanpy", "leidenalg",
                                                      "igraph", "numpy", "pandas", "scikit-learn")}}}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
record_run(OUT / "summary.json")
log("done")
