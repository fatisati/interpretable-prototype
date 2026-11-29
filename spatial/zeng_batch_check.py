"""Zeng 2023: is there a batch effect between mice?

Each (age, group) has 2 replicate mice, biologically alike; in this dataset the two replicates
were always processed in different lab batches (metadata column `batch`). So any difference
between replicate twins is technical (batch + mouse), not disease or age.

Test, per top-level cell type and per replicate pair:
  - PCA (30 PCs) on all cells: normalize_total, log1p, z-score genes, as standard.
  - For each cell of the pair, its 30 nearest neighbours among cells of the same type in the
    two twin mice (PCA space, no positions).
  - own_share = fraction of neighbours from the cell's own mouse.
  - expected  = that mouse's share of the pair's cells (what perfect mixing gives).
  - batch_score = (own_share - expected) / (1 - expected): 0 = perfectly mixed, 1 = every
    neighbour is from the own mouse.
Also: the same after shuffling mouse labels (should give ~0), as a check of the score itself.

Run from the repo root:
    python spatial/zeng_batch_check.py
Output: results/spatial_metacells/zeng2023_starmap_ad/batch_check/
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.run_record import record_run  # noqa: E402

H5AD = Path("datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad")
OUT = Path("results/spatial_metacells/zeng2023_starmap_ad/batch_check")
OUT.mkdir(parents=True, exist_ok=True)
K, NPC, SEED, MIN_CELLS = 30, 30, 0, 50

a = ad.read_h5ad(H5AD)
a.X = a.X.astype(np.float32)
sc.pp.normalize_total(a)
sc.pp.log1p(a)
sc.pp.scale(a, max_value=10)
sc.tl.pca(a, n_comps=NPC, random_state=SEED)
P = a.obsm["X_pca"]
o = a.obs
lab = o["label"].astype(str).to_numpy()
top = o["top_level_cell_type"].astype(str).to_numpy()
pair = (o["time"].astype(str) + "-" + o["group"].astype(str)).to_numpy()
rng = np.random.default_rng(SEED)

def score(idx, mice):
    nn = NearestNeighbors(n_neighbors=K + 1).fit(P[idx])
    nb = nn.kneighbors(P[idx], return_distance=False)[:, 1:]
    own = (mice[nb] == mice[:, None]).mean(1)
    share = pd.Series(mice).map(pd.Series(mice).value_counts(normalize=True)).to_numpy()
    return float(own.mean()), float(share.mean()), float(((own - share) / (1 - share)).mean())

rows = []
for p in sorted(set(pair)):
    for t in sorted(set(top)):
        idx = np.where((pair == p) & (top == t))[0]
        mice = lab[idx]
        n = pd.Series(mice).value_counts()
        if len(n) < 2 or n.min() < MIN_CELLS:
            continue
        own, exp, bs = score(idx, mice)
        _, _, bs_null = score(idx, rng.permutation(mice))
        rows.append(dict(pair=p, cell_type=t, cells=len(idx), own_share=round(own, 3),
                         expected=round(exp, 3), batch_score=round(bs, 3), batch_score_shuffled=round(bs_null, 3),
                         batches=" vs ".join(sorted(set(o["batch"].astype(str).to_numpy()[idx])))))
df = pd.DataFrame(rows)
df.to_csv(OUT / "batch_scores.csv", index=False)
wide = df.pivot(index="cell_type", columns="pair", values="batch_score")
wide.to_csv(OUT / "batch_scores_wide.csv")
summary = {"k": K, "n_pcs": NPC, "min_cells_per_mouse": MIN_CELLS,
           "median_batch_score": float(df.batch_score.median()),
           "median_batch_score_shuffled": float(df.batch_score_shuffled.median()),
           "environment": {"python": sys.version.split()[0],
                           **{m: version(m) for m in ("anndata", "scanpy", "numpy", "pandas", "scikit-learn")}}}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
record_run(OUT / "summary.json")
print(wide.to_string())
print(json.dumps({k: v for k, v in summary.items() if k != "environment"}, indent=2))
