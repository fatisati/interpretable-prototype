"""Independent checks on candidate cell states = (cell type, group) pairs from any grouping.

A "state" here is the cells of one annotated cell type that a grouping or metacell method put
in one group. Groups built from expression differ in expression by construction, so marker
genes alone prove nothing. This script adds evidence that does not come from the grouping:

  cells, patients       how many cells, and in how many patients (at least --min-per-patient
                        cells each); max_patient_share = share of the state's cells from its
                        largest patient. A state seen in one patient is a patient effect.
  spatial_lift          for each cell of the state: among its --k nearest spatial neighbours OF
                        THE SAME CELL TYPE in the same sample, the fraction in the same state,
                        divided by the state's share of that cell type in that sample.
                        1 = scattered at random among its cell type; above 1 = the state sits
                        together in the tissue. For groupings that never saw coordinates
                        (expression PCA, SEACells, scProto's assignment) this is independent
                        evidence of a niche; for BANKSY-type groupings it is true by construction.
  enrichment            for each --enrich column (e.g. a niche label, disease vs control): the
                        value most over-represented in the state relative to the rest of its
                        cell type, the ratio, and in how many patients the ratio exceeds 1.
  condition             for a --condition column that is constant within a patient (e.g. disease
                        vs control): per patient, the state's share of its cell type; then the
                        mean share per condition, the ratio between the two most different
                        conditions, and a Mann-Whitney p-value over patients (with 4 against 4
                        patients the smallest possible p is 0.029).
  share_of_group        the state's cells as a share of its whole group (low = the group is
                        mostly another cell type; the "state" may be mislabelled cells).

Run from the repo root:
    python discovery/state_summary.py --h5ad <file> --groups <assignments.csv> --cell-type <col> \
        --sample-col <col> --patient <col> --enrich <col> [<col> ...] --out <folder> \
        [--pairs <pairs.csv from niche_ground_truth.py --niche-csv>] [--spill <genes_spillover_checked.csv>]

Output: <folder>/states.csv (one row per state, sorted by spatial_lift) and run.json.
"""
import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.run_record import record_run  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--h5ad", required=True)
p.add_argument("--groups", required=True)
p.add_argument("--cell-type", required=True)
p.add_argument("--sample-col", required=True)
p.add_argument("--patient", required=True)
p.add_argument("--out", required=True)
p.add_argument("--enrich", nargs="*", default=[])
p.add_argument("--condition", default=None, help="obs column constant within a patient")
p.add_argument("--enrich-ignore", nargs="*", default=["", "multiple", "nan"])
p.add_argument("--pairs", default=None)
p.add_argument("--spill", default=None)
p.add_argument("--k", type=int, default=10)
p.add_argument("--min-cells", type=int, default=30)
p.add_argument("--min-per-patient", type=int, default=3)
args = p.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

a = ad.read_h5ad(args.h5ad, backed="r")
g = pd.read_csv(args.groups, index_col="cell_id")["group"].astype(str)
g.index = g.index.astype(str)
obs = a.obs.loc[a.obs_names.isin(g.index)].copy()
obs["g"] = g.reindex(obs.index).values
obs["c"] = obs[args.cell_type].astype(str)
obs["s"] = obs[args.sample_col].astype(str)
obs["p"] = obs[args.patient].astype(str)
xy = pd.DataFrame(np.asarray(a.obsm["spatial"])[:, :2], index=a.obs_names).loc[obs.index].to_numpy(float)

# spatial lift: neighbours among cells of the same type in the same sample
same = np.full(len(obs), np.nan)
base = np.full(len(obs), np.nan)
gv = obs["g"].values
for (s, c), idx in obs.groupby(["s", "c"], observed=True).indices.items():
    if len(idx) <= args.k + 1:
        continue
    nb = NearestNeighbors(n_neighbors=args.k + 1).fit(xy[idx]).kneighbors(return_distance=False)[:, 1:]
    gi = gv[idx]
    same[idx] = (gi[nb] == gi[:, None]).mean(1)
    share = pd.Series(gi).value_counts()
    base[idx] = ((share.reindex(gi).values - 1) / (len(idx) - 1))
obs["same"], obs["base"] = same, base

group_size = obs.groupby("g").size()
if args.condition:
    pat_cond = obs.groupby("p", observed=True)[args.condition].agg(lambda s: s.astype(str).iloc[0])
    type_per_pat = obs.groupby(["c", "p"], observed=True).size()
rows = []
type_tot = {c: d for c, d in obs.groupby("c", observed=True)}
for (c, grp), d in obs.groupby(["c", "g"], observed=True):
    if len(d) < args.min_cells:
        continue
    per_pat = d["p"].value_counts()
    ok = d["same"].notna()
    row = dict(cell_type=c, group=grp, cells=len(d), share_of_group=round(len(d) / group_size[grp], 2),
               patients=int((per_pat >= args.min_per_patient).sum()),
               max_patient_share=round(float(per_pat.iloc[0] / len(d)), 2),
               spatial_lift=round(float(d.loc[ok, "same"].mean() / max(d.loc[ok, "base"].mean(), 1e-9)), 2)
               if ok.any() else np.nan)
    rest = type_tot[c]
    if args.condition:
        tp = type_per_pat[c]
        tp = tp[tp >= 20]                                   # patients with enough cells of this type
        share = (per_pat.reindex(tp.index).fillna(0) / tp)
        by = share.groupby(pat_cond.reindex(tp.index).values)
        means = by.mean().sort_values()
        if len(means) >= 2:
            lo_c, hi_c = means.index[0], means.index[-1]
            x, y = share[pat_cond.reindex(tp.index).values == hi_c], share[pat_cond.reindex(tp.index).values == lo_c]
            row.update(condition_high=hi_c, condition_low=lo_c,
                       share_high=round(float(means.iloc[-1]), 4), share_low=round(float(means.iloc[0]), 4),
                       condition_ratio=round(float(means.iloc[-1] / max(means.iloc[0], 1e-6)), 2),
                       condition_p=round(float(mannwhitneyu(x, y, alternative="two-sided").pvalue), 4)
                       if len(x) >= 2 and len(y) >= 2 else np.nan,
                       condition_patients=f"{len(x)} vs {len(y)}")
    for col in args.enrich:
        v_all = rest[col].astype(str)
        v_in = d[col].astype(str)
        keep_all, keep_in = ~v_all.isin(args.enrich_ignore), ~v_in.isin(args.enrich_ignore)
        if keep_in.sum() < 10:
            continue
        f_in = v_in[keep_in].value_counts(normalize=True)
        f_all = v_all[keep_all].value_counts(normalize=True)
        ratio = (f_in / f_all.reindex(f_in.index)).dropna()
        ratio = ratio[f_in.reindex(ratio.index) >= 0.05]        # ignore values with under 5% of the state
        if ratio.empty:
            continue
        top = ratio.idxmax()
        n_pat = n_up = 0                                         # per patient: is the value over-represented?
        for pat, dp in d[keep_in.values].groupby("p", observed=True):
            rp = rest[(rest["p"] == pat).values]
            rp = rp[~rp[col].astype(str).isin(args.enrich_ignore).values]
            if len(dp) >= args.min_per_patient and len(rp) >= 20:
                n_pat += 1
                n_up += int((dp[col].astype(str) == top).mean() > (rp[col].astype(str) == top).mean())
        row.update({f"{col}_top": top, f"{col}_share_in_state": round(float(f_in[top]), 2),
                    f"{col}_share_in_cell_type": round(float(f_all[top]), 2),
                    f"{col}_ratio": round(float(ratio[top]), 2),
                    f"{col}_patients_over": f"{n_up}/{n_pat}"})
    rows.append(row)
res = pd.DataFrame(rows)

if args.pairs:
    pr = pd.read_csv(args.pairs).rename(columns={"niche": "group"})
    pr["group"] = pr["group"].astype(str)
    keep = [c for c in ["cell_type", "group", "tested", "patients_tested", "genes_changed",
                        "genes_changed_not_flagged", "top_genes_not_flagged"] if c in pr.columns]
    res = res.merge(pr[keep], on=["cell_type", "group"], how="left")
if args.spill:
    sp_ = pd.read_csv(args.spill).rename(columns={"niche": "group"})
    sp_["group"] = sp_["group"].astype(str)
    sp_ = sp_[sp_["patients_checked"] > 0]
    agg = sp_.groupby(["cell_type", "group"]).agg(
        genes_spill_checked=("gene", "size"), genes_surviving=("survives", "sum"),
        surviving_genes=("gene", lambda s: ", ".join(
            f"{g_}({d_:+.2f})" for g_, d_, ok_ in zip(s, sp_.loc[s.index, "delta_adjusted"], sp_.loc[s.index, "survives"])
            if ok_))).reset_index()
    res = res.merge(agg, on=["cell_type", "group"], how="left")
res = res.sort_values("spatial_lift", ascending=False)
res.to_csv(out / "states.csv", index=False)
side = dict(params=vars(args), cells=int(len(obs)), groups=int(obs["g"].nunique()), states=int(len(res)),
            environment={"python": sys.version.split()[0],
                         **{m: version(m) for m in ("anndata", "numpy", "pandas", "scikit-learn")}})
(out / "run.json").write_text(json.dumps(side, indent=2))
record_run(out / "run.json")
print(json.dumps({k_: v for k_, v in side.items() if k_ not in ("params", "environment")}, indent=2))
