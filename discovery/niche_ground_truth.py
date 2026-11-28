"""Single-cell ground truth: which cell types change expression by niche?

For every (cell type, niche) pair, compare cells of that type INSIDE the niche with
cells of the same type in every OTHER niche, within each patient, then test the
per-patient differences across patients. The patient is the unit of replication, not
the cell (1.6M cells would make every gene "significant").

With --niche-csv the "niche" is instead a group from any grouping or metacell method
(assignments.csv): each group is then tested against the rest of its cell type. Note that
groups made from expression differ in expression by construction, so the gene count alone is
not evidence there; see discovery/state_summary.py for the independent checks.

No metacell method is involved otherwise. This table is (a) the ground truth that metacell
methods are later scored against, and (b) a first ranked list of niche-dependent
states, to be compared with what the paper reported.

Run from the repo root:
    python discovery/niche_ground_truth.py --h5ad <file> --cell-type final_CT \
        --niche path_region --patient patient --out results/spatial_discovery/<dataset>/<niche>

Outputs in --out:
    pairs.csv   one row per (cell type, niche): cells, patients, number of genes changed
    genes.csv   one row per (cell type, niche, gene) that passed, with effect and flags
    run.json    parameters, package versions, run record

Method, per pair:
  1. Normalize each cell to 100 counts, log1p. (Small gene panels make library-size
     normalization depend on cell type; within one cell type it is acceptable.)
  2. Per patient with at least --min-cells cells both inside and outside: mean inside
     minus mean outside, per gene ("delta", in log units).
  3. Across patients (at least --min-patients): one-sample t-test of delta against 0,
     Benjamini-Hochberg over genes within the pair.
  4. A gene "changes" if FDR < 0.05 and |mean delta| >= --min-delta.
     With fewer than about 5 patients this test has no power. Use --rule every-sample
     instead: within each sample, Welch t-test over cells (inside vs outside), BH over
     genes; a gene "changes" if it is significant with the same sign in EVERY tested
     sample and |mean delta| >= --min-delta. This is a replication rule, not a population
     test: it says the difference is repeatable across the samples at hand. If the samples
     are sections of one tumor or one animal, it says nothing about other individuals.
     A third rule, --rule combined-samples, is for sparse data with few samples, where no
     single sample has the power to pass on its own: the per-sample Welch statistics are
     combined (Stouffer, weighted by the square root of the in-niche cell count), BH over
     genes, and a gene "changes" if the combined FDR < 0.05, the sign is the same in every
     tested sample, and |mean delta| >= --min-delta. Weaker than every-sample: one sample
     with many cells can carry the significance, the others only have to agree in sign.
  5. Spillover flag: imaging data can assign a neighbour's transcripts to a cell. A gene is
     flagged when both hold: (a) it is mainly another cell type's gene (this cell type
     expresses it at under --spill-frac of the level of the type that expresses it most),
     and (b) the change follows what the neighbours would leak: the gene's "ambient" level
     (mean expression of each OTHER cell type, weighted by that type's share of the niche's
     cells) is higher in the niche than overall and the gene goes up, or lower and it goes
     down. Flagged genes are kept
     in genes.csv but should not be read as a state change. The flag is conservative on
     purpose: a real induced gene that is also a neighbour's marker gets flagged too.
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
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.run_record import record_run  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--h5ad", required=True)
p.add_argument("--cell-type", required=True)
p.add_argument("--niche", required=True)
p.add_argument("--niche-csv", default=None,
               help="take the niche label from this csv (columns cell_id, group) instead of an obs column; "
                    "--niche is then only a name. Cells missing from the csv are dropped.")
p.add_argument("--patient", required=True)
p.add_argument("--out", required=True)
p.add_argument("--exclude-niche", nargs="*", default=["", "multiple"],
               help="niche values to drop (unlabelled cells)")
p.add_argument("--min-cells", type=int, default=20)
p.add_argument("--min-patients", type=int, default=5)
p.add_argument("--min-delta", type=float, default=0.25)
p.add_argument("--spill-frac", type=float, default=0.30)
p.add_argument("--stratify", nargs="*", default=None,
               help="obs column(s) (e.g. brain subregion): compare inside vs outside only within the same "
                    "patient AND the same value of this column, then pool the strata per patient")
p.add_argument("--min-gene-frac", type=float, default=0.0,
               help="whole-transcriptome data: test only genes detected in at least this fraction of cells")
p.add_argument("--rule", choices=["across-patients", "every-sample", "combined-samples"], default="across-patients")
args = p.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

a = ad.read_h5ad(args.h5ad)
if args.niche_csv:      # e.g. groups from a metacell method: test each group against the rest of its cell type
    _g = pd.read_csv(args.niche_csv, index_col="cell_id")["group"].astype(str)
    _g.index = _g.index.astype(str)
    a = a[a.obs_names.isin(_g.index)].copy()
    a.obs[args.niche] = _g.reindex(a.obs_names).values
keep = ~a.obs[args.niche].astype(str).isin(args.exclude_niche)
a = a[keep.values].copy()
genes = np.array(a.var_names)
X = sp.csr_matrix(a.X, dtype=np.float32)
tot = np.asarray(X.sum(1)).ravel()
tot[tot == 0] = 1
X = sp.diags(100.0 / tot) @ X
X.data = np.log1p(X.data)
X = sp.csr_matrix(X)
if args.min_gene_frac > 0:        # after normalization, so library size still uses every gene
    keep_g = np.asarray((X > 0).mean(0)).ravel() >= args.min_gene_frac
    X = sp.csr_matrix(X[:, keep_g])
    genes = genes[keep_g]

# --cell-type __all__ pools every cell into one "cell type" (combine with --stratify <cell type column>
# so that cells are still only compared with cells of their own type)
ct = (np.full(a.n_obs, "all cell types") if args.cell_type == "__all__"
      else a.obs[args.cell_type].astype(str).values)
ni = a.obs[args.niche].astype(str).values
pt = a.obs[args.patient].astype(str).values
if args.stratify:          # the comparison unit becomes patient x stratum; pooled back per patient below
    for col in args.stratify:
        pt = np.char.add(np.char.add(pt.astype(str), "||"), a.obs[col].astype(str).values.astype(str))


def group_sums(labels):
    """Sum of X per group. Returns (DataFrame of sums indexed by group, counts)."""
    codes, uniq = pd.factorize(pd.MultiIndex.from_arrays(labels))
    G = sp.csr_matrix((np.ones(len(codes), np.float32), (codes, np.arange(len(codes)))),
                      shape=(len(uniq), len(codes)))
    return pd.DataFrame((G @ X).toarray(), index=uniq, columns=genes), \
        pd.Series(np.asarray(G.sum(1)).ravel(), index=uniq)


X2 = X.multiply(X).tocsr()


def group_sq_sums(labels):
    codes, uniq = pd.factorize(pd.MultiIndex.from_arrays(labels))
    G = sp.csr_matrix((np.ones(len(codes), np.float32), (codes, np.arange(len(codes)))),
                      shape=(len(uniq), len(codes)))
    return pd.DataFrame((G @ X2).toarray(), index=uniq, columns=genes)


q_in = group_sq_sums([ct, pt, ni]) if args.rule != "across-patients" else None
q_all = group_sq_sums([ct, pt]) if args.rule != "across-patients" else None
s_in, n_in = group_sums([ct, pt, ni])       # inside each niche
s_all, n_all = group_sums([ct, pt])         # the cell type in all labelled niches
s_ct, n_ct = group_sums([ct])               # for the spillover flag
mean_ct = s_ct.div(n_ct, axis=0)
mean_ct.index = [i[0] for i in mean_ct.index]
top_type = mean_ct.idxmax(0)
rel_to_top = mean_ct / mean_ct.max(0).replace(0, np.nan)
comp = pd.crosstab(ni, ct)[mean_ct.index]        # cells per niche x cell type


def ambient_shift(c, n):
    """Per gene: ambient level from the OTHER cell types in niche n minus the same overall."""
    others = [x for x in mean_ct.index if x != c]
    w_n = comp.loc[n, others] / max(comp.loc[n, others].sum(), 1)
    w_all = comp[others].sum(0) / max(comp[others].values.sum(), 1)
    return (w_n - w_all).values @ mean_ct.loc[others].values

pairs, rows = [], []
tot_cn = n_in.groupby(level=[0, 2]).sum()          # cells per (cell type, niche), all patients
pats_cn = {}
for (c_, p_, n_) in n_in.index:
    pats_cn.setdefault((c_, n_), []).append(p_)
for c in sorted(set(ct)):
    for n in sorted(x[1] for x in tot_cn.index if x[0] == c):
        deltas, units, unit_k, sample_sig, sample_z, sample_w, n_cells_in, n_cells_out = [], [], [], [], [], [], 0, 0
        for pat in sorted(pats_cn[(c, n)]):
            k_in = n_in[(c, pat, n)]
            k_out = n_all[(c, pat)] - k_in
            if k_in < args.min_cells or k_out < args.min_cells:
                continue
            m_in = s_in.loc[(c, pat, n)] / k_in
            m_out = (s_all.loc[(c, pat)] - s_in.loc[(c, pat, n)]) / k_out
            deltas.append((m_in - m_out).values)
            units.append(pat.split("||")[0])
            unit_k.append(float(k_in))
            if args.rule != "across-patients":
                v_in = (q_in.loc[(c, pat, n)] / k_in - m_in ** 2).clip(lower=0) * k_in / (k_in - 1)
                v_out = ((q_all.loc[(c, pat)] - q_in.loc[(c, pat, n)]) / k_out - m_out ** 2).clip(lower=0) \
                    * k_out / (k_out - 1)
                se2 = (v_in / k_in + v_out / k_out).values
                with np.errstate(divide="ignore", invalid="ignore"):
                    tt = (m_in - m_out).values / np.sqrt(se2)
                    df = se2 ** 2 / ((v_in.values / k_in) ** 2 / (k_in - 1) + (v_out.values / k_out) ** 2 / (k_out - 1))
                    pp = 2 * stats.t.sf(np.abs(tt), df)
                pp = np.where(np.isnan(pp), 1.0, pp)
                sample_sig.append(stats.false_discovery_control(pp, method="bh") < 0.05)
                sample_z.append(np.nan_to_num(np.sign(tt) * stats.norm.isf(np.clip(pp, 1e-300, 1) / 2)))
                sample_w.append(np.sqrt(k_in))
            n_cells_in += int(k_in)
            n_cells_out += int(k_out)
        total_in = int(tot_cn[(c, n)])
        # pool comparison units (patient x stratum) back to one difference per patient
        pat_names = sorted(set(units))
        if deltas:
            U, W = np.vstack(deltas), np.array(unit_k)
            deltas = [np.average(U[[i for i, u in enumerate(units) if u == q]], axis=0,
                                 weights=W[[i for i, u in enumerate(units) if u == q]]) for q in pat_names]
        row = dict(cell_type=c, niche=n, cells_in_niche_all_patients=total_in,
                   patients_tested=len(deltas), cells_in=n_cells_in, cells_out=n_cells_out,
                   tested=len(deltas) >= args.min_patients)
        if row["tested"]:
            D = np.vstack(deltas)
            mean = D.mean(0)
            frac_same_sign = (np.sign(D) == np.sign(mean)).mean(0)
            if args.rule == "every-sample":
                fdr = np.full(len(genes), np.nan)   # no pooled FDR under this rule
                hit = np.vstack(sample_sig).all(0) & (frac_same_sign == 1) & (np.abs(mean) >= args.min_delta)
            elif args.rule == "combined-samples":
                w = np.array(sample_w)[:, None]
                z = (np.vstack(sample_z) * w).sum(0) / np.sqrt((w ** 2).sum())
                fdr = stats.false_discovery_control(2 * stats.norm.sf(np.abs(z)), method="bh")
                hit = (fdr < 0.05) & (frac_same_sign == 1) & (np.abs(mean) >= args.min_delta)
            else:
                t, pv = stats.ttest_1samp(D, 0, axis=0)
                pv = np.where(np.isnan(pv), 1.0, pv)
                fdr = stats.false_discovery_control(pv, method="bh")
                hit = (fdr < 0.05) & (np.abs(mean) >= args.min_delta)
            spill = (rel_to_top.loc[c].values < args.spill_frac) & (np.sign(mean) == np.sign(ambient_shift(c, n)))
            for g in np.where(hit)[0]:
                rows.append(dict(cell_type=c, niche=n, gene=genes[g], delta=round(float(mean[g]), 3),
                                 fdr=float(fdr[g]), patients=len(deltas),
                                 frac_patients_same_direction=round(float(frac_same_sign[g]), 2),
                                 spillover_flag=bool(spill[g]), top_expressing_type=top_type[genes[g]]))
            clean = hit & ~spill
            order = np.argsort(-np.abs(mean) * clean)
            row.update(genes_changed=int(hit.sum()), genes_changed_not_flagged=int(clean.sum()),
                       up_not_flagged=int((clean & (mean > 0)).sum()),
                       down_not_flagged=int((clean & (mean < 0)).sum()),
                       top_genes_not_flagged=", ".join(
                           f"{genes[g]}({mean[g]:+.2f})" for g in order[:8] if clean[g]))
        pairs.append(row)

pairs = pd.DataFrame(pairs)
for col in ("genes_changed", "genes_changed_not_flagged", "up_not_flagged", "down_not_flagged", "top_genes_not_flagged"):
    if col not in pairs:          # no pair had enough patients
        pairs[col] = np.nan
pairs = pairs[pairs.cells_in_niche_all_patients > 0]
pairs = pairs.sort_values(["tested", "genes_changed_not_flagged"], ascending=False)
pairs.to_csv(out / "pairs.csv", index=False)
pd.DataFrame(rows).to_csv(out / "genes.csv", index=False)
side = dict(
    params=vars(args), n_cells_used=int(a.n_obs), n_genes=int(a.n_vars),
    pairs_with_cells=int(len(pairs)), pairs_tested=int(pairs.tested.sum()),
    pairs_with_a_change=int((pairs.genes_changed_not_flagged.fillna(0) > 0).sum()),
    environment={"python": sys.version.split()[0],
                 **{m: version(m) for m in ("anndata", "numpy", "pandas", "scipy")}},
)
(out / "run.json").write_text(json.dumps(side, indent=2))
record_run(out / "run.json")
print(json.dumps({k: v for k, v in side.items() if k != "params"}, indent=2))
