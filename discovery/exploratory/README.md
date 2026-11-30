# Exploratory quick checks (not pipeline results)

Run once on 2026-11-30 from throwaway scripts (env `scproto-spatial`: Python 3.11.18,
scikit-learn 1.9.1, anndata 0.12.19, numpy 2.4.6, pandas 2.3.3, scipy 1.17.1). No run record,
no control for tissue region or disease status, no shuffled-label baseline. Kept so the numbers
quoted in the planning documents can be traced.

Question: can a regularized logistic regression predict, from a cell's OWN expression, whether
the cell touches a cell of type X (near) or is far from all of them (labels from
`discovery/proximity_niche.py`), in sections / mice / patients left out of training?

- `predict_contact_niche_nsclc_zeng.py`: NSCLC, leave one section out (all 6 sections come from
  one tumor); Zeng plaque rings, leave one mouse out. Output: `*.out.txt`.
- `predict_contact_niche_vannan.py`: lung fibrosis, next to an activated fibrotic fibroblast,
  5 folds grouped by patient. Output: `*.out.txt`.

Each is run with all genes and with only the genes the neighbour type expresses less than the
tested type (a guard against neighbours' transcripts).
