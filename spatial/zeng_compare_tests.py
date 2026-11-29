"""Zeng 2023: compare the paper's near-plaque test (zeng_paper_sdeg.py) with ours (zeng_niche_genes.py).

For each group and age: how many SDEGs the paper's method gives on real distances vs on
shuffled distances (false alarms), and how many real genes beat the best shuffled gene
(p below the smallest p seen in the shuffled run). Those are the ones we can trust.
Then: overlap of the trusted genes with our pseudobulk hits.

Run from the repo root, after both scripts (and zeng_paper_sdeg.py --shuffle):
    python spatial/zeng_compare_tests.py
Output: results/spatial_metacells/zeng2023_starmap_ad/paper_sdeg/compare_with_null_and_ours.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.run_record import record_run  # noqa: E402

R = Path("results/spatial_metacells/zeng2023_starmap_ad")
real = pd.read_csv(R / "paper_sdeg/sdeg.csv")
null = pd.read_csv(R / "paper_sdeg_shuffled/sdeg.csv")
ours = pd.read_csv(R / "niche_genes/genes.csv")
ours = ours[ours.hit]

rows = []
for (g, a), d in real.groupby(["group", "age"]):
    e = null[(null.group == g) & (null.age == a)]
    thr = e.p.min() if len(e) else None          # no shuffled SDEGs -> no threshold, not trusted
    trusted = d[d.p < thr].sort_values("p") if thr is not None else d.iloc[:0]
    mine = set(ours[ours.cell_type == g].gene)
    rows.append(dict(group=g, age=a, sdegs_real=len(d), sdegs_shuffled=len(e),
                     beat_shuffled=len(trusted), genes_beat_shuffled=" ".join(trusted.gene),
                     our_hits=len(mine), overlap_with_our_hits=len(mine & set(trusted.gene))))
out = pd.DataFrame(rows)
f = R / "paper_sdeg/compare_with_null_and_ours.csv"
out.to_csv(f, index=False)
side = f.with_suffix(".json")
side.write_text(json.dumps({"output": str(f)}, indent=2))
record_run(side)
print(out.drop(columns="genes_beat_shuffled").to_string(index=False))
