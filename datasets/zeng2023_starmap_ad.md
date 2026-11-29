# Zeng 2023: STARmap PLUS, Alzheimer's mouse model

Spatial pick 1 in `docs/dataset-options.md`, for the task in `tasks/spatial_metacells.md`.
Download command: `docs/runbook.md` (search "Zeng"). Status on `clean-v2`: **downloaded, converted, steps 2–3 done**
(2026-11-29). Results: section "Our results" below.

**Paper:** Zeng H. et al. 2023, "Integrative in situ mapping of single-cell transcriptional
states and tissue histopathology in a mouse model of Alzheimer's disease", *Nature
Neuroscience* 26:430–446. doi:10.1038/s41593-022-01251-x (free copy: PMC11332722).
**Data:** Zenodo 10.5281/zenodo.7332091.

**In one sentence:** some brain cells change which genes they use depending on how close
they sit to an Alzheimer's plaque, and this dataset tells us where every plaque is from a
stain, not from the genes.

## The biology, in 5 minutes

- **Alzheimer's disease** is a brain disease where two kinds of protein junk build up:
  - **Amyloid plaques:** sticky clumps of a protein (amyloid-beta) that pile up *between*
    cells. Each plaque is a small spot, about 10–15 µm across (a cell is about 10 µm).
  - **Tau tangles (p-tau):** a twisted protein *inside* neurons. Less important for us.
- **The mice:** "TauPS2APP" mice carry human disease genes, so they grow plaques and tau as
  they age. Control mice are normal mice of the same age. 8 mice in total: diseased and
  control, at 8 months and 13 months old, 2 of each.
- **The method (STARmap PLUS):** a thin brain slice is imaged so that, for every cell, we
  get (a) counts of 2,766 genes and (b) its x/y position. In the *same slice*, the plaques
  are stained with a dye and imaged. So we know each cell's distance to the nearest plaque.
- **The cell types that matter:**

| Cell type | Plain-language job | What it does near plaques |
|---|---|---|
| **Microglia** | The brain's immune cells: cleaners that sense and eat debris | Touch the plaque and switch to an "attack" mode |
| **Astrocytes** | Support cells: feed neurons, keep the area tidy | Become "reactive" in a ring a bit further out |
| **Oligodendrocytes, OPC** | Make myelin, the insulation around nerve fibers; OPC are their young form | Gather in the outer ring; weaker gene changes |
| **Neurons** | Send signals | Fewer of them right next to plaques (they die or move away) |

**The picture the paper draws ("core–shell"):** a plaque sits in the middle; microglia wrap
it tightly (0–10 µm, the "core"); reactive astrocytes, OPC and oligodendrocytes form a looser
ring around that (10–40 µm, the "shell"). Same cell type, different place, different genes.

## The labels in the data, explained

Each row of the data is **one cell**. All labels below belong to the cell.

**Which mouse and slice the cell comes from:**

| Column | Values | Meaning |
|---|---|---|
| `label` | e.g. `13months-disease-replicate_1` (8 values) | The sample's full name = age + group + replicate. **1 sample = 1 mouse = 1 brain slice.** Use this as "the mouse" |
| `donor_id` | e.g. `ADmouse_9494` | The mouse's ID. Same as `label`, just a code |
| `group` | `disease` / `control` | Disease = Alzheimer's mouse (has plaques). Control = normal mouse |
| `time` | `8months` / `13months` | Age of the mouse. At 13 months the disease is further along |
| `replicate` | `replicate_1` / `replicate_2` | There are 2 mice per (age, group). This says which one |
| `batch` | `batch_1` … `batch_4` | Which lab run (day) the slice was processed in. Each diseased mouse shares a batch with a control mouse, except one. Useful later for the batch-effect question |

Batches: batch_1 = 8-month control + disease (rep 1); batch_2 = 13-month control + disease
(rep 1); batch_3 = 8-month disease (rep 2) alone; batch_4 = the other three.

**Where in the brain:**

| Column | Values | Meaning |
|---|---|---|
| `region` | Cortex, Hippocampus, Corpus Callosum, Alveus | Brain area. Cortex = outer layer (thinking). Hippocampus = memory area, hit early by Alzheimer's. Corpus callosum and alveus = bundles of nerve fibers (mostly oligodendrocytes, no neuron bodies) |
| `region_merged` | same, with Alveus merged into Hippocampus | Coarser version |

**What kind of cell** (two levels; the authors made both by clustering the gene data):

| `top_level_cell_type` | What it is | `sub_level_cell_type` inside it |
|---|---|---|
| `CTX-Ex` | Excitatory neurons of the cortex ("on" signal) | CTX-Ex1–4 (cortical layers) |
| `CA1`, `CA2`, `CA3`, `DG` | Excitatory neurons of the hippocampus, by sub-area | CA1-Ex, CA2-Ex, CA3-Ex, DG |
| `Inh` | Inhibitory neurons ("off" signal) | Pvalb, Pvalb_Nog, Sst, Vip, Lamp5, Cnr1 (named after a marker gene) |
| `LHb` | Neurons of the lateral habenula (a small deep area) | LHb |
| `Micro` | **Microglia** (immune cleaners) | Micro1, Micro2 = normal; **Micro3 = DAM**, the attack state near plaques |
| `Astro` | **Astrocytes** (support cells) | Astro1, Astro2 = normal (differ by location); **Astro3 = reactive (DAA-like)** |
| `Oligo` | Oligodendrocytes (make myelin) | Oligo1 (most), Oligo2 (more in disease), Oligo3 |
| `OPC` | Young oligodendrocytes | OPC |
| `Endo` | Blood-vessel lining cells | Endo1–3 |
| `SMC` | Smooth muscle cells around blood vessels | S1–S5 |

**Watch out:** Micro3 and Astro3 are disease states the authors found *by clustering
expression*. So they are not independent of expression. For our test, use only the top
level as "cell type". The sub level is useful as a check: is a niche gene just "more Micro3
near plaques", or does it change even inside Micro3?

**The niche** (added by our converter; not in the authors' tables):

| Column | Values | Meaning |
|---|---|---|
| `plaque_dist_um` | number, in µm | Distance from the cell's center to the edge of the nearest plaque. Empty in control mice (no plaques) |
| `plaque_ring` | `0-10`, `10-20`, `20-30`, `30-40`, `40-50`, `>50` | The same distance in 10 µm rings, as in the paper. **This is our niche label.** `0-10` = touching the plaque; `>50` = far away, a normal neighbourhood |

So **yes, there are niche labels, but we build them**: from the plaque stain, not from genes.
There is no ready-made "niche" column from the authors.

## What the paper claims

Rings = distance from the plaque edge. Genes are the paper's examples; all are in the
2,766-gene panel.

| Cell type | Where | Genes that go up | How strong the claim is |
|---|---|---|---|
| Microglia | 0–10 µm (also 10–20) | Trem2, Apoe, Cst7, Ctsb, Cd9, C1qa, Ctsd, Ccl3, Cd63, Grn | Main finding. >70% of cells in the 0–10 µm ring are this microglia state ("Micro3", also called **DAM**, disease-associated microglia) |
| Astrocytes | 10–20 µm (paper also says 10–40) | Gfap, Vim, Clu | Main finding. A reactive state ("Astro3", "DAA-like") appears later, at 13 months |
| Oligodendrocytes | near plaques, distance not stated | C4b, Klk6 (maybe also myelin genes) | Weaker; vague wording in the paper |
| OPC, oligodendrocytes, endothelium | 10–30 µm | none named | Only "more cells here", no gene change claimed |
| Neurons | 0–10 µm | none named | Only "fewer cells here" |

A full list of claims, with quotes and caveats, is on Mahmoud's branch:
`discovery/controls/zeng2023_starmap_ad.md` (branch `spatial-discovery`, not merged).

**Gene to distrust:** Gfap seen in microglia or oligodendrocytes. The paper says this is
probably RNA from astrocyte arms lying over those cells, not real expression ("spillover").

## What other papers say (from memory, not re-checked)

- **Keren-Shaul et al. 2017, *Cell*:** first described DAM in a different Alzheimer's mouse
  (5xFAD), using single-cell RNA without positions. DAM turn on Trem2, Apoe, Cst7, Lpl and
  sit at plaques. So the microglia state is well established, not a one-paper claim.
- **Chen et al. 2020, *Cell*:** spatial data in another Alzheimer's mouse; found
  "plaque-induced genes" that rise near plaques, mostly the same microglia and complement
  genes.
- **Habib et al. 2020, *Nature Neuroscience*:** described disease-associated astrocytes
  (DAA), with Gfap and Vim up, in Alzheimer's mice and aging.

## Why this fits our spatial task

Checked against "What a dataset needs" in `tasks/spatial_metacells.md`:

| Need | Met? | Why |
|---|---|---|
| 1. Spatial data with cell type and niche | ✓ | Cell types given; niche = distance ring to nearest plaque |
| — niche made independently of expression | ✓ **(main reason)** | Plaques come from a dye stain, not from RNA. In most datasets the niche label is built from the same genes, which makes the test circular |
| 2. A cell type that changes genes by niche, backed by literature | ✓ | Microglia at 0–10 µm; astrocytes at 10–20 µm. Three independent labs agree |
| 3. Baselines mix these cells | **? not tested** | See risks below. This is the first thing to check |
| 4. Several donors or slides | ~ | 8 mice, but only 4 have plaques (2 per age) |

Bonus: control mice have no plaques, so a "near-plaque" state should show up only in
diseased mice. That is a free sanity check.

## Risks: what could make it a bad fit

- **The microglia state may be too strong.** The paper's "Micro3" label was itself found by
  clustering expression, so plain clustering can already find it. If SEACells and
  Leiden-on-scVI already separate near-plaque microglia, there is no gap for scProto to fill.
  The subtler astrocyte shell (10–20 µm) may be the better test.
- **Never give scProto the sub-level labels** (Micro1–3, Astro1–3, Oligo1–3). They come from
  expression clustering. Use only top-level types (Micro, Astro, Oligo) plus plaque distance.
- **Very sparse cells:** median 175 RNA counts per cell. A small niche program (a few genes)
  may be invisible cell by cell. Averaging cells (metacells) should help most here, but it
  also means the signal is hard to measure.
- **Few cells near plaques:** about 1,050 cells of all types within 10 µm, across 4 mice.
  One 8-month mouse has only 18 microglia there.
- **Batch effect across mice: not checked.** scProto's batch removal only helps if mice
  actually differ technically. Check this early (the NSCLC set lacked it).

## What Mahmoud's branch already found (not merged, one-sample checks)

- When cells are grouped from expression only, in small groups (~75 cells), near-plaque
  microglia are **barely separated** from other microglia. Good news for us: baselines may
  indeed mix them.
- But with larger groups (~400 cells), expression-only grouping **does** find a DAM-like
  microglia group (68% of it is Micro3). So the gap depends on group size and must be
  checked with real SEACells and Leiden-on-scVI.
- A per-cell gene test pooled over the 4 diseased mice recovers the paper's genes: 6 of 10
  microglia genes and 2 of 3 astrocyte genes. Oligodendrocyte genes: 0 of 7. No single mouse
  passes alone (too few cells).
- A planted test (genes made artificially stronger in some cells): a 5-gene program is not
  found at any strength; a 20-gene program only when four times stronger. The data is sparse.

Source: `results/spatial_discovery/README.md` on branch `spatial-discovery`.

## Our results (2026-11-29): steps 2–3 of the plan

Plan (`tasks/spatial_metacells.txt`): 1 paper check (above), **2 count cells, 3 find niche
genes**, 4 can PCA separate them (not done yet: we decide how together), then SEACells.
Code: `spatial/zeng_niche_genes.py`; command in `docs/runbook.md`. Output files:
`results/spatial_metacells/zeng2023_starmap_ad/niche_genes/`. Ran at commit `dda2a21` (our test) and `bdd72bf` + `17f89a9` (paper-test comparison). The exact commit of each run is in its `summary.json`.

### Step 2: how many cells per cell type and ring

Diseased mice only (controls have no plaques). Each cell: **total over the 4 mice (smallest
single mouse)**. The small number matters: a mouse with 4 cells can't tell us anything.

| Cell type | 0–10 µm | 10–20 | 20–30 | 30–40 | 40–50 | >50 (far) | in control mice |
|---|---|---|---|---|---|---|---|
| Micro | **593 (18)** | 262 (48) | 138 (16) | 139 (9) | 130 (17) | 1,320 (281) | 1,150 |
| Astro | 48 (4) | **143 (23)** | 179 (27) | 224 (35) | 214 (43) | 2,727 (622) | 3,254 |
| Oligo | 87 (10) | 242 (36) | 344 (49) | 367 (53) | 442 (71) | 4,441 (989) | 5,342 |
| OPC | 20 (1) | 43 (4) | 43 (6) | 26 (5) | 30 (3) | 505 (107) | 602 |
| CTX-Ex | 180 (7) | 530 (88) | 659 (129) | 721 (140) | 786 (183) | 5,891 (1,105) | 9,716 |
| Inh | 30 (4) | 76 (13) | 112 (24) | 129 (22) | 116 (26) | 1,474 (307) | 2,226 |
| Endo | 36 (3) | 110 (16) | 135 (19) | 163 (22) | 135 (18) | 1,484 (358) | 2,105 |
| SMC | 27 (4) | 51 (7) | 57 (9) | 82 (7) | 54 (4) | 931 (192) | 1,195 |
| CA1, CA2, CA3, DG, LHb | ≤ 29, smallest mouse 0 | | | | | | |

What this says:
- **Microglia pile up at the plaque:** 593 in the 0–10 µm ring, more than in 10–50 µm
  together. Matches the paper. But one 8-month mouse has only 18 there.
- **Astrocytes avoid the plaque itself** (48 cells at 0–10 µm) and sit in the next rings.
  Their niche is 10–30 µm, as the paper says.
- **Hippocampal neurons (CA1–3, DG) are never near plaques** in some mice. They can't be tested.
- **Every near ring is small:** 100–600 cells over 4 mice. A metacell method with about 75
  cells per metacell would have only a few metacells per near ring.

Full tables: `counts_top_level.csv`, `counts_sub_level.csv`, `counts_by_mouse.csv`.

### Step 3: which genes change near plaques, inside one cell type

**How:** for each cell type, compare cells in one near ring (0–10, 10–20 or 20–30 µm) with
cells of the same type far away (>50 µm), in the 4 diseased mice.
- **Pseudobulk:** add up all counts per mouse and group first, so we compare 4 mice, not
  thousands of cells. Cells from the same mouse are not independent samples.
- A gene is a **"niche gene" (hit)** if all 4 of these hold:
  - it changes at least 1.4-fold (|log2 fold change| ≥ 0.5);
  - it goes the same direction in every mouse;
  - a per-cell test agrees (FDR < 0.05; FDR = expected share of false alarms);
  - it has at least 20 counts.
- Done for both label levels. *Top level* (e.g. all microglia) asks "does the niche change
  this cell type?". *Sub level* (e.g. only Micro1) asks "does the niche change cells *inside*
  a cluster the authors already found?". The second kind is what clustering missed, which is
  closest to your idea.

**Check 1: we recover the paper's genes.** This shows our rings and test are sound.

| Paper claim | Genes we recover (same direction) |
|---|---|
| Microglia, 0–10 µm | **10 of 11**: Cst7, Apoe, Ccl3, Trem2, Cd9, Cd63, Ctsd, Cd83, Ctsb, Grn. C1qa goes up too, but below our size cutoff |
| Astrocytes, 10–20 µm | **2 of 3**: Gfap, Vim. Clu goes up in 4/4 mice but just misses the cutoffs |
| Oligodendrocytes, 10–20 µm | **0 of 7**. Klk6 doubles but is too noisy (45 counts) |

Same as Mahmoud's earlier check. The microglia and astrocyte signals are real here; the
oligodendrocyte one is not visible.

**Niche genes found** (40 cell type × ring pairs had enough cells; 264 hits):

| Cell type, ring | Hits | Main genes (↑ up near plaque, ↓ down) | Reading |
|---|---|---|---|
| **Micro, 0–10** | 78 | ↑ Gpnmb, Spp1, Cst7, Tyrobp, Ccl3, Trem2, Apoe; ↓ P2ry12 | The DAM attack program. P2ry12 is the "calm microglia" gene, so ↓ fits |
| Micro, 10–20 | 29 | ↑ Ccl3, Cst7, Clec7a, Hif1a, Trem2; ↓ P2ry12, Siglech | Weaker version of the same |
| **Astro, 10–20 / 20–30** | 5 / 10 | ↑ Vim, Gfap, Gsn, Stat3, Slc39a14, Mt1, Cd9 | Reactive astrocytes (Stat3 is a known switch for this) |
| Oligo, 10–20 / 20–30 | 12 / 16 | ↑ Scrg1, Nrcam, Tubb5, C4b; also Cd68, Cst7, Snap25 | Mixed: part may be real, part looks like other cells' RNA (see warning) |
| CTX-Ex neurons, 10–30 | 6–8 | ↑ Cxcl14, Tox, Opalin; also Gfap, C1qa, Cst7 | Mostly other cells' RNA |

**Inside the authors' clusters (sub level), the most relevant finding for our task:**

| Sub-type | What the authors call it | Near-plaque genes we find inside it |
|---|---|---|
| **Micro1** (0–10 µm, 76 cells) | normal microglia | ↑ Cst7, Apoe, Ctsb, Cd9; ↓ Sparc |
| **Micro2** (0–10 µm, 76 cells) | normal microglia | ↑ Cst7, Ccl3, Ctsl, Trem2, Apoe, Clec7a, Cd63; ↓ Selplg |
| Micro3 (0–10 µm, 434 cells) | DAM, already the attack state | ↑ Gpnmb, Apoe: even DAM go further at the plaque |
| Astro1, Astro2 (20–30 µm) | normal astrocytes | ↑ Gfap |
| CTX-Ex2 neurons (20–30 µm) | one cortical layer | 21 genes, mostly neuron genes up; unexplained, may be technical |

**What this means for your idea:** microglia that clustering labeled "normal" (Micro1, Micro2)
but that sit at a plaque **already run part of the attack program**. Clustering put them with
normal microglia anyway. This is exactly the kind of cell your idea is about: a niche program
inside a cluster, missed by expression clustering. Caveats: only about 76 cells each, and the
paper reads them as cells "on the way" to becoming DAM. Step 4 (PCA) will tell us whether they
are truly mixed with far-away Micro1/2 or just sit at the edge of their cluster.

### The paper's own test vs ours

**First try, from the paper's Methods text:** this did not reproduce their gene lists. It found
too many genes (256 vs their 76 for all cells at 13 months). The reason: the Methods text
leaves out or misdescribes steps that their code does. So we read the authors' code.

**Their code:** github.com/wanglab-broad/mAD-analysis (commit 4948a99), file
`R/AD_DataProcess_rerun.Rmd`. Re-implemented step by step in `spatial/zeng_paper_code_sdeg.py`;
its docstring lists each step. The earlier text-based version (`spatial/zeng_paper_sdeg.py`)
is kept only as a record. SDEG = "spatially differentially expressed gene", their word for a
gene that is higher near plaques.

What the code does differently from the Methods text:

| Step | Methods text says | Code does |
|---|---|---|
| Genes tested (all cells) | all | only genes detected in > 5% of cells of a mouse |
| Grouping genes by distance profile | per age | both ages together; a group's peak is looked for only within 0–40 µm |
| Correction for testing many genes | "adjusted P" | Holm, a stricter kind than the one we used first |
| Cell types | same as all cells | **no grouping**: each gene's own peak bin; all 4 diseased mice pooled; raw counts; P < 0.05 with **no correction** |
| Genes shown in their figures | not stated | stricter: P < 0.01, and genes common in other cell types removed (an ambient-RNA filter) |

**Result: their main gene list now reproduces, and it is real.**
As before, we ran everything twice: on real distances, and on distances shuffled among cells
of the same mouse. On shuffled distances, every gene found is a false alarm.

| List | Paper reports | We get, real distances | False alarms (shuffled) | What the list means |
|---|---|---|---|---|
| All cells, 13 months | 76 | **68** | 5 | Reproduced. Mostly microglia genes (C1qa, Cst7, Hexb, Trem2, Apoe) |
| All cells, 8 months | 49 | 24 | 0 | Real, but half as many. Likely because our rings are drawn slightly differently, and 8-month mice have few plaques |
| Shared by both ages | 36 | 20 | 0 | |
| Cell types, full list (their Supplementary Table 4) | not given in text | 430–530 per type | 390–560 | **Noise**: as many false alarms as real genes |
| Microglia, figure genes | — | 38 | 7 | Mostly real. Contains 9 of the paper's 11 named genes (Cst7, Apoe, Trem2, Ctsb, Cd9…) |
| Astrocytes, figure genes | — | 20 | 10 | About half noise. Contains Vim, Clu |
| Oligodendrocytes, figure genes | — | 42 | 11 | Mixed. Has the paper's C4b, Klk6, Cd9, but also Gfap, Vim, Snap25: other cells' RNA |

What this tells us:
- **The paper's main claims hold.** Their key genes come out with their own method and with ours.
- **Their all-cells list mostly says "there are more microglia near plaques".** That is a
  change in which cells are there, not a change inside one cell type. Our task needs the second.
- **Their per-cell-type lists are too loose to use as ground truth.** Why: each gene's highest
  bin is picked first and then tested for being high, with no correction for testing about
  2,700 genes. With small bins, some bin is always high by chance. Only their figure subsets
  are mostly real, and only for microglia.
- **Both methods agree on the core genes.** 20 of our 85 microglia hits are in their microglia
  figure list, including all the main ones. Ours finds more because it pools both ages and
  needs only all mice to agree.

**Decision: keep our test (pseudobulk, all mice agree) as the ground truth**, and use the
authors' code-faithful lists as a cross-check.

Files: `paper_code_sdeg/` (`sdeg_all_cells.csv`, `sdeg_cell_types.csv` with a
`figure_subset` column, `summary.json`) and `paper_code_sdeg_shuffled/`. The earlier
text-based attempt is in `paper_sdeg/` and `paper_sdeg_shuffled/`.

### Warnings about these results

- **Other cells' RNA ("spillover") is not removed well.** Our check asks: "does the gene's
  level in neighbouring cells of other types explain the effect?". It passed 263 of 264 hits,
  including Gfap in neurons and blood-vessel cells, which the paper itself calls spillover. So
  **the check is too weak; don't trust it**. Probable reason: the RNA comes from thin cell arms
  lying on top of the cell, not from neighbouring cell bodies. Until we have a better check,
  treat as suspect any hit that is a known marker of another cell type:
  - astrocyte genes (Gfap, Vim) in non-astrocytes;
  - microglia genes (C1qa, Cst7, Cd63, Cd68, Ctsb) in non-microglia;
  - neuron genes (Snap25, Atp1a3, Vsnl1) in glia.
  The microglia and astrocyte programs in their *own* cell type are not affected by this.
- **"Far" is not the same as "healthy".** Far-away microglia in diseased mice already have
  more Cst7 than microglia in control mice (log2 fold change 4.0). Reasons: plaques just
  above or below the thin slice are invisible to us, and the whole diseased brain is
  inflamed. So near-vs-far *underestimates* the plaque effect. Columns `lfc_near_vs_control`
  and `lfc_far_vs_control` in `genes.csv` show this per gene.
- **Few mice:** 4 diseased mice, and 3 for some pairs. "Same direction in every mouse" is the
  strongest evidence we can get here.

Files: `genes.csv` (every hit and every paper gene, with all numbers), `tested_pairs.csv`
(hits per pair), `subtype_share_by_ring.csv` (sub-type mix per ring), `summary.json` (rules,
versions, run record).

## Next: step 4 (to decide together)

Can PCA, which uses genes only and no positions, separate near from far cells of the same
type? Best candidates, from step 3:
- near-plaque Micro1/Micro2 vs far Micro1/Micro2;
- astrocytes at 10–30 µm vs far.

After that: batch effect between mice, then SEACells and Leiden-on-scVI.

## Data facts (counted by Mahmoud, 2026-11-28, on his branch)

- 72,165 cells × 2,766 genes, raw integer counts.
- 8 samples = 8 mice, 8,034–10,372 cells each.
- `top_level_cell_type`: 13 types. `sub_level_cell_type`: 33.
- `region`: cortex 33,006; hippocampus 32,640; corpus callosum 4,677; alveus 1,842.
- Plaques: only in the 4 diseased mice (88, 99, 136, 192 plaques).
- Cells per ring (diseased mice, 36,394 cells): 0–10 µm 1,054; 10–20 µm 1,557;
  20–30 µm 1,812; 30–40 µm 2,082; 40–50 µm 2,241; >50 µm 27,648.
- Units: 0.3167 µm per coordinate unit. Distance = centroid distance minus the plaque's mean
  radius (the paper grows the plaque outline instead, so irregular plaques differ slightly).
- Every CSV has a second header row (`TYPE`); skip it when reading.

## Environment

Conversion and steps 2–3 (Windows laptop, 2026-11-29): Python 3.13.11, anndata 0.13.2,
pandas 3.0.5, numpy 2.4.6, scipy 1.18.0. (Mahmoud's earlier conversion on Mac: Python 3.11.18,
anndata 0.12.19, pandas 2.3.3, numpy 2.4.6, scipy 1.17.1; same cell and ring counts.)
