# Positive-control list: Pentimalli et al., NSCLC in 3D (CosMx)

- **Paper**: Pentimalli et al., "High-resolution molecular atlas of a lung tumor in 3D", bioRxiv, posted 10 May 2023, doi 10.1101/2023.05.10.539644 (v1). Later published in Cell Systems (2025) as "Combining spatial transcriptomics and ECM imaging in 3D for mapping cellular interactions in the tumor microenvironment".
- **Only the 2023 preprint was read.** The Cell Systems version was not available, so anything added or changed there is missing from this list.
- **Date written**: 2026-11-28.
- **Written from the paper only**, before looking at any analysis output: nothing under `results/`, any `runs/` folder, or `spatial_niche_analysis/` was opened. No web search.
- **Dataset**: CosMx, 960 genes, one non-small-cell lung cancer, 6 serial sections, 340,644 cells.
- **Machine-readable copy**: `pentimalli2025_nsclc3d.csv` (same entries, without the "reading notes" column).

## Sources used

1. Preprint text (extracted from the PDF): all of Results, Discussion, Methods and figure legends.
2. Preprint figure pages 45, 48, 49, 51, 57, 59, 61 (Fig 2, Fig 3, Ext data fig 3, Fig 4, Ext data fig 5, Fig 6, Ext data fig 6), rendered to images to read the gene labels on volcano plots and dot plots.
3. The authors' notebook `code_availability.Rmd`, only for definitions (niche naming, fibroblast subcluster numbering, pseudotime, EMT niche rectangle).
4. The labels file (gene panel and label columns with counts).

## What could not be read

- The Cell Systems 2025 version (see mismatches below: it clearly contains analyses that the preprint does not).
- Supplementary table 1, Supplementary figure 1 and the supplementary videos (not in the PDF).
- Ext data fig 4 and Fig 5 (pages 53 and 55) were read from their legends and the main text only, not from the images.
- Gene labels on figures are small. Labels in Fig 3c, 4b, 4e, 4g and Ext data fig 6f were read by eye from a rendered page; two labels in Fig 4b (KRT7, HLA-DQA1) overlap other marks and may be misread.
- Heatmaps (Ext data fig 5d, Fig 6a) were not read cell by cell; only what the text states is recorded, with a note where the heatmap appears to say more.

## How to read the tables

- **tier**: 1 = highlighted (abstract, a main-text Results finding, or a main figure); 2 = brief mention, supplementary only, or an aside.
- **kind**: the three requested kinds, plus one extra value, "niche-level signal, cell type not specified", used for three ligand-activity claims that the paper makes about a niche without tying them to one cell type. These do not fit the three kinds and are kept separate rather than forced into one.
- **genes**: `up:` and `down:` lists, semicolon-separated; the comparison is given in the niche column. Gene names use the panel's spelling (`HLA.DQA1`, not HLA-DQA1). Every gene named was checked against the 960-gene panel by script; all are in the panel, so "not in panel" is empty throughout (the paper only measured panel genes; panCK and aSMA appear as proteins only).
- In the CSV, `direction` is `up`, `down`, `mixed` or `none`, and the gene columns use `up:A;B|down:C;D`.
- Where the text names only a few genes and a figure labels more, the notes say which are which. Text-named genes are the safer controls.

## Tier 1: highlighted claims

| id | kind | cell type (paper) -> label | niche (paper) -> label [column] | genes (panel) | genes (not in panel) | evidence | confidence | reading notes |
|---|---|---|---|---|---|---|---|---|
| P01 | state change within a labelled cell type | Tumor cells infiltrating the desmoplastic stroma (vs tumor cells in the tumor core) -> `celltypes: Tumor cells` | 'desmoplastic stroma' compared against 'tumor core' -> `Desmoplastic stroma (vs Tumor core)` [niches_3D] | up:KRT19;KRT17;KRT6A;VIM;COL3A1;GAS6;CAV1;COL1A2;CXCL14;IGKC / down:EPCAM;CDH1;CLDN4;MET;AREG;VEGFA;HSP90AB1;ANXA1;MALAT1 | - | "we detected the upregulation of cytokeratins (KRT19, KRT17 and KRT6A)" (Results 5; Fig 3c; Ext data fig 3c-d) | high | Text names KRT19, KRT17, KRT6A, VIM (up) and EPCAM, CDH1 (down); the other genes are the labels on the Fig 3c volcano / Ext data fig 3d heatmap. Keratin increase also shown as panCK protein (Ext data fig 3c). |
| P02 | state change within a labelled cell type | Tumor cells assigned to the tumor surface (intermediate between core and stroma-infiltrating) -> `celltypes: Tumor cells` | 'tumor surface' (vs 'tumor core'; same direction as P01 but weaker) -> `Tumor surface (vs Tumor core)` [niches_3D] | up:KRT19;KRT17;KRT6A;VIM;COL3A1;GAS6;CAV1;COL1A2;CXCL14;IGKC / down:EPCAM;CDH1;CLDN4;MET;AREG;VEGFA;HSP90AB1;ANXA1;MALAT1 | - | "already demonstrated such molecular changes - albeit to a lesser extent" (Results 5; Ext data fig 3d) | medium | Paper shows this only as a 3-column row-scaled heatmap of the P01 genes; no separate surface-vs-core test or gene list. Per-gene direction is assumed to follow P01. |
| P03 | state change within a labelled cell type | Tumor cells ordered by pseudotime (EMT program) -> `celltypes: Tumor cells` | position along tumor pseudotime; median rank rises tumor core 0.39 -> tumor surface 0.50 -> desmoplastic stroma 0.85 -> `Tumor core; Tumor surface; Desmoplastic stroma (pseudotime itself: no matching label)` [niches_3D] | up:VIM / down:CDH1;EPCAM | - | "progressive activation of an EMT gene expression program from tumor core" (Results 5; Fig 3d-e; Ext data fig 3e-g) | high | Direction is for late vs early pseudotime. No pseudotime column in the labels file. |
| P04 | state change within a labelled cell type | Tumor cells inside the EMT niche (vs tumor cells outside) -> `celltypes: Tumor cells` | 'EMT niche' (one region at the interface of tumor surface and desmoplastic stroma) -> `Inside EMT niche (vs Outside EMT niche)` [EMT_niche] | up:LGALS1;NDRG1;MAF;JUNB;SPP1;DUSP1;IGFBP3;GADD45B;BGN;HLA.DQA1 / down:CEACAM6;KRT7;AREG;CDH1;ANXA1 | - | "almost spatially restricted to tumor cells in the 'EMT niche'" (Results 6; Fig 4b-c; Ext data fig 4a) | high | Text names only LGALS1 and NDRG1 (strongest). Other genes are labels read off the Fig 4b volcano; KRT7 and HLA.DQA1 labels are small/overlapping (medium confidence for those two). |
| P05 | state change within a labelled cell type | Mesenchymal-like tumor cells (pseudotime rank > 0.75; panCK+ CDH1low) -> `celltypes: Tumor cells` | 'EMT niche': density of late-pseudotime tumor cells peaks there although it lies in the tumor bed -> `Inside EMT niche` [EMT_niche] | up:VIM / down:CDH1;EPCAM | - | "one region ... where the density of mesenchymal-like tumor cells peaked" (Results 5; Fig 3f; Ext data fig 3h-i) | high | Claim is about pseudotime rank; gene directions are those the paper ties to late pseudotime. CDH1 loss validated by IF (Ext data fig 3i). |
| P06 | state change within a labelled cell type | Fibroblasts inside the EMT niche (vs fibroblasts outside) -> `celltypes: Fibroblasts` | 'EMT niche' -> `Inside EMT niche (vs Outside EMT niche)` [EMT_niche] | up:IGFBP5;VEGFA;FN1;JUN;JUNB;DUSP1;TAGLN;C11orf96;HSPB1;SPP1;IER3;COL11A1 / down:IGFBP7;PTGDS;MGP;LUM;COL14A1 | - | "Fibroblasts upregulated IGFBP5 and VEGFA" (Results 6; Fig 4e-f; Ext data fig 4c-e) | high | Text names IGFBP5, VEGFA, FN1 (up) and IGFBP7 (down); the rest are Fig 4e volcano labels. The paper later attributes this to myofibroblasts (S01), so it may be a subtype-composition effect within Fibroblasts. |
| P07 | state change within a labelled cell type | Macrophages inside the EMT niche (vs macrophages outside) -> `celltypes: Macrophages` | 'EMT niche' -> `Inside EMT niche (vs Outside EMT niche)` [EMT_niche] | up:SPP1;VIM;GLUL / down:HLA.DQB1 | - | "highly specific to macrophages in the 'EMT niche'" (Results 6; Fig 4g-h) | high | SPP1 labelled 4.6 FC, +57.3% expressing cells in Fig 4g. HLA.DQB1 (down) is a figure label only, barely left of zero (low confidence). |
| S01 | separately labelled subtype (falls under celltypes = Fibroblasts) | FN1+ COL11A1+ ACTA2+ 'myofibroblasts' -> `fibroblast_subclusters: 1` | spatially restricted to the tumor bed; density peaks in the EMT niche -> `niches_3D: Tumor core; Tumor surface. EMT_niche: Inside EMT niche` [niches_3D + EMT_niche] | up:FN1;COL11A1;ACTA2;IGFBP5;VEGFA;TAGLN | - | "spatially restricted the tumor bed and their density peaked in the EMT niche" (Results 7; Fig 5d; Ext data fig 5b,d,f) | high | Genes are up vs other fibroblast states. 'Tumor bed' has no label of its own; taken as Tumor core + Tumor surface. |
| S02 | separately labelled subtype (falls under celltypes = Fibroblasts) | JUN+ FOS+ IGF1+ 'activated fibroblasts' -> `fibroblast_subclusters: 2` | enriched in the desmoplastic stroma; collagen-rich ECM -> `Desmoplastic stroma` [niches_3D] | up:JUN;FOS;IGF1 | - | "'activated fibroblasts' were enriched in the desmoplastic stroma" (Results 7; Ext data fig 5b,d) | high | - |
| S03 | separately labelled subtype (falls under celltypes = Fibroblasts) | CD74+ HLA-DRB1+ 'antigen-presenting' fibroblasts -> `fibroblast_subclusters: 4` | 'immune niches' (homeostatic ECM); heatmap peak looks like macrophage niches -> `Macrophage islands; DC islands; T cell aggregates (paper says only 'immune niches')` [niches_3D] | up:CD74;HLA.DRB1;HLA.DQB1 | - | "lived in a homeostatic ECM and were spatially enriched in immune niches" (Results 7; Ext data fig 5b,d) | medium | Text does not say which immune niche; HLA.DQB1 from the Ext data fig 5b dotplot only. |
| S04 | separately labelled subtype (falls under celltypes = Fibroblasts) | TIMP1+ CCL19+ 'reticular' fibroblasts -> `fibroblast_subclusters: 5` | 'immune niches'; heatmap peak looks like dendritic cell and T cell niches -> `Macrophage islands; DC islands; T cell aggregates (paper says only 'immune niches')` [niches_3D] | up:TIMP1;CCL19 | - | "lived in a homeostatic ECM and were spatially enriched in immune niches" (Results 7; Ext data fig 5b,d) | medium | Text does not say which immune niche. |
| S05 | separately labelled subtype (falls under celltypes = Fibroblasts) | TIMP1+ CXCL10+ 'reticular' fibroblasts -> `fibroblast_subclusters: 6` | 'immune niches' -> `Macrophage islands; DC islands; T cell aggregates (paper says only 'immune niches')` [niches_3D] | up:TIMP1;CXCL10 | - | "lived in a homeostatic ECM and were spatially enriched in immune niches" (Results 7; Ext data fig 5b,d) | medium | Text does not say which immune niche. |
| P08 | state change within a labelled cell type | Dendritic cells engaged in CD80-CTLA4 interactions (vs dendritic cells not engaged) -> `celltypes: Dendritic cells` | proximity to CTLA4+ regulatory T cells (within a 50 um 3D neighbourhood); the summary scheme places IDO1+ dendritic cells in 'dendritic cell niches' -> `no matching label (nearest: DC islands)` [none (proximity); nearest: niches_3D] | up:IDO1;CD80;CXCL9 | - | "dendritic cells engaged in CD80-CTLA4 interactions upregulated the expression of IDO1" (Results 9; Ext data fig 6f; Fig 6h) | medium | Defined by a ligand-receptor score, not by a niche label. CD80 is up by construction (it defines the group). In Ext data fig 6f IDO1 and CXCL9 sit below the 1.33 fold-change line. |
| C01 | composition only | Fibroblasts, macrophages, cytotoxic T cells -> `celltypes: Fibroblasts; Macrophages; Cytotoxic T cells` | 'tumor surface' has more of these than 'tumor core' (core is dominated by tumor cells) -> `Tumor surface (vs Tumor core)` [niches_3D] | - | - | "tumor surface featured a higher count of fibroblasts, macrophages and cytotoxic T" (Results 4; Fig 2d) | high | - |
| C02 | composition only | Fibroblasts, plasma cells -> `celltypes: Fibroblasts; Plasma cells` | 'desmoplastic stroma' -> `Desmoplastic stroma` [niches_3D] | - | - | "featuring the highest fibroblast and plasma cell density" (Results 4; Fig 2d) | high | - |
| C03 | composition only | Vascular endothelium, pericytes -> `celltypes: Vascular endothelium; Pericytes` | 'vascular stroma' -> `Vascular stroma` [niches_3D] | - | - | "'vascular stroma' - rich in vascular endothelium and pericytes" (Results 4; Fig 2d) | high | - |
| C04 | composition only | Antigen-presenting cells (macrophages, dendritic cells) and regulatory T cells; tumor cells also abundant -> `celltypes: Macrophages; Dendritic cells; Regulatory T cells; Tumor cells` | 'macrophage niches' and 'dendritic cell niches' (embedded in the tumor surface) -> `Macrophage islands; DC islands` [niches_3D] | - | - | "APC and regulatory T cells were co-enriched in 'macrophage niches' and 'dendritic" (Results 4 and 9; Fig 2d-e; Fig 6a) | high | - |
| C05 | composition only | Cytotoxic T cells -> `celltypes: Cytotoxic T cells` | accumulate in 'T cell niches'; do not infiltrate the tumor bed or the EMT niche -> `niches_3D: T cell aggregates (depleted: Tumor core; Tumor surface). EMT_niche: depleted Inside EMT niche` [niches_3D + EMT_niche] | - | - | "did not infiltrate the tumor bed and accumulated in 'T cell niches'" (Abstract; Results 9; Fig 6a-b) | high | - |
| C06 | composition only | Fibroblasts and macrophages enriched (tumor cells 33.1%); vascular endothelium and pericytes among the lowest -> `celltypes: Fibroblasts; Macrophages; Tumor cells; Vascular endothelium; Pericytes` | 'EMT niche' -> `Inside EMT niche` [EMT_niche] | - | - | "Fibroblasts and macrophages were the main enriched cell types" (Results 6; Fig 4d; Ext data fig 4b,f,g) | high | - |

## Tier 2: brief, supplementary or vague claims

| id | kind | cell type (paper) -> label | niche (paper) -> label [column] | genes (panel) | genes (not in panel) | evidence | confidence | reading notes |
|---|---|---|---|---|---|---|---|---|
| P09 | state change within a labelled cell type | Tumor cells in the EMT niche as senders of IGF2 and receivers of ECM-receptor signals via integrins -> `celltypes: Tumor cells` | 'EMT niche' -> `Inside EMT niche` [EMT_niche] | up:IGF2;ITGA3;ITGAV;ITGB1 | - | "identified fibroblasts and tumor cells as main senders of 'ECM-receptor' and IGF2" (Results 8; Fig 5f,i; Ext data fig 5g) | low | Vague as an expression claim: these are ligand-receptor activity scores, and sender/receiver roles were scored only among cells inside the EMT niche; no inside-vs-outside expression test per cell type is reported for these genes. |
| P10 | state change within a labelled cell type | Fibroblasts ('THBS2+ myofibroblasts') in the EMT niche as senders of ECM-receptor ligands -> `celltypes: Fibroblasts (fibroblast_subclusters: 1 implied)` | 'EMT niche' -> `Inside EMT niche` [EMT_niche] | up:FN1;THBS1;THBS2;COL4A1 | - | "co-localization of THBS2+ myofibroblasts and SPP1+ macrophages" (Results 8; Fig 5f-h; Ext data fig 5g-l) | low | Vague as an expression claim (ligand activity scores; sender role scored within the niche). FN1 overlaps P06. The paper says individual signals also occur in other niches; only the combination is EMT-niche specific. |
| P11 | state change within a labelled cell type | CTLA-4+ regulatory T cells receiving CD80 from dendritic cells -> `celltypes: Regulatory T cells; Dendritic cells` | 'dendritic cell niches' / immune niches -> `DC islands` [niches_3D] | up:CTLA4;CD80 | - | "CD80 interactions mainly occurred between dendritic cells and CTLA-4+ regulatory T cells" (Results 9; Fig 6g; Ext data fig 6d) | low | Vague: an interaction claim, not a tested niche-dependent expression change. CTLA4 refers to regulatory T cells, CD80 to dendritic cells. |
| P12 | state change within a labelled cell type | Tumor cells as main MIF senders -> `celltypes: Tumor cells` | MIF activity 'widespread in the tumor bed' -> `Tumor core; Tumor surface` [niches_3D] | up:MIF | - | "Tumor cells indeed acted as main MIF (Macrophage Inhibitory Factor) senders" (Results 9; Ext data fig 6d-e) | low | Vague: says where MIF signalling is, not that tumor cells change MIF expression by niche. |
| N01 | niche-level signal, cell type not specified (outside the three requested kinds) | not specified (ligand activity summed over all sender cells; received by most cell types except tumor cells) -> `no matching label` | 'dendritic cell niches' and 'T cell niches' -> `DC islands; T cell aggregates` [niches_3D] | up:CCL19;CCL21;CXCL9 | - | "marked location of 'dendritic cell niches' and 'T cell niches'" (Results 9; Fig 6d-e; Ext data fig 6a-d) | medium | Niche-level ligand activity, not a per-cell-type expression claim. |
| N02 | niche-level signal, cell type not specified (outside the three requested kinds) | not specified (LGALS9 network 'involved all cell types'; CD80 mainly dendritic cells) -> `no matching label` | all immune niches (dendritic cell, macrophage and T cell niches) -> `DC islands; Macrophage islands; T cell aggregates` [niches_3D] | up:LGALS9;CD80 | - | "ligands with the strongest shared upregulation across all immune niches" (Results 9; Fig 6d,f,g; Ext data fig 6a) | medium | Niche-level ligand activity. Fig 6d also labels SPP1, PTPRC, ICAM1, CCL3, ITGB2 as enriched in macrophage niches and Ext data fig 6a labels CCL5, IL16, CXCL10, ICAM2, CD40LG, IL2, TGFB1, CXCL12 for T cell niches; none is discussed in the text. |
| N03 | niche-level signal, cell type not specified (outside the three requested kinds) | not specified (EMT-niche ligand activity; senders assigned in P07, P09, P10) -> `no matching label` | 'EMT niche' (vs rest of the tumor bed) -> `Inside EMT niche` [EMT_niche] | up:SPP1;FN1;IGF2;THBS2;THBS1;COL4A1 | - | "combination of SPP1, FN1, IGF2 and THBS2 spatial activity was collectively restricted" (Results 8; Fig 5f-i; Ext data fig 5h-l) | medium | Niche-level ligand activity. |
| C07 | composition only | Infiltrating tumor cells (tumor cells outside the tumor bed) -> `celltypes: Tumor cells` | preferentially in 'macrophage niches', 'dendritic cell niches', 'desmoplastic stroma', 'alveolar spaces' -> `Macrophage islands; DC islands; Desmoplastic stroma; Alveolar spaces` [niches_3D] | - | - | "preferential infiltration of 'macrophage niches', 'dendritic cell niches', 'desmoplastic stroma' and 'alveolar" (Results 5; Ext data fig 3a-b) | high | - |
| C08 | composition only | Lung-resident cell types: respiratory epithelium and basal epithelial cells; alveolar cells; smooth muscle cells -> `celltypes: Respiratory epithelium; Basal epithelial cells; Alveolar cells; Smooth muscle cells` | 'airways'; 'alveoli'; 'smooth muscle' (niche definitions) -> `Airways; Alveolar spaces; Smooth muscle structures` [niches_3D] | - | - | "'airways' (Respiratory epithelium high, Basal epithelial cells high), 'alveoli' (Alveolar cells high)" (Methods (niche annotation); Fig 2d) | high | - |

## What the paper did NOT analyse

Niche-dependent expression within a cell type is reported for only four `celltypes` labels: **Tumor cells**, **Fibroblasts**, **Macrophages** (all three by formal inside-vs-outside or niche-vs-niche tests) and **Dendritic cells** (one interaction-based test). Regulatory T cells appear only in a vague interaction statement (P11).

No niche-dependent expression or state is reported for any of these; anything found there later counts as not reported by the paper:

- Cytotoxic T cells (location only: T cell niches, excluded from the tumor bed)
- Regulatory T cells (location, plus the CTLA4 interaction statement; no niche contrast)
- Monocytes
- Plasma cells (location only: desmoplastic stroma, collagen-rich matrix)
- B cells
- Mast cells
- Cycling immune cells
- Vascular endothelium, Pericytes (location only: vascular stroma; low in the EMT niche)
- Lymphatic endothelial cells
- Smooth muscle cells
- Respiratory epithelium, Basal epithelial cells, Alveolar cells (location only)

Also not analysed, within the cell types that were studied:

- Tumor cells in niches other than tumor core, tumor surface, desmoplastic stroma and the EMT niche (e.g. tumor cells inside macrophage or dendritic cell niches, alveolar spaces): counted, never profiled.
- Macrophages and fibroblasts in any niche contrast other than inside vs outside the EMT niche (e.g. macrophages in macrophage niches vs elsewhere; fibroblasts in vascular vs desmoplastic stroma by direct test).
- Dendritic cells inside vs outside dendritic cell niches (the only test is CD80-CTLA4 engaged vs not).
- 'Matrix fibroblasts' (LUM+ MGP+ TIMP1+, `fibroblast_subclusters` 3): defined, but the text makes no location claim for them.
- Macrophage subtypes: none are defined.

Not expression claims, so not in the tables: matrix imaging results (fibroblasts and plasma cells sit in collagen-rich matrix; tumor cell neighbourhoods have the lowest collagen and elastin; myofibroblasts sit in collagen- and elastin-depleted matrix; the EMT niche is collagen-poor) and the TCGA survival signature (LGALS1, NDRG1, IGFBP5, VEGFA, SPP1).

## Mismatches between the preprint and the deposited labels

**Niche names (`niches_3D`).** The preprint (and the notebook) use different names from the deposited object. Mapping below is by name and by the matching structure of the list; the preprint gives no per-niche cell counts, so it cannot be checked by counts.

| Preprint / notebook name | Deposited `niches_3D` value |
|---|---|
| Tumor core | Tumor core |
| Tumor surface | Tumor surface |
| Airways | Airways |
| Alveoli (once "alveolar spaces") | Alveolar spaces |
| Desmoplastic stroma | Desmoplastic stroma |
| Vascular stroma | Vascular stroma |
| Smooth muscle | Smooth muscle structures |
| Macrophage niches | Macrophage islands |
| Dendritic cell niches | DC islands |
| T cell niches | T cell aggregates |
| (cells with incomplete 3D neighbourhoods) | Excluded |

Total non-excluded cells agree: 340,644 - 122,266 = 218,378, the number of centre cells the preprint analyses.

**`niches_2D`.** The preprint describes 10 2D niches, including a 'macrophage-rich stroma' and no dendritic cell niche. The notebook's 2D naming has both 'Macrophage-rich stroma' and 'Macrophage niches'. The deposited column has 9 non-excluded values with a single 'Macrophage islands' (18,446 cells, against 4,802 in 3D) and no 'macrophage-rich stroma'. Whether the two were merged or one was renamed is **unresolved**. `Excluded` is 122,271 in 2D against 122,266 in 3D (5 cells differ; not explained). No claim in this list relies on `niches_2D`.

**`fibroblast_subclusters`.** Deposited as numbers 1 to 6; the preprint uses names. Mapping, from the colour legend of Ext data fig 5c against the dot plot rows of Ext data fig 5b (the notebook confirms 1 = myofibroblasts and gives the same marker order):

| Value | Preprint name | Markers | Cells |
|---|---|---|---|
| 1 | myofibroblasts | FN1, COL11A1, ACTA2 | 14,318 |
| 2 | activated fibroblasts | JUN, FOS, IGF1 | 13,401 |
| 3 | matrix fibroblasts | LUM, MGP, TIMP1 | 17,950 |
| 4 | antigen-presenting fibroblasts | CD74, HLA-DRB1 | 9,746 |
| 5 | CCL19+ reticular fibroblasts | TIMP1, CCL19 | 4,208 |
| 6 | CXCL10+ reticular fibroblasts | TIMP1, CXCL10 | 2,981 |

Clustered fibroblasts agree: 340,644 - 278,040 = 62,604, as in the preprint. Only fibroblasts with more than 100 transcripts were clustered, so 26,946 of the 89,550 `Fibroblasts` are `Excluded` here.

**`EMT_niche`.** Not a clustering result: the notebook defines it as a fixed rectangle in the aligned x/y coordinates, applied to all six sections. 24,496 cells inside, matching Fig 4d. It therefore includes cells that are `Excluded` in `niches_3D` (first and last sections, section edges), and every cell type inside the rectangle, not only the three the paper discusses.

**No label for two things the paper uses.** Tumor pseudotime rank has no column in the labels file (P03, P05 can only be scored through niche labels). 'Tumor bed' has no label; it is taken as Tumor core + Tumor surface.

**Tumor cell counts.** The preprint analyses 38,804 tumor cells with a 3D niche; the deposited object has 59,999 `Tumor cells` in total (the rest are `Excluded`).

**Published version differs from the preprint.** The notebook follows the published figure numbering (pseudotime in Fig 6, EMT niche in Fig 7) and contains analyses absent from the preprint: matrix "compartments" (`ECM_clusters`) with fibroblast matrisome genes compared across them, and a tumor early-vs-late pseudotime gene comparison. Its volcano thresholds (15% difference in expressing cells, log2 fold change 0.5) also differ from the preprint's (5%, fold change 1.33), so the genes labelled in the published figures may differ from those listed here. None of the notebook-only analyses were turned into entries.

**Small inconsistencies inside the preprint.** "VEGA" in the Fig 4 legend is VEGFA. The ligand count is given as 165 in Results and 164 in Methods and legends. Methods lists sections "6, 12, 18 and 24" for edge exclusion where the CosMx sections are 10, 16, 22, 28.

## Environment

No analysis was run to produce this list. The only code used was a short script that checked each gene name against the 960-gene panel in the labels file and wrote the CSV (Python 3 standard library only).
