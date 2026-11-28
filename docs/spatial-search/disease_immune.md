# Catalog: single-cell-resolution spatial transcriptomics of non-cancer disease and immune tissue (2022 to Nov 2026)

Compiled 2026-11-28. Purpose: positive controls and literature support for niche-dependent cell states found by a spatial-context metacell method.

## How this was verified (read first)

- **GEO facts** (title, release date, sample count, design text, supplementary file names and sizes) were read directly from the GEO series record and the GEO FTP listing for every GSE accession given below.
- **Data-availability statements** were extracted from the PMC full text of each paper (accessions listed are the ones printed in the paper).
- **Biology** (niche/state findings) comes from the PMC full text read through an automated summarizer limited to the first ~100,000 characters of each article, plus the PubMed abstract. Where only the abstract or only the GEO record was read, the section says so.
- **"unverified"** means I could not confirm the field from a primary page. Nothing here was filled from memory without a flag.
- I did **not** download or open any data object. "Labels deposited" is therefore based on file names, READMEs and data-availability text, not on inspecting the files.
- Triples are written as **(cell type or state; niche or location; key genes)**.
- Strength rating of published niche-state findings: **Strong** = several explicit cell-state-in-niche claims with genes and orthogonal validation; **Moderate** = a few explicit claims; **Weak** = mostly composition or a single claim; **None** = data only, no paper found.

## Summary table

| # | Dataset | Platform | Genes | Cells | Samples | Open data? | Niche labels deposited? | Strength of niche-state findings |
|---|---|---|---|---|---|---|---|---|
| 1 | Vannan 2025, lung fibrosis (human) | Xenium | 343 | 1.63 M | 45 cores, 35 lungs | Yes, GEO GSE250346 | Pathologist region annotations yes; computed niche labels unverified | Strong |
| 2 | Mayr 2024, IPF (human) | Visium + Xenium | 289 (Xenium) | unverified | Xenium: 2 IPF + 2 control + 3 IPF | Visium yes (Zenodo); Xenium deposit not stated | No (Xenium) | Strong (but niches defined on Visium) |
| 3 | Blumhagen 2026, IPF MUC5B (human) | CosMx | 984 (+24 custom) | unverified | 43 FOVs, 15 IPF + 10-13 controls | Yes, GSE282639 | unverified | Moderate |
| 4 | Nathwani 2026, IPF myeloid (human) | "subcellular-resolution" spatial, platform unverified | unverified | unverified | 4 GEO samples | Yes, GSE292589 | unverified | Moderate (abstract only) |
| 5 | Zhang 2026, COPD (human) | Xenium | 480 | 707 k high-confidence | 99 cores, 38 participants | Counts yes (GSE313006); linked metadata controlled (BioLINCC) | unverified | Strong |
| 6 | Markov 2025 preprint, SSc-ILD (human) | Xenium | lung panel + 94 add-on | unverified | 6 donor + 5 SSc lungs | Yes, GSE303048 | unverified | Weak |
| 7 | COVID-19 lung CosMx (human), no paper found | CosMx | 1000 | unverified | 6 patients, 2 slides | Yes, GSE327879 | unverified | None (GEO summary only) |
| 8 | Mycobacterial lung granuloma CosMx (human), no paper found | CosMx | 1000 | unverified | 7 patients (3 TB, 4 NTM) | Yes, GSE276083 | Annotation CSV deposited; content unverified | None |
| 9 | Mohapatra 2026 preprint, Mtb lung (mouse) | Xenium | 429 | unverified | 2 mice, 6 sections | Yes, GSE336209 | Seurat RDS with macrophage subclusters | Moderate |
| 10 | Brauer 2026, cryptococcal granuloma (mouse) | Xenium Prime 5K | 5K + 47 | unverified | 11 GEO samples | Yes, GSE328931 | unverified | Moderate (abstract only) |
| 11 | Cadinu 2024, DSS colitis (mouse) | MERFISH | 940 | 1.35 M | 15 mice, 52 slices | Yes, Dryad | Yes (`Leiden_neigh`, Tier1-3) | Strong |
| 12 | Garrido-Trigo 2023, IBD colon (human) | CosMx | 1000 (+20) | ~415 k (9 x ~46 k) | 9 patients, 171 FOVs | Yes, GSE234713 | Cell annotation CSV; niche labels unverified | Strong |
| 13 | Mennillo 2026, UC biopsies (human) | Xenium (+CosMx reanalysis) | 290 / 480 / 5K | 314 k (dataset 1) | TMAs; 33 pts in dataset 3 | Yes, GSE282123 + figshare | Annotated AnnData on figshare; neighborhoods unverified | Strong |
| 14 | Li 2026, IBD atlas CosMx vs Xenium (human) | CosMx 1K/6K, Xenium 377/322/5K | see left | >3 M total | >100 sections | Yes, GSE312415 / GSE312420 (CCF subset controlled) | unverified | Moderate |
| 15 | Pokatayev 2026, IBD fibroblast circuit (human + mouse) | Xenium | 480 | 4.48 M human, 2.79 M mouse | 16 patients, 12 mouse colons | Yes, SCP2927 / SCP3384 | AnnData on SCP; niche labels unverified | Strong |
| 16 | Bauer-Rowe 2025, Crohn's stricture + creeping fat (human) | Xenium | 470 custom | unverified | 5 strictures + 3 uninvolved | Yes, GSE296331 | Not stated | Strong |
| 17 | Pang 2026, IBD epithelial death (human) | Xenium | 475 | unverified | 51 biopsies | Yes, GSE330953 | unverified | Moderate (abstract only) |
| 18 | Olivas 2025 preprint, colectomy / pouch failure (human) | CosMx | 974 (+20) | unverified | 8 patients | Yes, GSE283625 | metadata CSV; content unverified | Weak |
| 19 | Boesch 2026, MASLD/MASH (human) | CosMx (+GeoMx, COMET, MILAN) | 1000 | 553 k | 10 samples | Yes, GSE312698 + Zenodo | unverified | Strong |
| 20 | Yakubovsky 2026, healthy liver, live donors (human) | MERFISH 500; Visium HD segmented; Visium | 500 / whole transcriptome | 76 k (Visium HD cells) | 16 livers | Yes, Zenodo | Zonation profiles; per-cell labels unverified | Strong (zonation) |
| 21 | Guilliams 2022, liver macrophage niches (human + mouse) | Molecular Cartography (+Visium, MICS) | 100 | unverified | unverified | Yes, GSE192742 | unverified | Strong |
| 22 | Fujiwara 2026, MASLD fibre morphology (human) | CosMx | 1000 | unverified | 4 biopsies (F2) | Yes, GSE292268 | unverified | Weak |
| 23 | Abedini 2024, CKD (human) | CosMx (+Visium) | 1000 (+50) | unverified | CosMx: 2 samples | Processed yes, GSE211785; raw withheld | CosMx h5ad with iPT subclusters | Moderate |
| 24 | Lake 2023, KPMP/HuBMAP kidney atlas (human) | Slide-seq2 (+Visium, 3D imaging) | whole transcriptome | unverified (67 pucks) | 6 donors (Slide-seq) | Processed yes, GSE183279; raw controlled | unverified | Strong |
| 25 | Polonsky 2024, kidney IRI day 28 (mouse) | seqFISH | 1300 | 221 k | 3 control + 3 IRI | Yes, Dryad + Zenodo | unverified (17 microenvironments in paper) | Strong |
| 26 | Xuanyuan 2025, kidney IRI time course (mouse) | Xenium (+Visium) | 300 | 1.37 M | 12 kidneys, 6 time points | Yes, GSE269719 + figshare | Processed AnnData; neighborhood labels unverified | Strong |
| 27 | Reck 2025, CKD fibrotic niche (human) | CosMx 1K and 6K | 980 / 6000 | 246 k (1K); 6K unverified | 13 (1K) + 7 (6K) | Yes, GSE253439 / GSE282059 | Seurat objects; niche labels unverified | Strong |
| 28 | Sultana 2025, crescentic GN incl. lupus (human) | Xenium | 480 | 3.2 M | 57 biopsies + controls, 8 slides | Yes, GSE294965 | Processed h5ad; niche labels unverified | Strong |
| 29 | Danaher 2024, childhood lupus nephritis (human) | CosMx | 960 | 532 k | 8 patients + 4 controls | Yes, Zenodo | unverified | Strong |
| 30 | Baker 2026, acute interstitial nephritis (human) | Xenium Prime 5K | 5001 + 100 | unverified | 9 GEO samples | Yes, GSE336890 + Zenodo | Annotated objects with cell types | Strong |
| 31 | Jarnagin 2026, early SSc skin (human) | Xenium Prime 5K (+Visium) | 5000 | 65 k | 10 patients | Yes, GSE312932 | unverified | Moderate |
| 32 | Steele 2025, skin fibroblast atlas (human) | Xenium 5K (+Visium) | 5000 | unverified | 3 AD sections (Xenium) | unverified | unverified | Moderate |
| 33 | Svraka 2026, psoriasis (human) | CosMx 6K | 6000 (+20) | unverified | 7 paired cores | Yes, GSE314158 | No (vendor flat files) | Weak |
| 34 | Bolton 2025, JIA synovium (human) | Xenium | 377 | 365 k | 8 children | Yes, GSE278969 | meta.tsv; niche labels unverified | Strong |
| 35 | Inamo 2026, JIA synovium (human) | Xenium | unverified | unverified | 9 GEO samples | Paper: dbGaP phs004370 (controlled); GEO GSE326837 also public | unverified | Strong |
| 36 | Siso 2026, RA synovium (human) | Xenium 417 + 5K; CosMx 1K | see left | 989 k (Xenium) | 6 RA, 3 OA, 3 healthy | Xenium yes, GSE347958; CosMx deposit not stated | No | Strong |
| 37 | Kuppe 2022, myocardial infarction (human) | **Visium spots only** (+smFISH validation) | whole transcriptome | 91,517 spots | 31 samples, 23 people | Yes, Zenodo / CELLxGENE / HCA | Spot-level niches | Strong, but NOT single-cell resolution |
| 38 | Neyazi 2026, cardiac sarcoidosis (human) | Xenium | Multi-Tissue panel + 100 custom (total unverified) | unverified | 8 control + 10 CS | Yes, GSE319771 | unverified | Strong |
| 39 | Tymm 2026, ICI myocarditis (mouse) | CosMx | unverified | unverified | 2 slides | Yes, GSE326904 | Seurat RDS; niche labels unverified | Moderate (abstract only) |
| 40 | Russell 2024, Slide-tags tonsil (human) | Slide-tags snRNA-seq | whole transcriptome | 5,778 nuclei | 1 donor, 1 array | Yes, SCP2169 | Cell types; LZ/DZ labels unverified | Strong (germinal centre zones) |
| 41 | Schott 2024, Open-ST lymph node (human; cancer patient) | Open-ST (+Xenium validation) | whole transcriptome | unverified | healthy + metastatic LN | Yes, GSE251926 / GSE263498 | unverified | Moderate |
| 42 | 10x Genomics demo: lymph node 5K preview, tonsil 377 | Xenium | 4,624 / 377 | 709 k (LN) | 1 each | Yes, vendor (CC BY) | No | None (vendor data) |
| 43 | Kamaraj 2026, fetal + paediatric thymus (human) | Stereo-seq (cell-bin unverified) | whole transcriptome | unverified | 8 ages | Yes, Zenodo + BioProject | unverified | Moderate (abstract only) |
| 44 | Melton 2025, T1D pancreas (human) | CosMx | 1010 | 392 k | 3 ND + 3 T1D, 71 FOVs | Yes, Zenodo | unverified | Moderate |
| 45 | Miranda 2025, adipose in obesity / weight loss (human) | Xenium | unverified | ~25 k (spatial cohort; unverified) | 12 people | Yes, GSE295862 + SCP3117 | Xenium object on SCP; niche labels unverified | Strong |
| 46 | Ounadjela 2024, first-trimester placenta (human) | Slide-tags multiome; STARmap-ISS 1001; STARmap-ISH 48 | see left | 1.9 k / 16 k / 869 k | 3-4 samples each | Yes, SCP2601 + Zenodo | unverified | Moderate |

In-scope single-cell-resolution datasets: 45 (entry 37 is listed because it was a named starting point, but it is spot-level only). Entries 4, 43 have an unverified platform or resolution.

---

# LUNG

## 1. Vannan et al. 2025: Xenium lung fibrosis (first test dataset)

- **Citation**: Vannan A, Lyu R, ... Banovich NE. "Spatial transcriptomics identifies molecular niche dysregulation associated with distal lung remodeling in pulmonary fibrosis." Nat Genet 2025;57(3):647-658. DOI 10.1038/s41588-025-02080-x. PMID 39901013, PMC11906353. Preprint bioRxiv 2023-12-17, DOI 10.1101/2023.12.15.571954 (PMID 38168317).
- **Platform / panel**: 10x Xenium, 343 genes (246 from an early Xenium human lung base panel + 97 custom).
- **Cells**: 1,630,319 cells; 299,018,086 high-quality transcripts, of which 121,794,939 overlap nuclei.
- **Samples**: 45 tissue cores (3-5 mm) from 9 unaffected donors and 26 PF patients = 35 lungs; 12 of 26 PF are IPF, others include sarcoidosis, CTD-ILD, IPAF. Four TMAs (TMA1-4) plus a replicate TMA5 with 17 samples. PF samples labelled "less affected" / "more affected" (>=75% pathology).
- **Tissue / species**: human distal lung.
- **Data location**: GEO **GSE250346** (public 2024-06-04; SuperSeries GSE276945; SubSeries GSE276934 labelled "[Visium]"). Files on GEO FTP: `GSE250346_RAW.tar` (164 GB, per-sample transcripts.csv.gz and others), full Xenium output bundles (.tar.gz, Xenium Explorer compatible), `GSE250346_Seurat_GSE250346_CORRECTED_SEE_RDS_README_082024.rds` (967 MB), `GSE250346_HE_annotations.tar.gz` (27 MB), five `IPFTMA*.svs.tiff.gz` H&E whole-slide images, `GSE250346_IPFTMA5.tar.gz` (45 GB), `GSE250346_RDS_README.txt`. Code: github.com/Banovich-Lab/Spatial_PF (transcript-niche code on branch `tniche`), Zenodo 10.5281/zenodo.14538392.
- **Access**: open.
- **Labels deposited**: cell-type annotations (paper states GEO holds "histopathology, gene expression data and cell-type annotations"); Seurat object has "expression data for nuclei and cell-level metadata" (README). **Pathologist annotations: yes**, as one geojson per annotated region plus a CSV mapping cells to annotated regions. GraphSAGE transcript embeddings (npy + node-meta CSV) are described in the README. Whether the Seurat metadata includes the C1-C12 / T1-T12 niche columns and lumen IDs: **unverified** (object not opened; the GitHub README does not describe metadata columns).
- **Matched data**: H&E of the same TMAs (deposited, registered single-sample TIFFs); Visium HD on 4 TMA5 samples (1 unaffected, 3 fibrotic). No matched scRNA-seq from the same cores (panel was designed from the group's earlier scRNA-seq).
- **Annotation scheme**: 47 cell types (4 endothelial, 12 epithelial, 22 immune, 9 mesenchymal). 12 cell-based niches C1-C12 (Seurat v5 BuildNicheAssay, k-means on cell-type composition of 25 nearest neighbours) and 12 transcript-based niches T1-T12 (GraphSAGE embeddings, Gaussian mixture k=12, hexbin width 5). 27 pathologist-annotated histological features, 712 annotations after filtering: normal alveoli, minimally remodeled alveoli, hyperplastic AECs, emphysema, remodeled epithelium, advanced remodeling, epithelial detachment, remnant alveoli, small airway, large airway, microscopic honeycombing, goblet cell metaplasia, artery, muscularized artery, venule, granuloma, mixed inflammation, TLS, interlobular septum, airway smooth muscle, fibroblastic focus, fibrosis, severe fibrosis, multinucleated cell, giant cell.
- **Niches named in the text**: C1 and T7 airway; T2 and C9 lymphoid; T4 and C8 healthy alveolar; C7 immune; T6, T9, C4 fibrotic; T3, C2 (and C2/C5 in Methods) transitional epithelium; C3 "KRT5-/KRT17+ fibrotic niche"; C11 airspace macrophage accumulation; C10 and C12 endothelial; T8 with C11 marks multinucleated cells. **Not described individually in the text**: C6, T1, T5, T10, T11, T12 (only in Supplementary Table 9 and Supplementary Figs 14-16).
- **HIGHLIGHTED niche-dependent findings (main text and main figures)**:
  - (KRT5-/KRT17+ aberrant basaloid cells; epithelial-detachment niches T3 and C3, which hold 96% and 64% of these cells; detachment-associated genes COL1A1, MMP7, SOX4, SOX9; often squamous morphology).
  - (Activated fibrotic fibroblasts; C3 niche, subepithelial beneath metaplastic epithelium, fibroblastic foci; CTHRC1, FAP, POSTN). Proximity of KRT5-/KRT17+ cells and activated fibroblasts is mutually strongest inside C3 (Fig. 4i).
  - (Transitional AT2 cells and respiratory airway secretory cells, RASC; T3 niche, often next to architecturally normal alveoli adjacent to active fibrotic fronts; SCGB3A2, SFTPC co-expression). Interpreted as subpathologic remodeling.
  - (Activated fibrotic fibroblasts; T6 around remodeled epithelium) versus (lower activation; T9, broader "end-stage fibrosis").
  - (FABP4+ alveolar macrophages then SPP1+ macrophages; C11 airspace macrophage accumulation niche, present in all disease samples regardless of diagnosis; FABP4, SPP1). FABP4+ rise in less affected tissue and decline with pathology; SPP1 expression correlates with pathology score.
  - (Lymphocytes; T2 / C9 lymphoid niches containing granulomas and TLS; more prevalent in more remodeled samples).
  - (KRT5-/KRT17+ cells are more often adjacent to alveolar-type than airway-type epithelium), stated as contrasting with one earlier report.
  - (COL15A1+ systemic venous endothelial cells; advanced remodeling) and loss of capillary endothelium in PF.
  - (PI16+/MFAP5+ adventitial fibroblasts; perivascular) and (WNT5A+ myofibroblasts; alveolar ducts and airway lamina propria / adventitia interface).
  - (SCGB3A2+ epithelium; restricted to terminal airways in controls, widespread in remodeled PF regions).
  - Airspace pseudotime on 1,747 segmented alveolar lumens ordered by T4 proportion: early loss of capillary and AT1 cells, transient rise in proliferating AT2 ("hyperplastic AECs"), then transitional and airway-like epithelium, activated fibroblasts appearing at the shift to airway-like epithelium, FABP4+ then SPP1+ macrophages late. Late-remodeling associations are 37.8% myeloid.
  - Less affected PF tissue already resembles more affected tissue in niche composition (molecular change precedes architectural change).
- **ONLY in supplementary tables or briefly mentioned** (good hunting ground for "found but not highlighted"):
  - Supp Table 9 and Supp Figs 14-16: composition and gene signatures for all 24 niches, including the six never discussed.
  - Supp Table 3 and 11: cell-cell proximity statistics for cell-type pairs, per niche for KRT5-/KRT17+ cells and activated fibroblasts.
  - Supp Tables 4-8, Supplementary Note, Supp Figs 5-9: associations of cell types and genes with the 27 histopathology features and with percent pathology (exact table-by-table contents inferred from how the text cites them).
  - Supplementary Data file: per-cell-type gene-expression slope against percent pathology.
  - Supp Table 12: DEGs in KRT5-/KRT17+ cells grouped by GO / PANTHER.
  - Supp Table 13: lumens classified as alveolar. Supp Tables 14-17: GAM results for genes, cell types and niches across pseudotime. Supp Table 18: spectral-cluster assignment (homeostasis, early, intermediate, late). Supp Table 19: pseudobulk expression per cell type across airspaces.
  - Supp Table 10: gene lists for the Visium HD composite scores.
- **Caveats**:
  - **Counts are nucleus-only**: analysis restricted to transcripts overlapping nuclear boundaries (about 41% of transcripts). Cell boundaries were approximated by 15 um nuclear expansion on TMA1-4; TMA5 used a cell-boundary stain and has a different output format.
  - **Gene-label correction**: pre-publication versions of the data had 35 gene labels wrong because of a codeword decoding error (for example MRC1 was labelled ACTA2 and ACTA2 was labelled COL1A2). The GEO README lists every swap. Use only the corrected upload (RDS named "CORRECTED ... 082024"); anything downloaded before August 2024 is wrong for those genes.
  - GEO updates: sample files renamed 2025-05-08 (TILD117MA to TILD117MA1 / MA2); processed data updated 2025-06-06; files `remove_nuclei_VUILD105MA1.csv.gz` and `remove_coordinates_VUILD105MA1.csv.gz` added 2025-06-20 (purpose unverified, apply them). Three samples (VUILD104 / VUILD105 / VUILD48) were run as one merged Xenium output.
  - 343-gene panel chosen from prior scRNA-seq; transcript spill-over between neighbouring cells is acknowledged as non-random.
  - Epithelial detachment was not annotated comprehensively; authors cannot exclude that detachment is partly ex vivo artefact.
  - Mostly end-stage explants and organ donors, mostly European ancestry.

## 2. Mayr et al. 2024: IPF niches (Visium + Xenium)

- **Citation**: Mayr CH et al. "Spatial transcriptomic characterization of pathologic niches in IPF." Sci Adv 2024. DOI 10.1126/sciadv.adl5473. PMID 39121212, PMC11313858.
- **Platform**: Visium FFPE and CytAssist (11 sections, 3 IPF + 4 control, 57,787 spots) for niche discovery; Xenium predesigned human lung panel v1.1, 289 genes, on adjacent sections of 2 IPF + 2 control and on 3 additional IPF; Lunaphore COMET protein.
- **Cells (Xenium)**: not stated.
- **Data**: Visium count tables Zenodo 10.5281/zenodo.10012934; integrated PF-ILD scRNA-seq atlas Zenodo 10.5281/zenodo.10015169; code github.com/christophhmayr/2023_Mayr. **Xenium and COMET deposit: not stated in the data-availability text.** Open.
- **Labels**: Visium spot niches; Xenium labels unverified.
- **Highlighted**: (CTHRC1+ ASPN+ myofibroblasts + KRT5-/KRT17+ MMP7+ aberrant basaloid cells + SCGB3A2+ terminal-bronchiole secretory cells + IL1B+ macrophages; "fibrotic niche", preferentially around airways; highest senescence score CDKN1A, CDKN2B, SERPINE1). (SPP1+ / CHI3L1+ CHIT1+ macrophages; "airway macrophage niche" in the lumen of distal airways). (B, plasma, T, dendritic cells; "immune niche" lymphoid foci surrounded by PLVAP+ COL15A1+ ectopic bronchial vessels; CXCL12-CXCR4, CCL17, CCL5).
- **Supplementary only**: ligand-receptor details (BMP5 to ACVR1/BMPR2, SPP1 to ITGAV/ITGB6, WNT7B to FZD6/LRP6, TNC and integrins in aberrant basaloid cells), niche frequencies.
- **Caveats**: niches were defined on 50 um Visium spots by deconvolution; Xenium was validation. End-stage IPF only. The fibrotic niche is placed around airways here, whereas Vannan places KRT5-/KRT17+ cells mostly next to alveolar-type epithelium, so the two papers partly disagree.

## 3. Blumhagen et al. 2026: IPF and the MUC5B variant (CosMx)

- **Citation**: Blumhagen RZ et al. "Ectopic expression of MUC5B in the respiratory bronchiole initiates endoplasmic reticulum stress in the IPF lung." Am J Respir Cell Mol Biol 2026. DOI 10.1165/rcmb.2025-0261OC. PMID 41091081, PMC12834077.
- **Platform**: CosMx Human Universal Cell Characterization 1000-plex + 24 custom (paper text says 984 genes).
- **Samples**: 43 FOVs from 2 TMAs; 15 IPF, controls 10 (GEO) or 13 (abstract). Cells: unverified. 19 cell types.
- **Data**: GEO **GSE282639** (`RAW.tar` 381 MB, `logCPM_normalized_expression.csv.gz`). Open. Code on request.
- **Highlighted**: (AT2 cells; controls carrying the MUC5B risk variant; ectopic MUC5B). (Aberrant basaloid cells; increased proportion in IPF with the risk variant). (MUC5B+ respiratory bronchiole epithelium; co-localised XBP1, SCGB3A1, SCGB1A1 and 10 other genes; ER stress).
- **Caveats**: FOV-based sampling, small area; labels deposited unverified.

## 4. Nathwani et al. 2026: interferon-activated myeloid states in less fibrotic IPF

- **Citation**: Nathwani R et al. Cell Rep 2026. DOI 10.1016/j.celrep.2026.117881. PMID 42627972.
- **Platform**: "subcellular-resolution tissue spatial transcriptomics"; **exact platform unverified** (GEO lists a sequencer platform ID and two "Run*_CR.tar.gz" files).
- **Data**: GEO **GSE292589** (4 samples, 371 MB). Open.
- **Highlighted (abstract only)**: (FABP4-high alveolar macrophages, classical and non-classical monocytes, interstitial macrophages with a type I interferon programme; architecturally better-preserved, less fibrotic lung tissue). A separate fibrotic-remodeling myeloid programme marks fibrotic tissue.
- **Use**: independent support for the Vannan FABP4+ versus SPP1+ macrophage ordering.

## 5. Zhang et al. 2026: COPD cellular communities (Xenium)

- **Citation**: Zhang et al. "Aberrant cellular communities underlying disease heterogeneity in chronic obstructive pulmonary disease." Nat Genet 2026. DOI 10.1038/s41588-025-02480-z. PMID 41578022, PMC12900648.
- **Platform**: Xenium custom 480-gene panel (hLung_480g).
- **Cells / samples**: 706,966 high-confidence cells (+101,907 QC-passed without confident labels); 99 cores on 4 TMAs from 38 participants (3 never-smokers, 3 former smokers, 6 GOLD I/II, 8 GOLD III, 18 GOLD IV). Matched snRNA-seq: 141 participants, 1,516,727 nuclei (GSE310058).
- **Data**: GEO **GSE313006** (4 TMA samples, `RAW.tar` 65 GB), SuperSeries GSE313090; SRA PRJNA1301244. **Linked metadata under controlled access via BioLINCC** (LTRC materials). A correction notice added the BioLINCC access information.
- **Niches**: 9, defined by k-nearest-neighbour cell composition: airway, large artery, low-immune parenchyma 1 and 2, alveolar macrophage, inflamed, remodeling, CHIT1/CD4/CD8, B cell.
- **Highlighted**: (inflamed gCap / aerocyte / AT2 / AT1 / secretory states; "inflamed" niche, adjacent to macrophage-rich niches; IL6, CSF3, CXCL10, CCL2, ADAMTS4). (Inflamed macrophages; alveolar-macrophage niche; IL1B, IL1A, CXCL5). (CTHRC1+ fibroblasts adjacent to aberrant basaloid cells; "remodeling" niche in parenchyma; KRT17, MMP7, GDF15, CDKN1A; FGF7, TGFB1). (CHIT1+ interstitial macrophages with T cells; CHIT1/CD4/CD8 niche neighbouring the remodeling niche).
- **Supplementary only**: ligand-receptor tables (Supp Table 11), panel (Supp Table 7).
- **Caveats**: aberrant basaloid cells found in COPD parenchyma, a useful cross-disease control for the lung fibrosis states. Deposited niche labels unverified.

## 6. Markov et al. 2025 (preprint): SSc-ILD macrophages (Xenium)

- **Citation**: Markov NS et al. bioRxiv 2025. DOI 10.1101/2025.08.07.669006. PMID 40832362, PMC12363918.
- **Platform**: Xenium human lung panel with 94 add-on genes. 6 donor + 5 SSc explant lungs. Cells unverified.
- **Data**: GEO **GSE303048** (22 samples, 120 GB; counts tables and Xenium Explorer bundles). Open. Browser at sqlifts.fsm.northwestern.edu/public/Markov_2025_SSc/.
- **Highlighted**: (interstitial macrophages; expanded and "spilling into the alveolar space" in SSc-ILD explants).
- **Caveats**: first run aborted and slides sat on the instrument about 48 h before a repeat run; GEO contains both runs (":1" suffix = aborted run). Preprint.

## 7. Severe COVID-19 lung CosMx (no paper found)

- **GEO GSE327879** (public 2026-09-21). CosMx 1000-plex, lungs from 6 patients on a COVID-19 slide and a control slide. 210 MB.
- GEO summary states: distinct niches by histopathological state; fibrotic niches enriched in CHI3L1/MMP9-high macrophages (remaining text truncated in what I read). Paper: none linked. Labels: unverified.

## 8. Human mycobacterial lung granuloma CosMx (no paper found)

- **GEO GSE276083** (public 2025-08-29). CosMx 1000-plex; 7 FFPE samples (3 M. tuberculosis, 4 non-tuberculous mycobacteria), mean 30.9 FOVs and 4.6 mm2 per sample. Matched bulk RNA-seq GSE276060.
- Files: raw counts CSV, normalized matrix, spatial coordinates CSV, **annotations CSV** (17 MB, content unverified). Open. No linked publication, so no reported niche findings.
- Only human TB granuloma single-cell-resolution RNA dataset I could find.

## 9. Mohapatra et al. 2026 (preprint): Mtb-infected mouse lung (Xenium)

- **Citation**: bioRxiv 2026, DOI 10.64898/2026.06.25.734601. PMID 42427735, PMC13345106.
- **Platform**: Xenium, 429 genes (Mouse Tissue Atlassing panel + 50 custom). 2 mice at day 27, 3 sections each. Cells unverified.
- **Data**: GEO **GSE336209** (two Seurat RDS objects including macrophage subclusters; `RAW.tar` 51 GB). Open.
- **Highlighted**: (monocyte-derived macrophage subclusters Mac2 and Mac3; immune foci in the alveolar interstitium; Etv6, Nfe2l2, Cers6, Creb5) versus (Mac1; Fli1, Mef2c).
- **Caveats**: preprint, 2 mice.

## 10. Brauer et al. 2026: cryptococcal lung granuloma (mouse, Xenium 5K)

- **Citation**: Nat Commun 2026. DOI 10.1038/s41467-026-73516-z. PMID 42209491, PMC13392052.
- **Platform**: Xenium Prime 5K Mouse Pan Tissue + 47 custom genes. Time points 30, 60, 90 days plus controls. Cells unverified.
- **Data**: GEO **GSE328931** (11 samples, 100 GB), GSE328948. Open.
- **Highlighted (abstract only)**: (macrophage subtypes; granuloma boundary; infection-control genes and sphingolipid-pathway genes). Macrophage activation falls as the granuloma matures.

---

# GUT

## 11. Cadinu et al. 2024: MERFISH mouse colitis

- **Citation**: Cadinu P, Sivanathan KN, ... Moffitt JR. "Charting the cellular biogeography in colitis reveals fibroblast trajectories and coordinated spatial remodeling." Cell 2024;187(8):2010-2028. DOI 10.1016/j.cell.2024.03.013. PMID 38569542, PMC11017707.
- **Platform**: MERFISH, 940 genes. **Cells**: 1,348,582. **Samples**: 15 mice, 52 cross-sections; DSS day 0, 3, 9, 21, and day 35 (recovery).
- **Data**: Dryad **10.5061/dryad.rjdfn2zh3** (108.7 GB): `adata.h5ad` (18 GB), `adata_day35.h5ad`, `cell_properties.csv`, `X.csv`, `X_raw.csv`, about 90 per-slice transcript CSVs. Code Zenodo 10.5281/zenodo.10684677. Also the R package MerfishData (`MouseColonIbdCadinu2024()`). Bulk RNA-seq GSE229027. Open (licence not shown on the page I read).
- **Labels deposited: yes, the best in this catalog.** Per cell: x, y, Mouse_ID, Slice_ID, FOV, Sample_type, `Tier1` (8 classes), `Tier2`, `Tier3` (72 final clusters), and **`Leiden_neigh` (25 tissue neighbourhoods)**. Day-35 file lacks Tier2.
- **Matched data**: H&E and immunofluorescence shown in figures; no scRNA-seq from the same mice (published scRNA-seq label maps are included in the Dryad record).
- **Neighbourhoods**: MU1-MU11 mucosa, LUM lumen, SM1-SM3 submucosa, ME1-ME4 muscularis, FOL1-FOL3 follicles, MES1-MES3 mesentery.
- **Highlighted**:
  - (IAF1; MU4 at day 3; immediate-early genes Egr1, Fos, Nr4a1).
  - (IAF2; MU4, MU7, MU8, crypt base, days 3-9; Igfbp5, Grem1, Col18a1, low Il11).
  - (IAF3; MU7, MU8 at day 9; Col18a1, Mmp2).
  - (IAF4; MU8, luminal surface over ulcers, day 9; Il11, Il1b, Il1rl1, Mmp3, Mmp10, Mmp13, Plau).
  - (Fibro 4, IAF-like; submucosa SM2/SM3, days 9-35; Il1b, Il11, Csf3, Cxcl5, Mmp3).
  - (Inflammation-associated epithelium IAE1; MU4; Atf3, Hbegf), (IAE2; MU6; Isg15, Ifit1, Nos2, Cxcl1), (IAE3; MU7; Myc, proliferative), (Arg1+ repair epithelium; MU10 at day 21; Arg1, Krt1), (Clu+ epithelium; MU9 at day 21).
  - (Cxcl10+ macrophages; MU8), (Neutrophil 1 to Neutrophil 2; MU7/MU8 to lumen; Osm), (venous endothelium; MU8; Selp, Cxcl10 up, Cldn5 down).
- **Supplementary only**: Table S3 neighbourhood compositions; Table S4 receptor-ligand interactions; Fibro 1 extension into muscularis (ME3); emergence of inflammation-associated smooth muscle and Ccl21a+ lymphatics.
- **Caveats**: acute DSS model; segmentation imperfect (Baysor); Swiss-roll sections are lower quality; `Leiden_neigh` value "others" marks unexplored neighbourhoods.

## 12. Garrido-Trigo et al. 2023: CosMx IBD colon

- **Citation**: Garrido-Trigo A et al. "Macrophage and neutrophil heterogeneity at single-cell spatial resolution in human inflammatory bowel disease." Nat Commun 2023. DOI 10.1038/s41467-023-40156-6. PMID 37495570, PMC10372067.
- **Platform**: CosMx 1000-plex + 20 custom. **Samples**: 9 FFPE (3 control, 3 CD, 3 UC), 171 FOVs. **Cells**: about 46,160 per sample after QC (total not stated).
- **Data**: GEO **GSE234713** (`RAW.tar` 28 GB, `CosMx_annotation.csv.gz`, normalized matrix). Matched scRNA-seq GSE214695; bulk GSE235236. Code github.com/HelenaLC/CosMx-SMI-IBD. Open.
- **Labels**: cell-type annotation CSV; neighbourhood labels unverified.
- **Highlighted**: (M1 macrophages ACOD1+ / CXCL5+; surface ulcers). (Neutrophil subsets N1-N3; crypt abscesses and ulcers; N2 CCL3, LGALS3, CXCR4; N3 interferon response GBP1, IRF1, FCGR1A). (Inflammation-dependent alternative "IDA" macrophages; NRG1-high in apical subepithelial mucosa, NRG1-low in Crohn's granulomas and submucosa; NRG1, AREG, HBEGF). (Inflammatory fibroblasts; co-localised with IDA macrophages, including in granulomas; CSF2, CSF3, PTGS2, CHI3L1). (S2b SOX6+ fibroblasts; apical healthy mucosa; NRG1). (M2 macrophages CD209+, FOLR2+; below apical epithelium in health).
- **Supplementary only**: de novo neighbourhood of N3 neutrophils + M1 macrophages + inflammatory fibroblasts + inflammatory monocytes (Supp Fig 1d); distances to mucosal surface per myeloid subset (Supp Table 3); granuloma lymphoid composition (Supp Figs 9-10).
- **Caveats**: 9 patients; granulomas from one CD patient; neutrophil subsets hard to resolve with 1000 genes.

## 13. Mennillo et al. 2026: FFPE biopsies in UC (Xenium, with CosMx and MERSCOPE comparison)

- **Citation**: Mennillo E et al. "Single-cell spatial transcriptomics of formalin-fixed, paraffin-embedded biopsies reveals colitis-associated cell networks." J Clin Invest 2026. DOI 10.1172/JCI202488. PMID 42262875 (preprint PMID 39605355), PMC13367960.
- **Platform**: Xenium custom 290-plex, custom 480-plex and 5K (4,737 genes); CosMx 1000 (reanalysis of the group's earlier TMA); MERSCOPE 280 genes failed (0.17% of cells passed QC).
- **Cells / samples**: 313,940 cells in Xenium dataset 1; dataset 3 = 16 healthy controls, 9 vedolizumab responders, 8 non-responders (pre-treatment); archived biopsies 1-11 years old on TMAs.
- **Data**: GEO **GSE282123** (Xenium, 7 slides, 57 GB), GSE282124 (MERSCOPE); **raw and annotated AnnData on figshare** 10.6084/m9.figshare.27327813 and 10.6084/m9.figshare.31914375 (Xenium), 10.6084/m9.figshare.27327861 (CosMx reanalysis). Earlier CosMx: GSE250498 (Nat Commun 2024, PMID 38374043) and dbGaP phs003502. Code github.com/UCSF-DSCOLAB/spatial_transcriptomics_colitis_analysis_2024. Open (dbGaP part controlled).
- **Highlighted**: (S1 fibroblasts; crypt base; CCL8, ADAMDEC1, APOE). (S2 fibroblasts; lining the crypt; F3, SOX6, PDGFRA, WNT5A, POSTN). (S3; submucosa; OGN, C7, CCDC80). (S4; lymphoid aggregates with B cells; C3, TNFSF13B, PTGDS). (Inflammation-associated fibroblasts; UC-specific hub with monocytes and neutrophils; IL1R1, TIMP1, CD44, IL13RA2, MMP1, MMP3, OSMR). Non-responders to vedolizumab show either the IAF-monocyte-neutrophil neighbourhood or a lymphoid-tissue neighbourhood; responders show an epithelial neighbourhood (AGR2, PIGR, SPINK4). 8 CellCharter neighbourhoods.
- **Supplementary only**: fibroblast spatial maps (Supp Fig 4B), CellCharter details (Supp Fig 10), block-age effects.
- **Caveats**: small biopsies, monocyte / neutrophil annotation overlap; IAF hub absent in checkpoint-inhibitor colitis.

## 14. Li et al. 2026: IBD spatial atlas, CosMx versus Xenium

- **Citation**: Li et al. "Spatial transcriptomics atlas of inflammatory bowel disease to guide implementation in research consortiums and clinical trials." Nat Commun 2026. DOI 10.1038/s41467-026-72482-w. PMID 42049732, PMC13328602.
- **Platform**: CosMx multi-tissue (950 genes) and 6K; Xenium multi-tissue 377, colon 322, 5K; CosMx RNA + 64-plex protein; CellScape protein.
- **Cells**: over 3 million in total (CosMx multi-tissue 324,449; Xenium multi-tissue 369,331; CosMx 6K 89,058; Xenium 5K 75,389). Over 100 sections; ileum and rectum, CD, UC, controls, inflamed and non-inflamed.
- **Data**: GEO **GSE312415** (CosMx, 60 samples) and **GSE312420** (Xenium, 32 samples); figshare 10.6084/m9.figshare.31595527 (CosMx Seurat object + CellScape). Crohn's & Colitis Foundation subset by application (IBD Plexus). Mostly open.
- **Highlighted**: (FOXP3+ Tregs; close to monocytes, macrophages and mast cells in inflamed ileal CD only; IL-6 / OX40 / IL-1 / OSM pathways). (PGK1-high Tregs; inflamed UC). (FOXP3 / TGFB1 / RORC Tregs; next to TNFRSF4+ macrophages in ileal CD). (Neutrophils; surface epithelial inflammatory niche in UC; IL1A-IL1R1 from fibroblasts, IL1B-IL1R2 from SPP1+ macrophages, CSF3).
- **Caveats**: Treg annotation confidence was low on both platforms; a benchmarking paper first. Same tissue on two platforms makes it useful for testing robustness of a niche-state call.

## 15. Pokatayev et al. 2026: GLIS3-dependent fibroblast circuit (Xenium, human and mouse)

- **Citation**: Pokatayev V et al. "Bidirectional CRISPR screens decode a GLIS3-dependent fibrotic cell circuit." Nature 2026. DOI 10.1038/s41586-025-09907-x. PMID 41501466, PMC12820784.
- **Platform**: Xenium custom 480-plex (human and mouse panels).
- **Cells / samples**: human 4,477,548 cells from 16 patients (4 non-IBD, 6 CD, 6 UC; colon and ileum); mouse 2,792,913 cells from 12 colons (water or chronic DSS, Glis3 knockout or control).
- **Data**: AnnData for Xenium on Broad Single Cell Portal **SCP2927** (human) and **SCP3384** (mouse); code Zenodo 10.5281/zenodo.17518435. Open (portal sign-in may be needed; unverified).
- **Niches**: numbered niches computed over 3,382,726 microenvironments x 56 cell types; labels deposited unverified.
- **Highlighted**: (inflammation-associated fibroblasts; niches N1 and N14 = mucosa with active or chronic colitis; IL11, CHI3L1, PRRX1, CD82, CXCL5, CXCL8). (FCN1+ IL1B+ activated macrophages; same N1 / N14 niches; IL1B, TNF, OSM, NLRP3). (IAF IL11 expression rises with proximity to activated macrophages in CD and UC, not in non-IBD). Mouse: fewer IAFs and co-localised activated macrophages in Glis3-deficient colons after chronic DSS.
- **Supplementary / extended data only**: niche-by-cell-type enrichment heatmaps (Extended Data Fig 2d, j), macrophage marker and pathway analysis.
- **Caveats**: largest IBD single-cell-resolution dataset here; 480 genes. Directly comparable with Cadinu (mouse IAF4 Il11+ at the ulcer surface).

## 16. Bauer-Rowe et al. 2025: Crohn's strictures and creeping fat (Xenium)

- **Citation**: Bauer-Rowe KE et al. "Creeping fat-derived mechanosensitive fibroblasts drive intestinal fibrosis in Crohn's disease strictures." Cell 2025. DOI 10.1016/j.cell.2025.08.029. PMID 40967215, PMC12453597.
- **Platform**: Xenium, 470 custom probes (GEO). 5 paediatric strictures + 3 paired uninvolved bowel, each with mesenteric adipose. Cells: not stated.
- **Data**: GEO **GSE296331** (Xenium, 67 GB); scRNA-seq GSE275144 (human), GSE275145 (mouse); Visium GSE275148. Code github.com/kewinds/CrohnsStrictureAtlas. Open.
- **Highlighted**: (CTHRC1+ fibroblasts; creeping-fat to bowel-wall interface and creeping fat; CTHRC1, POSTN, CCN1; YAP/TAZ signature). Neighbourhood of CTHRC1+ fibroblasts differs by compartment: perivascular with macrophages, plasma cells, pericytes, GREM1+ and THBS1+ fibroblasts at the interface; macrophages and neutrophils with PI16+ and CD74+ fibroblasts in creeping fat; GREM1+, MMP3+, PI16+ fibroblasts in bowel wall. YAP targets highest in distal creeping fat.
- **Caveats**: authors note low probe number and segmentation errors raised the share of unmapped cells. Full-thickness tissue (rare for IBD spatial data).

## 17. Pang et al. 2026: epithelial death signalling in IBD (Xenium)

- **Citation**: Pang et al. "A necroptotic-to-apoptotic signaling axis underlies inflammatory bowel disease." Science 2026. DOI 10.1126/science.aeh7112. PMID 42658927.
- **Platform**: Xenium, 475 genes; 51 intestinal biopsies across inflammation grades, sites, IBD subtypes and treatments. Cells unverified.
- **Data**: GEO **GSE330953** (87 GB). Open.
- **Highlighted (abstract only)**: (epithelial cells; nascent inflammation; "M1-macrophage-like" transcriptional state with necroptotic signalling, then iNOS-assisted apoptosis of absorptive cells and PUMA-mediated stem-cell death). Present in remission and predicts relapse.
- **Caveats**: full text not read; niche definitions unverified.

## 18. Olivas et al. 2025 (preprint): colectomy specimens and pouch failure (CosMx)

- **Citation**: bioRxiv 2025, DOI 10.1101/2025.01.27.635092. PMID 39974918, PMC11838289.
- **Platform**: CosMx 1K (974 genes) + 20 custom; 4 pouch-failure and 4 non-failure colectomy specimens. Cells unverified.
- **Data**: GEO **GSE283625** (`counts.csv.gz`, `metadata.csv.gz`, raw 30 GB). Open.
- **Highlighted**: immune infiltration of T and myeloid cells in specimens from later pouch failure (abstract truncated where I read it). Deep chronic inflammation and deep ulcers are the histological risk features.

---

# LIVER

## 19. Boesch et al. 2026: macrophages across MASLD to MASH (CosMx)

- **Citation**: Boesch M et al. "Integrated multi-omics identifies distinct macrophage alterations during progression of metabolic dysfunction-associated steatohepatitis." Nat Genet 2026. DOI 10.1038/s41588-026-02600-3. PMID 42151416, PMC13263141.
- **Platform**: CosMx 1000-plex (single-cell); GeoMx whole transcriptome (regions, not single-cell); COMET and MILAN protein.
- **Cells / samples**: 552,676 hepatic cells; 10 samples (1 normal, 2 MASL, 1 F1, 4 F3, 1 F4, 2 end-stage explants per GEO).
- **Data**: GEO **GSE312698** (6.1 GB) and Zenodo 10.5281/zenodo.18153344; snRNA-seq at EGA EGAS50000000768 (**controlled**); COMET at KU Leuven RDR 10.48804/ERGUWX; MILAN figshare 10.6084/m9.figshare.31986669.
- **Highlighted**: (GPNMB+ lipid-associated macrophages; steatohepatitis parenchyma, lipogranulomas, and portal tracts; GPNMB, LPL, FABP5, SPP1, ACP5, MSR1; HLA-DRA high in portal tracts). (Kupffer cells MARCO+ CD5L+ TIMD4+; low-steatosis parenchyma; progressively lost). (Portal-tract macrophages; monocyte-like; CCL19, IL7R, CCL5, lacking CD163). (IL32+ hepatocytes; portal / periportal zones early, and near ballooned AKR1B10+ hepatocytes; support GPNMB+ macrophages).
- **Supplementary only**: GeoMx DE tables for steatohepatitis versus portal tract (Supp Tables 9-10); interaction networks (Supp Tables 5-8); GPNMB+ MASH versus non-MASH DE (Supp Table 11).
- **Caveats**: controls are histologically normal patients, not healthy donors; fibrotic-septum niche not defined explicitly.

## 20. Yakubovsky et al. 2026: healthy human liver from live donors

- **Citation**: Yakubovsky O et al. "A spatial atlas of the healthy human liver from live donors." Nature 2026. DOI 10.1038/s41586-026-10377-y. PMID 41986723, PMC13216088.
- **Platform**: Visium (44,243 spots); **Visium HD with StarDist nuclear segmentation** (75,949 cells from 2 donors, about 630 UMIs per cell); MERFISH 500-gene panel (cell count not stated); PhenoCycler 48 proteins; snRNA-seq (>67,000 nuclei, 4 donors).
- **Samples**: 16 livers: 8 live healthy donors, 8 "adjacent normal" from patients with liver pathology.
- **Data**: Zenodo https://zenodo.org/records/17735506 (count tables, images, Loupe files), 17735558 (PhenoCycler), 17735587; web app shalevapps.weizmann.ac.il/liver_app/. Open.
- **Highlighted (zone-dependent states)**: (hepatocytes; pericentral; CYP2E1, CYP27A1, FASN, MLXIPL, PCK2, SLC2A2). (Hepatocytes; periportal; CRP, SAA1, PCK1, ALDOB, ASS1, Notch components). (Hepatocytes; mid-lobule; HSD17B13, C6, KLKB1, LIPC, HGD, SDC1). (Kupffer cells; pericentral in human, opposite to mouse; CD5L, CD163, C1QB). (LSEC; pericentral; WNT2). (Stromal cells; pericentral; RSPO3, GDF2, BMP10, TNC). Lipid-associated macrophages and T cells more periportal in human. Adjacent-normal tissue shows inflammatory shift (S100A8/9, SAA1/2, TIMP1 up; CYP2E1, ASS1 down).
- **Supplementary only**: zonation statistics for all genes (Supp Tables 2, 6), non-parenchymal zonation (Supp Table 8), ligand-receptor correlations (Supp Table 9), steatosis-gradient programmes (Supp Table 11).
- **Caveats**: Visium HD per-cell capture is low; only 5 non-steatotic donors for zonation. Healthy positive control for zonation as a continuous niche variable.

## 21. Guilliams et al. 2022: hepatic macrophage niches

- **Citation**: Guilliams M et al. "Spatial proteogenomics reveals distinct and evolutionarily conserved hepatic macrophage niches." Cell 2022. DOI 10.1016/j.cell.2021.12.018. PMID 35021063, PMC8809252.
- **Platform**: Molecular Cartography (Resolve), 100-plex RNA at single-cell resolution; Visium (incl. 100 oligo-antibodies); MICS protein; CITE-seq, snRNA-seq (mouse about 186 k, human about 168 k cells/nuclei).
- **Data**: GEO **GSE192742**; atlas at livercellatlas.org (URL unverified). Open. Molecular Cartography cell numbers and deposit format unverified.
- **Highlighted**: (Kupffer cells; sinusoids in contact with stellate cells; VSIG4, FOLR2, CD5L; identity depends on ALK1 on Kupffer cells and BMP9/10 from stellate cells). (Lipid-associated macrophages; around bile ducts in healthy liver, shifting to steatotic zones in obesity; GPNMB, SPP1, TREM2). (CD207+ macrophages; liver capsule and central vein). (cDC1 and cDC2; portal vein). (Mfap4+ Svep1+ fibroblasts; central vein; Clic5+ Reln+ fibroblasts; bile duct).
- **Caveats**: 100-gene panel; human steatosis cohort small. Confirms Boesch (GPNMB+ macrophages) from an independent cohort.

## 22. Fujiwara et al. 2026: MASLD fibre morphology (CosMx)

- **Citation**: Hepatology 2026. DOI 10.1097/HEP.0000000000001360. PMID 40262132, PMC12353172.
- **Platform**: CosMx 1000-plex; 4 MASLD biopsies, fibrosis stage F2. Cells unverified.
- **Data**: GEO **GSE292268** (1.7 GB). Open.
- **Finding**: reticular-fibre phenotype "FibroPC4" linked to an HCC-risk signature; CosMx used to describe cell-cell interactions around it (details in supplement, Figure S9). Weak for niche-state testing.

---

# KIDNEY

## 23. Abedini et al. 2024: human CKD atlas with CosMx

- **Citation**: Abedini A et al. "Single-cell multi-omic and spatial profiling of human kidneys implicates the fibrotic microenvironment in kidney disease progression." Nat Genet 2024. DOI 10.1038/s41588-024-01802-x. PMID 39048792, PMC11592391.
- **Platform**: CosMx 1000 + 50 custom on 2 samples (1 healthy, 1 diabetic kidney disease); Visium on 14 samples; sc/snRNA-seq and snATAC-seq (81 samples total).
- **Data**: GEO **GSE211785**. Processed objects only ("Raw data were not provided due to privacy concerns"). Includes `GSE211785_7_13_23_slide0_annotated_iPTsubclusters.h5ad.gz` (620 MB; from its name the CosMx object with injured-PT subclusters, content unverified) and Visium files. Browser susztaklab.com/hk_genemap/.
- **Niches**: 4 microenvironments (glomerular, immune, tubule, fibrotic) defined by NMF on Visium spots, not on CosMx.
- **Highlighted**: (injured proximal tubule, HAVCR1+; fibrotic microenvironment; HAVCR1, NFKBIZ, IL18, ITGA3, PDGFB). (iPT subtypes in CosMx: iPT_KRT7 has the most fibroblast and immune neighbours; iPT_SPP1 with SPP1, PDGFB; iPT_APOE fewer). (Myofibroblasts; high-ECM areas; COL1A1, SYNPO2). (Immune aggregates of B, T, plasma and dendritic cells; fibrotic microenvironment, TLS-like; CXCL12, CCL19, CCL21).
- **Caveats**: single-cell-resolution part is only 2 samples; VCAM1+ PT cells were mainly in healthy samples here, which differs from Reck (entry 27).

## 24. Lake et al. 2023: KPMP / HuBMAP healthy and injured kidney atlas

- **Citation**: Lake BB et al. "An atlas of healthy and injured cell states and niches in the human kidney." Nature 2023. DOI 10.1038/s41586-023-05769-3. PMID 37468583, PMC10356613.
- **Spatial platforms**: Slide-seq2 (10 um beads, near single-cell; 67 pucks from 6 people); Visium (23 sections, 22 people, spot-level); 3D label-free and multiplex fluorescence imaging (about 1.54 M cells, 14 classes, protein-level).
- **Data**: GEO SuperSeries **GSE183279** (snCv3, scCv3, SNARE2, Slide-seq, Visium processed data); CELLxGENE collection bcb61471-2a44-4d00-a0af-ff085512674c; KPMP atlas.kpmp.org/explorer and atlas.kpmp.org/repository. **Raw sequence data controlled** (dbGaP phs002249 appears in the paper; KPMP data use agreement).
- **Highlighted**: (adaptive / failed-repair PT; atrophic tubules next to fibrosis; VCAM1, DCDC2, HAVCR1, CDH6). (Adaptive TAL; TAL injury niche next to stroma, T cells and myeloid cells; PROM1, DCDC2, loss of EGF). (Degenerative states; SPP1, CST3, CLU, IGFBP7). (Adaptive stroma: myofibroblasts and adaptive fibroblasts; fibrotic regions near aTAL; POSTN, FAP, ACTA2, COL1A1). (CD3+ T cells; degenerative and fibrotic niches); (M2-like macrophages; adaptive epithelia).
- **KPMP newer spatial data**: I could not confirm an official public KPMP Xenium or CosMx RNA release. A Hugging Face dataset describes 49 KPMP Xenium H&E sections with *predicted* expression (gated; not measured counts). Treat KPMP Xenium/CosMx availability as **unverified**.
- **Caveats**: Slide-seq is bead-level, not segmented cells; different assays used different samples.

## 25. Polonsky et al. 2024: seqFISH mouse kidney injury

- **Citation**: Polonsky M et al. "Spatial transcriptomics defines injury specific microenvironments and cellular interactions in kidney regeneration and disease." Nat Commun 2024. DOI 10.1038/s41467-024-51186-z. PMID 39237549, PMC11377535.
- **Platform**: seqFISH, 1,300 genes. **Cells**: 220,753 after QC. **Samples**: 3 control + 3 ischemia-reperfusion mice, single time point day 28.
- **Data**: Dryad 10.5061/dryad.bnzs7h4hj and Zenodo https://zenodo.org/records/12709329; browser woldlab.caltech.edu/ci2-celltiles/Mouse-Kidney-Fibrosis/. Open. Label content unverified.
- **Niches**: 17 microenvironments (ME-0 to ME-16) from neighbour composition within 30 um, Leiden; ME-5, -9, -15, -16 injury-enriched.
- **Highlighted**: (injured PT, Vcam1+; ME-5; Clcf1). (Fibroblasts next to injured PT; ME-5; Crlf1, Npr3, Timp1; Clcf1 to Crlf1 is the one spatially restricted ligand-receptor pair). (Fibroblasts; ME-15; Actg2, Apoe, C1qa) with (M2-like macrophages Mrc1+, Cd163+, Arg1+; ME-5 and ME-15). (Medullary fibroblasts; ME-9; Igfbp5). (TLS-like aggregate of CD4 T cells, Tregs, dendritic cells, Ccr7+ Cd40+ macrophages; ME-16; fibroblasts with Iigp1, Bcl3, Casp4; no B cells).
- **Caveats**: nucleus-based segmentation with lower counts per cell; male mice; one time point.

## 26. Xuanyuan et al. 2025: Xenium time course of mouse kidney injury and repair

- **Citation**: Xuanyuan Q et al. "Multimodal spatial transcriptomic characterization of mouse kidney injury and repair." Nat Commun 2025. DOI 10.1038/s41467-025-62599-9. PMID 40813851, PMC12354736.
- **Platform**: Xenium custom 300 genes; Visium on adjacent sections. **Cells**: 1,374,915. **Samples**: 12 kidneys, bilateral IRI: sham, 4 h, 12 h, day 2, day 14, 6 weeks.
- **Data**: GEO **GSE269719** (Xenium, 70 GB), GSE269622 (Visium), SuperSeries GSE269884; processed AnnData figshare 10.6084/m9.figshare.28761695; browser humphreyslab.com/SingleCell/. Open.
- **Niches**: 9 cellular neighbourhoods (CN0 loop of Henle, CN1 glomerular, CN2 cortical PT, CN3 medullary PT, CN4 injured PT, CN5 collecting duct, CN6 distal tubule, CN7 fibro-inflammatory, CN8 uro-immune).
- **Highlighted**: (injured PT; CN4; Havcr1, Krt20, Plin2, Cdkn1a). (Failed-repair PT; CN7 fibro-inflammatory niche; Vcam1, Ccl2, Il34, Serpine1, Cd44, Klf5). (Fibroblasts; CN7; Col1a1, Mmp2, Fn1, Mgp; predicted upstream Runx2). (Macrophages; CN7; Ccl8, Mrc2, Itgb2 with Icam1 on Vcam1+ tubules).
- **Supplementary only**: cell-cycle and ECM scores, CCL2 / CSF / EGFR / IL-6 signalling (Supp Fig 11).
- **Caveats**: 300 genes, immune cells analysed as one broad cluster; ligand-receptor calls use imputed expression; text inconsistent on number of mice. Cross-species check against Abedini and Polonsky was done by the authors.

## 27. Reck et al. 2025: inflammatory proximal tubule in the human fibrotic niche (CosMx 1K and 6K)

- **Citation**: Reck M et al. "Multiomic analysis of human kidney disease identifies a tractable inflammatory and pro-fibrotic tubular cell phenotype." Nat Commun 2025. DOI 10.1038/s41467-025-59997-4. PMID 40399382, PMC12095627.
- **Platform**: CosMx 6,000-plex on nephrectomy tissue (5 ureteric obstruction + 2 control); CosMx 980-plex on 6 IgA nephropathy biopsies, 3 minimal change disease biopsies, 4 pyelonephritis nephrectomies (246,055 cells). Matched 10x Multiome (46,957 nuclei) from the same patients.
- **Data**: GEO **GSE282059** (6K: flat files incl. polygons, tx file 5.8 GB, **Seurat object 6.9 GB**), **GSE253439** (1K: Seurat object 2.4 GB), GSE254185 (multiome); Zenodo record 15124887; CELLxGENE for multiome. Open.
- **Highlighted**: (inflammatory PT cells VCAM1+ ICAM1+; fibrotic niche next to monocytes, dendritic cells and myofibroblasts; CCL2, CXCL1, TGM2, ICAM1, CDKN1A, HDAC9). (Injured PT VCAM1+ ICAM1-; scattered, not in the fibrotic niche; HAVCR1). (Myofibroblasts FAP+, PDGFRA+; adjacent to inflammatory tubules). (CD68+ macrophages; contacting ICAM1+ tubules; CCL2 / CCR2).
- **Supplementary only**: inflammatory thick-ascending-limb cells with a similar programme (Supp Figs S12, S17); senescence signatures.
- **Caveats**: 6K data are from one slide; mostly obstructive disease. One of very few 6K non-cancer disease datasets with a deposited annotated object.

## 28. Sultana et al. 2025: crescentic glomerulonephritis incl. lupus nephritis (Xenium)

- **Citation**: Sultana Z et al. "Spatiotemporal interaction of immune and renal cells controls glomerular crescent formation in autoimmune kidney disease." Nat Immunol 2025. DOI 10.1038/s41590-025-02291-8. PMID 41028563, PMC12571875.
- **Platform**: Xenium 480 genes. **Cells**: 3,218,210. **Samples**: 57 biopsies (32 ANCA, 19 lupus nephritis, 6 anti-GBM) + 6 control nephrectomies on 8 slides; one extra slide Xenium + PhenoCycler.
- **Data**: GEO **GSE294965** (`processed_data.h5ad` 3.9 GB; raw 176 GB); snRNA-seq GSE303481; code github.com/imsb-uke/xenium-cgn. Open. (GEO also links PMID 40393992, a second paper using these data on interferon-stimulated T cells near pDCs.)
- **Niches**: glomerular (NichePCA), periglomerular (100 um ring), tubulointerstitial.
- **Highlighted**: (parietal epithelial cells; glomerular crescents; early PDGF response with proliferation, CD44, NRG1, ADAMTS1; later TGF-beta response with COL4A1, NOX4). (Fibrotic mesangial cells; glomerulus; COL1A1, FN1). (Macrophages; inside glomeruli) versus (T cells; periglomerular): innate inside, adaptive outside.
- **Caveats**: crescent annotations were used but their deposit is not stated; cross-sectional "trajectory".

## 29. Danaher et al. 2024: childhood-onset lupus nephritis (CosMx)

- **Citation**: Danaher P et al. "Childhood-onset lupus nephritis is characterized by complex interactions between kidney stroma and infiltrating immune cells." Sci Transl Med 2024. DOI 10.1126/scitranslmed.adl1666. PMID 39602512, PMC11708815 (preprint PMID 38014158).
- **Platform**: CosMx 960 genes. **Cells**: 532,392. **Samples**: 8 patients (one with 3 serial biopsies) + 4 controls.
- **Data**: Zenodo **10.5281/zenodo.13964258**; code github.com/Nanostring-Biostats/childhood-onset-lupus-nephritis-analyses. Open. Label content unverified.
- **Niches**: inside glomeruli, bordering glomeruli, tubulointerstitium, immune hotspots (>=50 immune cells within 0.5 mm).
- **Highlighted**: (macrophages; inside glomeruli; FABP4, FABP5, CD36, MARCO, ITGAX, MMP19, lacking C1QA/B, MRC1, SELENOP). (Macrophages; tubulointerstitial immune hotspots; HLA class II, CXCL9, CCL5). (Activated ABC-like B cells with plasma cells; tubulointerstitial hotspots; persist after rituximab). (Glomerular endothelium; interferon genes MX1, OAS1, IFI27). (Mesangial cells; TAGLN, COL3A1, COL1A2). (Podocytes; LGALS1, ANXA2, VEGFA). Spatial modules via InSituCor (ISG module glomerular; fibrosis module tubulointerstitial).
- **Caveats**: panel lacks key kidney markers (NPHS1, NPHS2); one replicate per biopsy. The paper's design (same cell type, different expression by region) is exactly the niche-dependent-state question.

## 30. Baker et al. 2026: acute interstitial nephritis (Xenium Prime 5K)

- **Citation**: Baker et al. "Spatial analysis reveals cellular microenvironments and mechanisms of inflammation and injury in acute interstitial nephritis." Nat Commun 2026. DOI 10.1038/s41467-026-77210-y. PMID 42802277, PMC13616907.
- **Platform**: Xenium Prime 5K (5001 genes) + 100 custom; plus imaging mass cytometry. AIN, acute tubular injury and reference biopsies. Cells unverified.
- **Data**: GEO **GSE336890** (raw; `cells_stats` per-cell sample assignment); **annotated SpatialExperiment and Seurat objects with cell types and clinical metadata on Zenodo 10.5281/zenodo.19899468**; IMC at BioImage Archive S-BIAD3694. Open.
- **Highlighted**: (T cells; lymphoid aggregates; IFN-gamma-induced CXCL9-CXCR3 homotypic amplification). (VCAM1+ injured proximal tubule; complement C3 with nearby C3AR1+ immune cells). (NAMPT; strongest spatial correlate of VCAM1+ tubular microenvironments, in tubules and surrounding immune cells). Injury markers used: C3, VIM, STAT1, NAMPT, THY1, CD74.
- **Caveats**: several biopsies share a slide. Good 5K companion to the VCAM1+ PT niche seen in entries 23-27.

---

# SKIN

## 31. Jarnagin et al. 2026: early untreated systemic sclerosis skin (Xenium Prime 5K)

- **Citation**: Jarnagin HC et al. JCI Insight 2026. DOI 10.1172/jci.insight.198954. PMID 41411065, PMC12893110.
- **Platform**: Xenium Prime 5K; Visium; snMultiome (10 SSc + 4 healthy). **Cells**: 64,844 (Xenium). 10 SSc patients.
- **Data**: GEO **GSE312932** (Xenium, 31 GB), GSE312129 (multiome + Visium). Open.
- **Highlighted**: (fibroblast cluster 0 C3-high APOE-high and cluster 3 CCL19-high; perivascular niche; C3, APOE, CXCL12, CCL14, CCL19). (CD163+ MRC1+ C5AR1+ macrophages; next to THY1+ fibroblasts and PECAM1+ vessels; PDGF, TGF-beta to fibroblasts). PI3K/AKT/mTOR enrichment in papillary dermis, vasculature, appendages.
- **Supplementary only (33 tables)**: neighbourhood enrichment (Table 29), odds ratios for myeloid, endothelial and fibroblast subsets in the vascular niche and vascular DEGs (Tables 30-32), GO terms (Table 33).
- **Caveats**: small cell number; vascular niche was manually segmented; no healthy Xenium controls.

## 32. Steele et al. 2025: human skin fibroblast atlas

- **Citation**: Steele L et al. "A single-cell and spatial genomics atlas of human skin fibroblasts reveals shared disease-related fibroblast subtypes across tissues." Nat Immunol 2025. DOI 10.1038/s41590-025-02267-8. PMID 40993240, PMC12479362.
- **Platform**: scRNA-seq atlas (healthy + 23 skin diseases) with Visium; **Xenium 5K on 3 atopic dermatitis sections** (2 non-lesional, 1 lesional). Cells unverified.
- **Data location**: **unverified** (not extracted).
- **Highlighted (abstract)**: (F3 fibroblastic-reticular-cell-like fibroblasts; superficial perivascular immune niche; CCL19, CD74, HLA-DRA). (F6 inflammatory myofibroblasts; early wounds and scarring inflammatory disease; IL11, MMP1, CXCL8, IL7R; predicted to recruit neutrophils, monocytes, B cells).
- **Use**: naming reference for fibroblast states across tissues: CCL19+ CD74+ fibroblasts recur in entries 13, 31, 36; IL11+ inflammatory fibroblasts recur in entries 11 and 15.

## 33. Svraka et al. 2026: psoriasis (CosMx 6K)

- **Citation**: Int J Mol Sci 2026. DOI 10.3390/ijms27031297. PMID 41683722, PMC12898262.
- **Platform**: CosMx 6K + 20 custom; paired lesional and non-lesional TMA cores from 7 patients. Cells unverified.
- **Data**: GEO **GSE314158** (vendor flat files: exprMat, metadata, polygons, tx; about 1 GB). Open.
- **Finding**: (dermal fibroblasts; lesional psoriatic skin; NFKBIZ). Single-gene focus; useful mainly as 6K-plex inflammatory skin data.

---

# JOINT

## 34. Bolton et al. 2025: juvenile idiopathic arthritis synovium (Xenium)

- **Citation**: Bolton C et al. "Synovial tissue atlas in juvenile idiopathic arthritis reveals pathogenic niches associated with disease severity." Sci Transl Med 2025. DOI 10.1126/scitranslmed.adt6050. PMID 40601776, PMC7617933.
- **Platform**: Xenium Human Multi-Tissue and Cancer panel, 377 genes. **Cells**: 365,279 over 413 FOVs. **Samples**: 8 treatment-naive children. Matched scRNA-seq and Cell DIVE protein (21 markers, 7 samples).
- **Data**: GEO **GSE278969** (matrix.mtx, barcodes, genes, `meta.tsv.gz`; 2.5 GB raw), GSE278962, GSE278968. Open.
- **Niches (7)**: lining layer; myeloid-lymphoid; plasma-cell-rich; vascular / perivascular; sublining stromal; adipose-rich; fibrin-associated myeloid (from protein imaging).
- **Highlighted**: (SPP1+ macrophages over PRG4+ lining fibroblasts; lining layer niche; SPP1, with TREM2, CXCL10, C1Q genes linked to severe disease). (S100A8+ monocytes and neutrophils; fibrin-associated niche with CLU-high deposits; lining fibroblasts there upregulate FN1, CLU). (POSTN+ and CXCL12+ fibroblasts with mast cells; adipose-rich niche). (T cells, pDC; superficial sublining band).
- **Caveats**: no healthy age-matched tissue; knees only.

## 35. Inamo et al. 2026: JIA synovium (Xenium)

- **Citation**: Inamo J et al. JCI Insight 2026. DOI 10.1172/jci.insight.198074. PMID 41269758, PMC12890527.
- **Platform**: Xenium (panel size unverified; LYVE1 not on the panel). Cells unverified.
- **Data**: paper states dbGaP **phs004370** (**controlled**). GEO **GSE326837** (9 samples, 46 GB, public 2026-04-02) is linked to the same PMID, so raw Xenium output appears to be openly downloadable; reconcile before relying on it. Code github.com/juninamo/JIA_Xenium and github.com/juninamo/spatialCooccur.
- **Highlighted**: (endothelium with NOTCH3+ fibroblasts; perivascular; NOTCH signalling). (Inflammatory macrophages with CD8+ T cells; CXCL9 / CXCR3). (T peripheral helper cells and immunoregulatory dendritic cells; tertiary lymphoid structures; CXCL13 / CXCR5, CCL19). (NOTCH3+ and CXCL12+ sublining fibroblasts; enriched in JIA versus RA).

## 36. Siso et al. 2026: rheumatoid arthritis synovium (Xenium + CosMx)

- **Citation**: Siso S et al. "Spatial multiomics identifies rheumatoid arthritis synovial niches and de-novo laminar histological patterns of fibroblasts subtypes." Front Immunol 2026. DOI 10.3389/fimmu.2026.1883263. PMID 42964403, PMC13719634.
- **Platform**: Xenium Multi-Tissue + 40 custom (417 genes) and a 5K panel; CosMx 1K + 24 custom; Visium; LCM proteomics; multiplex IF. **Cells**: about 989,000 (Xenium). **Samples**: commercial FFPE blocks: 6 RA, 3 OA, 3 healthy.
- **Data**: GEO **GSE347958** (Xenium, 17 samples, 57 GB), GSE347797 (Visium). **CosMx deposit not stated.** Open.
- **Niches**: B-cell aggregate niche (CD20+ hotspots expanded in 15 um steps), vascular niche (pathologist-drawn vessels expanded in 15 um steps), stromal.
- **Highlighted**: (CD74+ fibroblasts; core of B-cell aggregates within about 30 um; expanded in RA 22% versus 3.4%). (Lining fibroblasts; PRG4, FN1, PDPN, MMP3). (NOTCH3+ fibroblasts; vascular niche with mural cells; increased in RA). (POSTN+ fibroblasts; along vessels and stromal bands with DKK3+ cells; increased in RA). (CXCL12+ fibroblasts; immune-rich layer; reduced in RA). (RSPO3+ fibroblasts; clustered directly beneath the lining in RA, scattered deeper in health). (CD34+ and DKK3+ fibroblasts; deep sublining).
- **Caveats**: no clinical metadata (commercial blocks); small n; some results "data not shown". Only adult RA single-cell-resolution RNA dataset I found with public data. Layered (laminar) fibroblast pattern is a clean depth-dependent positive control.

---

# HEART

## 37. Kuppe et al. 2022: human myocardial infarction (spot-level, listed for completeness)

- **Citation**: Kuppe C et al. "Spatial multi-omic map of human myocardial infarction." Nature 2022. DOI 10.1038/s41586-022-05060-x. PMID 35948637, PMC9364862.
- **Which part is single-cell resolution: none of the transcriptome-wide spatial data.** Spatial transcriptomics is 10x Visium (91,517 spots, about 4 nuclei per spot). Single-cell-resolution evidence is limited to smFISH / RNAscope for individual genes (NPPB, ANKRD1, POSTN, PECAM1). Single-cell data are snRNA-seq (191,795 nuclei) and snATAC-seq (about 46,000 nuclei).
- **Samples**: 31 samples from 23 people: controls, remote zone, border zone, ischaemic zone, fibrotic zone.
- **Data**: CELLxGENE collection 8191c283-0816-424b-9b61-c3e1d6258a77; Zenodo records 6578047 (processed), 6578553, 6578617, 6580069 (raw); HCA project e9f36305-d857-44a3-93f0-df4e6007dc97. Open.
- **Highlighted**: (cardiomyocyte state vCM3 "stressed"; injured border zone and ischaemic samples; NPPB, ANKRD1). (vCM2 "pre-stressed"; border-zone transition; MYH7). (vCM1; remote and control). (Fib2 myofibroblasts; ischaemic zone; POSTN, COL1A1, FN1, RUNX1) versus (Fib1; SCARA5; myogenic tissue). Myeloid findings not captured in the part I read.
- **Use**: out of scope as a test dataset; usable as literature support for border-zone states. I found **no public single-cell-resolution spatial RNA dataset of myocardial infarction** (GEO search for MI with Xenium, CosMx, MERFISH, Slide-seq, Stereo-seq, seqFISH or Visium HD returned nothing).

## 38. Neyazi et al. 2026: cardiac sarcoidosis (Xenium)

- **Citation**: Neyazi M et al. "Integrative Molecular Analyses of Inflammatory and Autoimmune Signals in Cardiac Sarcoidosis." Circulation 2026. DOI 10.1161/CIRCULATIONAHA.126.079304. PMID 42206386, PMC13286120.
- **Platform**: Xenium Human Multi-Tissue and Cancer panel + 100 custom genes. 8 control + 10 sarcoidosis samples (5 granulomatous, 5 fibrotic). Cells not stated. Matched snRNA-seq.
- **Data**: GEO **GSE319771** (Xenium, 18 samples, 75 GB), GSE319770 (snRNA-seq). Open. Control / DCM snRNA-seq at EGA EGAS00001006374 (access terms not stated).
- **Region annotation**: pathologists classified sections as preserved, granulomatous or fibrotic; deposit of region labels unverified.
- **Highlighted**: (GPNMB+ CHI3L1+ macrophages; granulomas and multinucleated giant cells; CHI3L1, TNFSF13B, CD38, SLAMF7, DCSTAMP). (Cardiomyocytes; granulomatous and fibrotic regions; inflammasome / pyroptosis genes NLRC4, NAIP, CASP4, CASP5, IL1RAP, STAT1). (Fibroblasts; granulomatous regions IL16; fibrotic regions CCL19 up >200-fold; POSTN+ FAP+ profibrotic subset expanded). (RORC+ CD4 T cells; granulomas). (B cells, clonally expanded; tertiary lymphoid structures in fibrotic regions).
- **Caveats**: variable immunosuppression. Best granuloma dataset here with a paper and open data; the GPNMB+ CHI3L1+ granuloma macrophage can be compared with entries 7, 8, 10, 19.

## 39. Tymm et al. 2026: checkpoint-inhibitor myocarditis (mouse, CosMx)

- **Citation**: Tymm et al. Sci Adv 2026. DOI 10.1126/sciadv.aed8359. PMID 42647623, PMC13510688.
- **Platform**: CosMx mouse panel (size unverified), CD45-based segmentation. 2 slides, several mice per slide.
- **Data**: GEO **GSE326904** (`SeuratHeartICICosMx.rds.gz` 4.7 GB). Open.
- **Highlighted (abstract)**: (PD-1+ CD8+ T cells with Ly6C+ monocytes; fibroblast-rich "tertiary T cell niches"; hubs of T-cell activation).

**Lead without a paper**: GSE315408, MERSCOPE 500 genes, endocardial fibroelastosis (2 EFE + 3 control sections), public 2026-08-29.

---

# LYMPHOID ORGANS

## 40. Russell et al. 2024: Slide-tags human tonsil

- **Citation**: Russell AJC et al. "Slide-tags enables single-nucleus barcoding for multimodal spatial genomics." Nature 2024;625. DOI 10.1038/s41586-023-06837-4. PMID 38093010, PMC10764288. A Publisher Correction exists (PMID 38110579).
- **Platform**: Slide-tags snRNA-seq, whole transcriptome. **Nuclei**: 5,778 spatially mapped (median 2,377 UMIs, 1,557 genes). One donor, one 3-mm array. No multiome for tonsil.
- **Data**: Broad Single Cell Portal **SCP2169** (verified in the paper's data-availability statement). Also redistributed by OpenProblems (17,746 features after their filtering). Open (portal sign-in for download: unverified).
- **Highlighted**: (germinal-centre B cells, dark zone; CXCR4, AICDA) versus (light zone; BCL2A1, LMO2), separable only with spatial information; transitional state. (T follicular helper cells; enriched in light zone). (Follicular dendritic cells; not zone-enriched). Receptor-ligand: CD40 (B) to CD40LG (Tfh) enriched in light zone; 11 light-zone and 9 dark-zone enriched pairs.
- **Caveats**: about 7% of nuclei recovered and mapped, so neighbours are sparse: a spatial-context graph built on this dataset connects cells that were not physical neighbours. Nucleus-only counts. The authors' own point (zone states are hard to separate by expression alone) makes it a direct test of the method.

## 41. Schott et al. 2024: Open-ST lymph node (from a cancer patient)

- **Citation**: Schott M et al. "Open-ST: High-resolution spatial transcriptomics in 3D." Cell 2024. DOI 10.1016/j.cell.2024.05.055. PMID 38917789.
- **Platform**: Open-ST (sequencing-based, subcellular, cell-segmented), whole transcriptome; Xenium validation.
- **Data**: GEO **GSE251926** (27 samples: mouse brain, human head-and-neck tumour, patient-matched healthy and metastatic lymph node) and GSE263498 (Xenium). Open.
- **Findings (abstract)**: immune, stromal and tumour populations resolved in lymph node; 3D reconstruction of the metastatic node shows structures at the tumour / node boundary. Niche-state claims are mostly tumour-related.
- **Caveats**: lymph nodes come from a cancer patient; borderline for a non-cancer catalog. Cell numbers unverified.

## 42. 10x Genomics demonstration datasets (no paper)

- **Xenium Prime 5K human lymph node preview**: about 708,983 cells; development panel of 4,624 genes; CC BY; https://www.10xgenomics.com/datasets/preview-data-xenium-prime-gene-expression. Standard Xenium output bundle.
- **Xenium human tonsil, Multi-Tissue and Cancer panel (377 genes)**: https://www.10xgenomics.com/datasets/human-tonsil-data-xenium-human-multi-tissue-and-cancer-panel-1-standard (cell count unverified). A lymph node 377-panel preview also exists.
- No annotations, no published findings. Use with the Slide-tags zone markers (CXCR4, AICDA versus BCL2A1, LMO2) as the expected result.

## 43. Kamaraj et al. 2026: human fetal and paediatric thymus (Stereo-seq)

- **Citation**: Kamaraj US et al. Nat Commun 2026. DOI 10.1038/s41467-026-68596-w. PMID 41807357, PMC13102919.
- **Platform**: Stereo-seq; **whether analysis is cell-bin or square-bin is unverified**. Fetal 13-18 weeks and paediatric 7 weeks to 6 years.
- **Data**: BioProjects PRJNA1045362 and PRJNA1213311; analysed data Zenodo 10.5281/zenodo.12595241. Open.
- **Finding (abstract)**: regional architecture (cortex, medulla, septa) and lineage transcription factors positioning rare mimetic thymic epithelial cells in the medulla.

**Out of species scope but relevant**: Kim et al. 2026 Front Immunol (PMID 42876739; GEO GSE346722), Xenium on SARS-CoV-2-infected macaque mediastinal lymph nodes: (germinal-centre B cells; medullary sinus-associated GC versus cortical GC; PRDM1, MZB1, VWF up and IRF8, CD27, CD86 down in medullary GC). A clear same-cell-type, different-niche claim.

---

# PANCREAS, ADIPOSE, PLACENTA

## 44. Melton et al. 2025: type 1 diabetes pancreas (CosMx)

- **Citation**: Melton R et al. Sci Adv 2025. DOI 10.1126/sciadv.ady0080. PMID 40929272, PMC12422192.
- **Platform**: CosMx 1,010 genes. **Cells**: 392,248 from 71 FOVs (median 80 genes and 200 transcripts per cell). **Donors**: 3 non-diabetic + 3 recent-onset T1D (nPOD). Matched snMultiome on up to 32 donors.
- **Data**: spatial imaging data Zenodo **10.5281/zenodo.14870960**; sequence data GSE273594, GSE273597, GSE273598; viewer gaultonlab.org/pages/T1D-pancreas-genomics/; code github.com/theislab/spatial_pancreas. Open.
- **Niches (6)**: acinar-enriched, ductal-enriched, MUC5B+ ductal-enriched, endocrine, endo-exo, connective.
- **Highlighted**: (acinar cells, "high-enzyme" and basal states; acinar niche; PRSS2, REG1A) versus (signalling acinar states; ductal niche; MT1X, MT2A, SOD2). (Endocrine, immune and ductal cells; spatially dependent MHC class I; HLA-A, B2M). (Beta cells; endocrine niche in T1D; APP-CD74 interaction; reduced MAFA, PAX6, NEUROD1 activity, increased STAT3).
- **Caveats**: shallow profiles; FOV selection; no autoantibody-positive donors in the spatial arm.
- **Related, not single-cell**: Medina-Serpas 2026 Cell Rep (PMID 41875135; GSE296626) is Visium on pancreas and pancreatic lymph node, plus a subcellular platform on an independent donor set whose identity and deposit I could not verify: (follicular B cells; lymph-node follicles in T1D; LTB), (lymphocytes in insulitic lesions near CCL19 / CCL21+ endothelium; LTB).

## 45. Miranda et al. 2025: human adipose tissue in obesity and weight loss (Xenium)

- **Citation**: Miranda AMA et al. "Selective remodelling of the adipose niche in obesity and weight loss." Nature 2025. DOI 10.1038/s41586-025-09233-2. PMID 40634602, PMC12367556.
- **Platform**: Xenium (panel size not extracted; ligand-receptor pairs imputed with ENVI because the panel lacks them). Spatial cohort: 4 lean, 4 obese before and after weight loss (12 GEO samples). Spatial cell number about 25,000 (unverified). snRNA-seq atlas: 171,247 nuclei, 70 people.
- **Data**: GEO **GSE295862** (Xenium, 14 GB), GSE295708 (snRNA-seq); **integrated objects on Single Cell Portal SCP3116 (snRNA) and SCP3117 (Xenium)**. Open.
- **Niches (5)**: arterial, venous, adipocyte, stem, stress (proximity enrichment within 300 um).
- **Highlighted**: (stressed adipocytes AD3, stressed precursors APC3, lipid-associated macrophages; stress niche; senescence-associated secretory genes, p21). (Adaptive lipid-associated macrophages; crown-like structures around inert adipocytes; lysosomal genes) versus (inflammatory LAMs; isolated; TLR2, TREM1). (Multipotent progenitors with resident macrophages; stem niche; WNT, FN1, collagens). (Arterial endothelium with stressed precursors and mural cells; arterial niche).
- **Caveats**: adipocytes are huge and hard to segment; few lymphoid cells.

## 46. Ounadjela et al. 2024: first-trimester human placenta (Slide-tags + STARmap)

- **Citation**: Ounadjela JR et al. "Spatial multiomic landscape of the human placenta at molecular resolution." Nat Med 2024. DOI 10.1038/s41591-024-03073-9. PMID 39567716, PMC12660148.
- **Platform**: Slide-tags paired snRNA + snATAC (1,923 cells); STARmap in situ sequencing, 1,001 genes (16,179 cells); STARmap in situ hybridisation, 48 genes (868,920 cells); dissociated multiome reference 36,456 nuclei. Weeks 7 to 11.
- **Data**: Broad Single Cell Portal **SCP2601** (snRNA, snATAC, Slide-tags); STARmap on Zenodo record 10981713. Open.
- **Highlighted**: (villous cytotrophoblast subtypes; layers around the villous core; FOXP1, MSI2). (Extravillous trophoblast EVT1 to EVT3; proximal to distal cell column to decidua; QSOX1, ADAM19, ITGB4, AOC1, PAPPA2; RUNX1 motif near the column base; TP63-MYCN axis). (Syncytiotrophoblast; maternal blood interface; CYP19A1, CGA, BMP2, MSX1). (Hofbauer cells and fetal fibroblasts; villous core; HBEGF / AREG to EGFR on trophoblast).
- **Caveats**: healthy development, not disease; three assays with very different gene coverage; maternal immune cells are 1.4% of the reference.

**Lead without full review**: GSE330886, Xenium on one control placenta at 35 weeks (PMID 42466067, a methods paper on placenta as a difficult tissue).

---

# Additional leads (GEO-verified, not fully catalogued)

| Accession | What | Platform | Paper |
|---|---|---|---|
| GSE310162 | COPD / emphysema senescence, human lung (22 samples, 148 GB) | Xenium | none linked |
| GSE349189 | End-stage emphysema and fibrosis, lung parenchyma + lymph nodes (8 samples, public 2026-11-16) | platform unverified (matched a Xenium search) | none linked |
| GSE347790 | MafB-dependent niches, bleomycin fibrosis, mouse (12 samples) | Xenium | none linked |
| GSE325253 | Mouse lung, lactate-transport inhibition during fibrosis (8 samples) | Xenium | PMID 42090478 |
| GSE285246 | IPF fibroblastic foci, 9 sections from 3 patients; WNT5A+ CTHRC1+ myofibroblasts in foci and dense fibrosis, PAK2 | spatial platform unverified | Watanabe 2025 Eur Respir J, PMID 40675771 |
| GSE339323 | UC, inflamed and less inflamed tissue from one patient | Xenium Prime 5K | PMID 42933395 |
| GSE306111 | Fontan-associated liver disease, 2 cirrhotic + 1 donor | CosMx 1000 + 9 | PMID 41758081 |
| GSE325861 | Paediatric primary sclerosing cholangitis, 2 biopsies; periductal fibroblasts and macrophages | MERSCOPE 400 | none linked |
| GSE286184 | Glomerular diseases (MCD, MN, IgAN, DKD), 22 samples | Xenium | Park 2026 Kidney Int Rep, PMID 42761496 |
| GSE325587 | Diabetic kidney disease, 14 biopsies; processed h5ad deposited; IL32 near tubular injury | CosMx 1000 + kidney genes | PMID 41324332, 41653322 |
| GSE334924 | Chronic antibody-mediated rejection kidney graft, matched scRNA-seq | Visium HD | PMID 42967934 |
| GSE298899 | Mouse kidney IRI, niche-specific metabolic dysfunction (8 samples) | platform unverified | none linked |
| GSE335624 | Atopic dermatitis skin, resident memory T cells, 1 sample | Xenium | PMID 42638514 |
| GSE313808 | Chronic wound edge with biofilm, 2 patients | Xenium 470 | none linked |
| GSE293970 | Inflammatory arthritis synovium, Th17 to exTh17 | Xenium | PMID 41202149 |
| GSE278973 | Necrotizing enterocolitis, mouse | matched a MERFISH search; unverified | PMID 41571092 |

---

# Single-cell RNA-seq papers on lung fibrosis cell states (for confirming a spatial finding)

All PMIDs and GEO accessions below were checked against PubMed / GEO records.

| Paper | Data | Cell states reported (from abstract) |
|---|---|---|
| Reyfman et al. 2019, Am J Respir Crit Care Med. PMID 30554520. DOI 10.1164/rccm.201712-2410OC | GSE122960 | Heterogeneity in alveolar macrophages and epithelial cells in PF; 8 donors, 8 PF |
| Morse et al. 2019, Eur Respir J. PMID 31221805. DOI 10.1183/13993003.02441-2018 | GSE128033 | Three macrophage populations: monocyte-like, FABP4-high (INHBA), and SPP1-high MERTK+ that proliferate and expand in fibrotic lower lobes |
| Adams et al. 2020, Sci Adv. PMID 32832599. DOI 10.1126/sciadv.aba1983 | GSE136831 ("IPF Cell Atlas") | 312,928 cells, 32 IPF, 28 controls, 18 COPD. **Aberrant basaloid cells** at the edge of myofibroblast foci; ectopic bronchial-type vascular endothelium (the COL15A1+ / PLVAP+ population seen spatially in entries 1 and 2); IPF myofibroblasts and invasive fibroblasts; profibrotic macrophages |
| Habermann et al. 2020, Sci Adv. PMID 32832598. DOI 10.1126/sciadv.aba1972 | GSE135893 | 114,396 cells, 20 PF + 10 controls, 31 cell states. **KRT5-/KRT17+ ECM-producing epithelial cells**; transitional AT2; multiple fibroblast subtypes contributing ECM "in a spatially discrete manner". Same group as Vannan; the Xenium panel derives from this lineage of data |
| Tsukui et al. 2020, Nat Commun. PMID 32317643. DOI 10.1038/s41467-020-15647-5 | GSE132771 | **CTHRC1+ fibroblasts**, highest collagen expression, concentrated in fibroblastic foci (mouse and human IPF / scleroderma) |
| Strunz et al. 2020, Nat Commun. PMID 32678092. DOI 10.1038/s41467-020-17358-3 | accession unverified | Mouse bleomycin time course: **Krt8+ transitional alveolar stem-cell state** (squamous, p53 / NF-kB, senescence features) that persists in human fibrosis |
| Joshi et al. 2020, Eur Respir J. PMID 31601718. DOI 10.1183/13993003.00646-2019 | accession unverified | Monocyte-derived alveolar macrophages localise to fibrotic regions next to fibroblasts; M-CSF / M-CSFR maintained niche; PDGFA |
| SSc-ILD fibroblast scRNA-seq, 2019 (first author unverified). PMID 31405848 | GSE128169 | Fibroblast heterogeneity and myofibroblasts in SSc-ILD (title from GEO; paper not read) |
| Jaeger et al. 2022, Nat Commun. PMID 36163190 | unverified | Airway basal cells with a dedifferentiated KRT17-high phenotype in IPF (title only) |
| Kathiriya et al. 2022, Nat Cell Biol. PMID 34969962 | unverified | Human AT2 cells transdifferentiate into metaplastic KRT5+ basal cells (title only) |
| Natri et al. 2024, Nat Genet. PMID 38548990. DOI 10.1038/s41588-024-01702-0 | GSE227136 | scRNA-seq of 66 PF and 48 donors, 38 cell types; cell-type eQTL. Largest single cohort; same group as Vannan |
| Sikkema et al. 2023, Nat Med. PMID 37291214 | Human Lung Cell Atlas (location unverified) | Integrated atlas of lung in health and disease (title only) |
| Mayr et al. 2024 integrated PF-ILD atlas | Zenodo 10.5281/zenodo.10015169 | Integration of GSE128169, GSE128033, GSE135893, GSE122960, GSE136831, GSE158127 |
| Nathwani et al. 2026 (entry 4) | GSE292589 | Integrated myeloid atlas from four of the studies above plus BAL from 108 patients; interferon-activated versus fibrotic-remodeling myeloid programmes |
| Zhang et al. 2026 (entry 5) | GSE310058 | 1.5 M nuclei, 141 participants, COPD: aberrant basaloid cells and CTHRC1+ fibroblasts also occur in COPD |

---

# Cross-dataset recurring niche-state themes (useful as positive controls)

1. **Aberrant basaloid epithelium next to CTHRC1+ activated fibroblasts** (KRT17, MMP7, COL1A1 / CTHRC1, POSTN, FAP): entries 1, 2, 3, 5; scRNA support Adams, Habermann, Tsukui. Disagreement on airway versus alveolar adjacency between entries 1 and 2.
2. **SPP1+ versus FABP4+ macrophages by compartment and stage**: entries 1, 2, 4; scRNA support Morse. SPP1+ macrophages also define the synovial lining niche (entry 34) and UC neutrophil signalling (entry 14).
3. **IL11+ / inflammation-associated fibroblasts next to IL1B+ myeloid cells at ulcers**: entries 11, 12, 13, 15; fibroblast naming in entry 32.
4. **CTHRC1+ fibroblasts outside the lung**: Crohn's stricture interface (entry 16).
5. **VCAM1+ injured / failed-repair proximal tubule inside a fibro-inflammatory niche, with a second ICAM1+ inflammatory layer**: entries 23, 24, 25, 26, 27, 30. Human and mouse, four platforms.
6. **CCL19+ / CD74+ fibroblastic-reticular-like fibroblasts in lymphoid aggregates or perivascular immune niches**: entries 13 (S4), 31, 32 (F3), 36, 38, and kidney TLS-like aggregates in 23 and 25.
7. **GPNMB+ lipid-associated or granuloma macrophages**: liver (19, 21), cardiac granuloma (38), adipose crown-like structures (45).
8. **Germinal-centre light zone versus dark zone B cells**: entry 40 (and the macaque study under entry 43).
9. **Liver zonation as a continuous niche axis**: entries 20, 21.

# Known gaps

- No public single-cell-resolution spatial RNA dataset found for myocardial infarction, celiac disease, human psoriasis or atopic dermatitis with a full niche analysis, healthy human spleen, or mouse lymph node / spleen immune responses (not searched exhaustively for the last).
- KPMP Xenium / CosMx measured data: availability unverified.
- Preprint-only or no-paper datasets: entries 6, 7, 8, 9, 18 and most "additional leads".
