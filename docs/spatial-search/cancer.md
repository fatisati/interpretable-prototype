# Catalog: single-cell-resolution spatial transcriptomics of tumors (human / mouse), 2022 – Nov 2026

Compiled 2026-11-28 from web search, Europe PMC full text, PMC pages, GEO series records, and the Zenodo API.

**How to read this file**

- "Verified" means I read it on the paper's full text, the GEO record, or the repository record during this search. Everything else is marked **unverified** (often: from a search-engine summary, a preprint version, or my memory).
- No accession in this file was invented; each one was copied from a paper's data availability statement, a GEO record, or a Zenodo record. Where I only saw it in a search summary it is marked.
- "Niche-state strength" in the table is my judgment of how strong and specific the published niche-dependent cell-state claims are (strong / medium / weak / none), not a measure of data quality.
- Findings are written as (cell type; niche; key genes).
- Sections A–D: A = published datasets with single-cell resolution and usable open data; B = published, single-cell resolution, but data restricted / controlled / location unverified; C = near-single-cell (Slide-seq 10 µm beads, Stereo-seq bin50); D = benchmark datasets and vendor demos (little or no niche biology).

**Checked and excluded (not single-cell-resolution RNA):** Haley 2024 Sci Adv GBM hypoxia/myeloid (IMC + reused Visium); De Zuani 2024 Nat Commun NSCLC (scRNA + Visium); Zhao 2025 Nat Cancer TP53 LUAD (Visium + mIF; reports SPP1+ TAM / CAF niche at tumor periphery, useful as supporting literature only); Su 2025 NPJ Precis Oncol stage III CRC (IMC); Matusiak 2024 Cancer Discov colon macrophages (CODEX/IF, protein); Ma 2025 Cancer Discov gastric (GeoMx DSP); Greenwald 2024 Cell GBM (Visium + CODEX, per search summary).

---

## Summary table

| # | Dataset | Platform | Genes | Cells | Samples | Open data? | Niche labels deposited? | Niche-state strength |
|---|---|---|---|---|---|---|---|---|
| A1 | He 2022 NSCLC | CosMx (prototype) | 960 | ~800k (769k after QC) | 8 slides, 5 tumors | Yes (vendor site) | Yes, per memory (unverified) | Strong |
| A2 | Janesick 2023 breast | Xenium | 313 | 167,885 in main section | 1 block ×2 replicates + sample 2 | Yes | No (unverified) | Medium |
| A3 | Oliveira 2025 CRC | Visium HD + Xenium | whole transcriptome; Xenium 422 | bins, not cells (see caveat) | 5 CRC patients, 3 with normal adjacent | Yes | Bin-level labels as parquet (contents unverified) | Strong |
| A4 | Russell 2024 melanoma | Slide-tags | whole transcriptome (nuclei) | 4,804 nuclei | 1 metastasis (+ multiome) | Yes | Unverified | Medium |
| A5 | Schott 2024 HNSCC | Open-ST | whole transcriptome | >1 M (19 sections of lymph node met) | 1 patient: primary, healthy LN, metastatic LN | Yes | Unverified | Strong |
| A6 | Klughammer 2024 metastatic breast | MERFISH (+ Slide-seq, ExSeq, CODEX) | 297 | unverified | 15 biopsies with spatial data (MERFISH on 9) | Yes (processed) | Unverified | Medium |
| A7 | Pentimalli 2025 NSCLC 3D | CosMx | 960 | 340,644 | 1 tumor, 6 sections | Yes | Likely (10 niches; unverified in files) | Strong |
| A8 | Shiau 2024 PDAC | CosMx-type SMI (pre-commercial) | 960 + 30 custom | 717,493 | 13 tumors, 309 fields | Yes | Unverified | Strong |
| A9 | Yeh 2024 ovarian HGSC | CosMx SMI (+ Xenium, MERFISH validation) | 960; test sets 6,175 and 1,000 | >2.5 M total | 130 tumors, 94 patients | Yes | Unverified (Seurat object) | Strong |
| A10 | Magen 2023 HCC | MERFISH (MERSCOPE) | 400 custom | 1,403,299 | 6 tumors | Yes | Unverified | Strong |
| A11 | Chen 2024 NSCLC stem-immunity hubs | MERFISH | 479 | 1,488,870 | 4 samples | Unverified | Unverified | Strong |
| A12 | Sonpatki 2026 GBM | Xenium | 348 custom | 729,307 | 4 patients | Yes | Unverified (anatomical niches in paper) | Strong |
| A13 | Harwood 2024 GBM | CosMx (+ GeoMx) | 960 | unverified | 11 tumors | Yes | Unverified | Medium |
| A14 | Moffet 2023 high-grade glioma | CosMx + Xenium (+ GeoMx, Visium) | unverified | 11,269 (CosMx GBM-1); 133,548 (Xenium GBM-4) | few patients (unverified) | Yes | Unverified | Medium |
| A15 | Denisenko 2024 ovarian HGSOC | CosMx (+ Visium) | unverified (~1k) | 26,895 | 1 tumor (CosMx) | Yes | No (notebooks only; unverified) | Medium |
| A16 | Soupir 2024 ccRCC | CosMx | unverified (~1k) | unverified | 21 patients | Yes | Unverified (Seurat object) | Medium |
| A17 | Dai 2025 DLBCL | CosMx | 1K (949) per paper; GEO title says 6K | unverified | 78 tumors + 5 controls, 6 TMAs | Yes | Unverified | Strong |
| A18 | Pei 2025 metastatic PDAC | CosMx (main data are Visium) | 1,000 | 82,348 | 84 fields, 3 patients | Yes | Metadata file deposited (contents unverified) | Medium (mostly Visium-derived) |
| A19 | Naara 2026 skin SCC | Xenium | 350 custom | unverified | 81 TMA cores, 45 patients | Yes | Unverified | Medium |
| A20 | Ji 2026 distal cholangiocarcinoma | Xenium 5K | ~5,000 | 354,982 | 9 patients (TMA) | Yes (figshare) | Unverified | Medium |
| A21 | Jones 2026 mouse KP lung | Slide-tags (5) + Slide-seqV2 (44) | whole transcriptome | unverified | >100 tumors, 49 arrays | Yes | Unverified ("communities") | Strong |
| A22 | Koblan 2025 mouse 4T1 | MERFISH + lineage | unverified | unverified | unverified | Yes (figshare) | Unverified | Medium |
| A23 | Zhu 2025 mouse lung precancer | Xenium 5K | ~5,000 | 1,407,893 | 12 mice | Yes (Synapse) | Unverified | Weak–medium |
| B1 | Seo 2025 residual breast | CosMx | 1,000 and 6,000 | 116,193 + 109,629 | 15 TNBC + 16 non-TNBC | **Restricted** on Zenodo | Unverified | Strong |
| B2 | Mebane 2025 TNBC with TLS | CosMx | ~1,000 | 651,683 | 4 patients, longitudinal | **Restricted** on Zenodo | Unverified | Strong |
| B3 | Zhang 2026 SCLC | CosMx | 1,000 | >600,000 | 105 samples, 75 patients | **Restricted** on Zenodo | Unverified | Medium |
| B4 | Lee 2026 skin SCC anti-PD-1 | CosMx | 1,000 | 254,617 | 27 patients, 2 TMAs | Location unverified | Unverified | Strong |
| B5 | Storrs 2026 breast / prostate precancer | Xenium (incl. 5K), CODEX, Visium HD, CosMx | up to 5,001 + 100 | unverified | unverified | Processed via HTAN portal; raw dbGaP | Unverified | Medium |
| B6 | Takano 2024 LUAD | Xenium (+ Visium) | unverified | ~265k per section | 30 patients (Visium); Xenium subset | Controlled (JGA) | No | Medium |
| B7 | Prawira 2025 HCC | CosMx (+ Visium) | 1,000 | unverified | unverified | Location unverified | Unverified | Medium |
| B8 | Li 2024 ESCC | CosMx (+ GeoMx) | unverified | unverified | 4 patients (CosMx) | Controlled (GSA-Human) | Unverified | Weak |
| B9 | Cho 2026 pan-cancer TLS atlas | mostly Visium; Xenium 5K for in-house LUAD | — | unverified | 340 samples, 12 cancer types | Unverified | Unverified | Strong (but spot-level) |
| C1 | Biermann 2022 melanoma brain mets | Slide-seqV2 (10 µm beads) | whole transcriptome | beads, unverified | 16 sections | Yes | Unverified | Medium |
| C2 | Liu 2022 Slide-TCR-seq (RCC, melanoma) | Slide-seqV2 + TCR | whole transcriptome | beads | 1 RCC patient, 1 melanoma patient | Yes | Unverified | Medium |
| C3 | Hirz 2023 prostate | Slide-seqV2 | whole transcriptome | beads | unverified | scRNA yes; Slide-seq location unverified | Unverified | Weak–medium |
| C4 | Avraham-Davidi 2025 CRC (mouse + human) | Slide-seqV2 | whole transcriptome | 221,936 beads (mouse set) | 10 pucks (mouse set) + human | Yes (h5ad) | Unverified | Medium |
| C5 | Wu 2023 liver cancer invasive zone | Stereo-seq, bin50 | whole transcriptome | bins | 98 slides, 53 samples, 21 patients | CNGB (access terms unverified) | Unverified | Strong |
| C6 | Zhang 2024 CRC liver mets TLS | Stereo-seq | whole transcriptome | unverified | 10 patients | Controlled | Unverified | Strong |
| C7 | Feng 2024 CRC tumor–stroma boundary | Stereo-seq, bins | whole transcriptome | 205,362 bins | 16 samples, 15 patients | Processed on STOmicsDB; raw controlled | Unverified | Strong |
| C8 | Wang 2025 breast venular niche | Stereo-seq, bin50 | whole transcriptome | bins | 30 tumors / lymph nodes | Controlled | Unverified | Strong |
| C9 | Cheng 2025 HCC stroma | Stereo-seq (cell segmentation + bin50) | whole transcriptome | 2,091,321 bin50 | unverified | NODE / CNGB (access unverified) | Unverified | Strong |
| C10 | Ou 2022 cervical SCC | Stereo-seq | whole transcriptome | unverified | unverified | CNGB (access unverified) | Unverified | Weak–medium |
| D1 | Wang 2025 FFPE TMA benchmark | Xenium, MERSCOPE, CosMx | panel-dependent | 5,017,397 | TMAs: 17 tumor + 16 normal tissue types | Yes (h5ad) | No | None |
| D2 | Ren 2025 SPATCH benchmark | Stereo-seq v1.3, Visium HD, CosMx 6K, Xenium 5K (+ CODEX, scRNA) | up to whole transcriptome | 8.13 M | colon, liver, ovarian tumors | Yes | No (cell-type annotations yes) | None |
| D3 | Cervilla 2026 six-cancer benchmark | Visium v1/v2/HD, Xenium, Xenium 5K, CosMx | panel-dependent | 5.8 M Xenium; 668k CosMx | six cancer types | Yes | No | None |
| D4 | Ozirmak Lermi 2025 benchmark | CosMx, MERFISH, Xenium | panel-dependent | unverified | LUAD 22 pts, mesothelioma 22 pts (TMAs) | Yes (raw) | No | None |
| D5 | Rademacher 2025 medulloblastoma | MERSCOPE, Xenium, Molecular Cartography (+ Visium) | 100–345 | e.g. 139,916 (MERSCOPE) | few cryosections | Yes | No | Weak |
| D6 | Plummer 2026 Spatial Touchstone | Xenium, CosMx | panel-dependent | >8 M | six tissue types | Yes | No | None |
| D7 | 10x Xenium Prime 5K demos | Xenium 5K | ~5,000 | unverified | 1 each: ovarian, prostate, melanoma, breast | Yes — no paper | No | None |
| D8 | 10x Visium HD demos | Visium HD | whole transcriptome | bins | lung, breast TMA, tissue array, brain, colon | Yes — no paper | No | None |
| D9 | Bruker CosMx demos | CosMx 1k / 6k / whole transcriptome | 1,000 – 18,000+ | unverified | liver HCC + normal; colon adenocarcinoma; others | Yes — no paper | Unverified | None |
| D10 | Vizgen MERSCOPE FFPE immuno-oncology release | MERFISH | 500 | ~9 M | 16 datasets, 8 tumor types | Registration — no paper | No | None |
| D11 | Bhuva NSCLC whole-transcriptome atlas | CosMx whole transcriptome | ~18,000 | ~750,000 | 527 patient cores | **Embargoed** — paper unverified | Unverified | Unknown |

Total: 53 entries (23 in A, 9 in B, 10 in C, 11 in D).

---

# A. Published, single-cell resolution, open data

## A1. He et al. 2022 — CosMx NSCLC (the standard CosMx reference dataset)

- **Citation:** He S, Bhatt R, Brown C, et al. "High-plex imaging of RNA and proteins at subcellular resolution in fixed tissue by spatial molecular imaging." Nat Biotechnol 2022. DOI 10.1038/s41587-022-01483-z. PMID 36203011. (Journal page is paywalled; numbers below are from the bioRxiv version 10.1101/2021.11.03.467020 and the vendor page.)
- **Platform / panel:** CosMx SMI prototype instrument; 960 genes (+20 negative probes).
- **Cells / samples:** 800,327 cells, 769,114 after QC (preprint). 8 FFPE slides from 5 NSCLC tumors (preprint, vendor press release). A 2022 vendor poster instead says 7 slides and 771,236 cells — sources disagree.
- **Species / cancer:** human, non-small-cell lung cancer.
- **Data:** vendor site, originally nanostring.com/CosMx-dataset, now https://brukerspatialbiology.com/products/cosmx-spatial-molecular-imager/ffpe-dataset/nsclc-ffpe-dataset/ (listed under "Archive"). Open. Format: flat CSV files plus a Giotto R object — **unverified** (from memory; download sits behind a button I could not open).
- **Labels deposited:** cell type and niche labels inside the Giotto object — **unverified** (from memory).
- **Matched data:** protein morphology stains on the same slides; no matched scRNA-seq (unverified).
- **Highlighted niche findings:**
  - (macrophage; tumor interior vs lower stroma / immune-rich regions; SPP1 high in tumor interior, SPP1-negative macrophages elsewhere; SPP1 and HLA-DQA1 largely mutually exclusive). SPP1 was the top gene varying across niches in sample "Lung 6".
  - (macrophage; across all niches; 415 of 960 genes change with niche at FDR < 0.05).
  - (neutrophil; tumor "vacancies" surrounded by tumor cells; genes not given).
  - (tumor–T cell interface; 16 ligand–receptor pairs enriched in at least one of five tumors; PD-L1/PD-1 axis higher in Lungs 5, 9, 12, 13; EGFR signaling higher in Lung 6).
- **Brief / supplementary:** 18+ cell types, 10+ neighborhoods defined from each cell's 200 nearest neighbors; plasmablasts near T cells; B cells cluster with T cells.
- **Caveats:** prototype instrument; niche analysis is presented as examples, not systematic; numbers differ between preprint, poster, and vendor page; not the same dataset as A7.

## A2. Janesick et al. 2023 — Xenium breast cancer

- **Citation:** Janesick A, et al. "High resolution mapping of the tumor microenvironment using integrated single-cell, spatial and in situ analysis." Nat Commun 14:8353 (2023). DOI 10.1038/s41467-023-43458-x. PMID 38114474. PMC10730913.
- **Platform / panel:** Xenium; 313 genes (280-gene human breast panel + 33 add-on). Verified.
- **Cells / samples:** 167,885 cells and 36.9 M transcripts in the main section (median 166 transcripts per cell); two serial replicate sections of sample 1 plus a second block (sample 2). One patient block for sample 1: stage II-B, ER+/PR−/HER2+ (stage from search summary).
- **Data:** GEO GSE243280 (SuperSeries of GSE243168 and GSE243275; 7 samples; 32 GB tar). Also https://www.10xgenomics.com/products/xenium-in-situ/preview-dataset-human-breast. Raw Xenium output bundles. Open.
- **Labels deposited:** supervised cell-type labels exist in the paper; whether a label file is deposited is **unverified**. No niche labels. No pathologist region file (regions are described in figures).
- **Matched data:** single-cell FFPE RNA-seq (Chromium Flex) from adjacent curls, Visium CytAssist on serial section, H&E on the same section after Xenium.
- **Highlighted niche findings:**
  - (myoepithelial cell; around DCIS #1 vs DCIS #2 vs invasive tumor; ACTA2, KRT15; KRT23 high in myoepithelial cells of the DCIS #1 region).
  - (macrophage; absent-marker contrast; MMP12 absent from the invasive region).
  - (tumor epithelium; small triple-positive DCIS region next to adipocytes, lacking a KRT15+ myoepithelial layer; ERBB2+/ESR1+/PGR+).
  - (rare "boundary cells"; at the tumor / myoepithelial interface in sample 2; co-express tumor and myoepithelial markers).
- **Brief / supplementary:** DCIS subtypes and proliferative tumor cells were only resolved with supervised labeling from the single-cell reference, not by unsupervised clustering.
- **Caveats:** segmentation is nuclear expansion (up to 15 µm); adipocytes did not form a cluster; 313 genes; effectively one patient.

## A3. Oliveira et al. 2025 — Visium HD colorectal cancer (with Xenium on serial sections)

- **Citation:** Oliveira MF, Romero JP, Chung M, et al. "High-definition spatial transcriptomic profiling of immune cell populations in colorectal cancer." Nat Genet 57:1512–1523 (2025). DOI 10.1038/s41588-025-02193-3. PMID 40473992. PMC12165841.
- **Platform / panel:** Visium HD (probe-based whole protein-coding transcriptome; 2 µm squares, analyzed at 8 µm bins). Xenium with a 422-gene panel plus custom T-cell clonotype probes on serial sections.
- **Cells / samples:** 5 colorectal adenocarcinoma patients, normal adjacent tissue from 3. Single-cell FFPE reference of 260,506 cells from 8 samples. Number of Visium HD bins and Xenium cells: unverified.
- **Data:** GEO GSE280318 (SuperSeries of GSE280311–GSE280315; 39 samples; 56 GB). https://www.10xgenomics.com/products/visium-hd-spatial-gene-expression/dataset-human-crc. Large source tables as parquet at https://github.com/10XGenomics/HumanColonCancer_VisiumHD/tree/main/MetaData. Open.
- **Labels deposited:** deconvolution / cluster labels for 8 µm bins in the parquet metadata (exact columns unverified). Tumor-periphery definition is computed in the scripts. No pathologist file verified.
- **Matched data:** Flex scRNA-seq, Xenium, standard Visium, TCR sequencing, H&E.
- **Highlighted niche findings:**
  - (macrophage; two distinct spatial niches at the tumor periphery; SELENOP+ vs SPP1+). SELENOP+ macrophages: inflammatory response, TNF/NF-κB. SPP1+ macrophages: coagulation, cholesterol homeostasis, KRAS signaling. EMT and complement up in both.
  - (tumor cell; regions next to each macrophage type have different expression profiles; gene names not captured in my read — unverified).
  - (clonally expanded CD8 T cell; CXCL9/CXCL10/CXCL11-expressing foci near tumor cells and in gut-associated lymphoid tissue, with STAB1+ macrophages, B cells and endothelial cells contributing the chemokines).
  - (T cell; near CEACAM5+ tumor cells, SELENOP+ C1QC+ macrophages and JCHAIN+ B cells).
- **Caveats:** the published analysis uses 8 µm bins, not segmented cells; cell-level use needs re-segmentation of the 2 µm data. SELENOP and JCHAIN are not on the Xenium panel.

## A4. Russell et al. 2024 — Slide-tags (melanoma sample)

- **Citation:** Russell AJC, Weir JA, Nadaf NM, et al. "Slide-tags enables single-nucleus barcoding for multimodal spatial genomics." Nature 625:101–109 (2024). DOI 10.1038/s41586-023-06837-4. PMID 38093010. PMC10764288.
- **Platform / panel:** Slide-tags single-nucleus RNA-seq, whole transcriptome; a second melanoma run is joint RNA + ATAC + TCR.
- **Cells / samples:** 4,804 nuclei in the melanoma snRNA dataset (Single Cell Portal page); one human metastatic melanoma.
- **Data:** Broad Single Cell Portal SCP2171 (melanoma) and SCP2176 (melanoma multiome). GEO GSE244355 holds mouse data only. An AnnData copy exists on the Open Problems site (from search summary). Open (portal sign-in may be needed).
- **Labels deposited:** unverified (portal study has cluster annotations, not checked).
- **Highlighted niche findings:**
  - (tumor cell; two spatially separate compartments with different inferred copy number; TNC differs between tumor cluster 1 and 2 in expression and chromatin accessibility).
  - (CD8 T cell; tumor compartment 1 vs 2; a TCRβ clonotype expanded in compartment 2, odds ratio 6.8; differential expression between compartments).
  - (tumor cell in cluster 1; mesenchymal-like vs melanocytic-like gradient in space; JUNB vs MITF motif activity).
- **Caveats:** nuclei only; sparse sampling (not every cell in the section is recovered, so neighbor graphs are incomplete); one sample.

## A5. Schott et al. 2024 — Open-ST head and neck cancer in 3D

- **Citation:** Schott M, León-Periñán D, et al. "Open-ST: High-resolution spatial transcriptomics in 3D." Cell 187:3953–3972 (2024). DOI 10.1016/j.cell.2024.05.055. PMID 38917789. (Findings below read from bioRxiv 10.1101/2023.12.22.572554.)
- **Platform / panel:** Open-ST, sequencing-based, poly-A whole transcriptome, ~0.6 µm spot pitch; cells from H&E nuclear segmentation (fine-tuned Cellpose) with radial expansion.
- **Cells / samples:** one patient: primary laryngeal HNSCC, healthy lymph node, metastatic lymph node. 19 serial sections of the metastatic node profiled; >1 million segmented cells across them. Also mouse brain / embryo (not tumor).
- **Data:** GEO GSE251926 (27 samples; `GSE251926_metastatic_lymph_node_3d.h5ad.gz` 2.2 GB + 35 GB raw tar). Companion Xenium comparison GSE263498. Open. Code: https://rajewsky-lab.github.io/openst.
- **Labels deposited:** unverified (the 3D h5ad likely carries cell annotations).
- **Matched data:** H&E on the same sections; Xenium on adjacent tissue.
- **Highlighted niche findings (primary tumor):**
  - (tumor cell; 10 states in continuous spatial domains). T1 partial-EMT-like in CAF-rich stroma; T2 proliferative; T4/T9 inflammatory near macrophages (MMP9–CD44, MMP12–PLAUR, SPP1–CD44); T5 keratinizing.
  - (macrophage; adjacent to tumor cells; SPP1+).
  - (neutrophil-attracting cluster; tumor boundary; CXCL8).
- **Highlighted niche findings (metastatic lymph node):**
  - (tumor cell; tumor side of the tumor–lymphoid boundary; cholesterol biosynthesis HMGCR, HMGCS1, DHCR7, DHCR24; raised cell-cycle activity).
  - (macrophage / immune; lymphoid side of the boundary; GZMA, GZMB, LYZ, CXCL9, CXCL10).
  - (tumor cell; around a hypoxic region; hypoxia states T4, T7).
  - (endothelium; confined to immune regions; ACKR1).
- **Caveats:** one patient; nuclear-stain-based segmentation; lateral diffusion; 10 µm z-step vs 0.6 µm x–y.

## A6. Klughammer et al. 2024 — HTAPP metastatic breast cancer

- **Citation:** Klughammer J, Abravanel DL, et al. "A multi-modal single-cell and spatial expression map of metastatic breast cancer biopsies across clinicopathological features." Nat Med 30:3236–3249 (2024). DOI 10.1038/s41591-024-03215-z. PMID 39478111. PMC11564109.
- **Platform / panel:** MERFISH and ExSeq (297-gene shared panel), Slide-seq, CODEX (protein), H&E — on serial sections.
- **Cells / samples:** 67 biopsies from 60 patients with sc/snRNA-seq; 15 biopsies with spatial data (Slide-seq 15/15, CODEX 13/13, MERFISH 9/14, ExSeq 9/14). Cell counts per modality: unverified (in the paper's Fig. 1c / Supplementary Tables).
- **Data:** HTAN portal https://humantumoratlas.org/publications/htapp_mbc_klughammer_2024; dbGaP phs002371 (raw, controlled); Single Cell Portal SCP2702 (processed); CELLxGENE collection a96133de-e951-4e2d-ace6-59db8b3bfb1d (h5ad). Processed data open.
- **Labels deposited:** cell types (unverified at file level); no niche labels verified.
- **Matched data:** sc/snRNA-seq on all biopsies; four spatial methods + H&E on the 15.
- **Highlighted niche findings:**
  - (malignant cell; neighborhoods containing T/NK cells; higher MHC-I, MHC-II, KRT8, KRT18, MUC1, ISG15).
  - (malignant cell; neighborhoods without T/NK cells; SOX4 higher in 6 of 9 biopsies).
  - (malignant cell; EMT-high / EMT-low / EMT-patched spatial phenotypes; EMT-high neighborhoods have fewer malignant cells and more fibroblasts).
  - (macrophage; self-colocalizing, weakly avoiding malignant cells; CD163+ in 73–93% of macrophages in most biopsies, two biopsies mostly CD163−).
- **Caveats:** ~300 genes; three biopsies failed MERFISH QC; associations sometimes flip direction between biopsies; pooled analysis can hide patient effects.

## A7. Pentimalli et al. 2025 — the "NSCLC 3D" dataset (this is the Cell Systems 2025 paper asked about)

- **Citation:** Pentimalli TM, Schallenberg S, León-Periñán D, et al. "Combining spatial transcriptomics and ECM imaging in 3D for mapping cellular interactions in the tumor microenvironment." Cell Syst 16:101261 (2025). DOI 10.1016/j.cels.2025.101261. PMID 40220761. Preprint title: "High-resolution molecular atlas of a lung tumor in 3D" (bioRxiv 10.1101/2023.05.10.539644).
- **Platform / panel:** CosMx, 960 genes (figure captions say "1000-plex"); 165 ligands and 144 receptors on the panel.
- **Cells / samples:** 340,644 segmented cells; 34 consecutive 5 µm sections cut from one early-stage NSCLC block, every 6th (30 µm apart) profiled by CosMx = 6 sections. 218,378 "center" cells used for 3D neighborhoods. One patient.
- **Data:** Zenodo record 15240431 (open): `preprocessed_objects.zip` 4.2 GB, `cosmx_flat_files.zip` 4.7 GB, `SHG.zip`, `stimwrap_files.zip`, notebooks. Browser: lung-3d-browser.mdc-berlin.de (from a press item; unverified).
- **Labels deposited:** 18 cell types and 10 niches are defined in the paper; presence in `preprocessed_objects.zip` is likely but **unverified**.
- **Matched data:** H&E, second-harmonic-generation imaging of collagen / elastin, immunofluorescence on intervening sections.
- **Niches (10):** airways, alveoli, smooth muscle, tumor core, tumor surface, vascular stroma, desmoplastic stroma, dendritic-cell niche, macrophage niche, T-cell niche. An "EMT niche" at the tumor surface / desmoplastic stroma interface is defined separately.
- **Highlighted niche findings:**
  - (tumor cell; EMT niche at tumor surface, pre-invasive; LGALS1, NDRG1 up, EPCAM and CDH1 down, VIM up).
  - (tumor cell; invading desmoplastic stroma; KRT19, KRT17, KRT6A).
  - (myofibroblast; EMT niche; FN1, COL11A1, ACTA2, TAGLN, IGFBP5, VEGFA up, IGFBP7 down).
  - (macrophage; EMT niche; SPP1, VIM, GLUL).
  - (activated fibroblast; desmoplastic stroma; JUN, FOS, IGF1). Antigen-presenting and reticular fibroblasts in immune niches.
  - (dendritic and T-cell niches; CCL19, CCL21, CXCL9; LGALS9, CD80; CD80–CTLA4 with IDO1 in dendritic cells). Cytotoxic T cells excluded from the tumor bed.
- **Brief / supplementary:** signature LGALS1 + NDRG1 + IGFBP5 + VEGFA + SPP1 associated with shorter survival in TCGA LUAD; integrins ITGA3, ITGAV, ITGB1 as tumor-side receivers.
- **Caveats:** one patient; 50 µm neighborhood radius chosen without tuning; registration shift ~42 µm; findings read from the preprint, the journal version adds ECM imaging and may differ.

## A8. Shiau et al. 2024 — pancreatic cancer, therapy-associated remodeling

- **Citation:** Shiau C, Cao J, Gong D, et al. "Spatially resolved analysis of pancreatic cancer identifies therapy-associated remodeling of the tumor microenvironment." Nat Genet 2024. DOI 10.1038/s41588-024-01890-9. PMID 39227743. PMC11816915.
- **Platform / panel:** pre-commercial NanoString SMI (CosMx-type); 960 genes + 30 custom probes (990).
- **Cells / samples:** 717,493 cells; 13 resected primary PDAC (7 untreated, 6 after FOLFIRINOX + chemoradiation); 309 fields of view.
- **Data:** Mendeley Data 10.17632/kx6b69n3cb.1 and Zenodo 10.5281/zenodo.7963531 (open; per-sample transcript-location CSVs `*_tx_file.csv.zip`). Matched snRNA-seq GSE202051 and GeoMx GSE199102. Code: https://github.com/Caochris/SCOTIA.
- **Labels deposited:** cell types, malignant subtypes, CAF subtypes are defined in the paper; whether they are in the Mendeley files is **unverified** (the Zenodo record holds transcripts only).
- **Matched data:** snRNA-seq and whole-transcriptome GeoMx on a subset; H&E.
- **Highlighted niche findings:**
  - (CAF; treated vs untreated tumors, and next to neural-like-progenitor malignant cells; iCAF enriched after treatment, log2FC ≈ 1.17; these malignant cells sit closer to iCAFs than to myCAFs).
  - (CAF–malignant interface; treated tumors; IL6-family pairs CLCF1–CNTFR, LIF–IL6ST up; collagen–integrin, WNT5A–FZD5 and interferon pairs down).
  - (neutrophil; untreated tumors; 91% of neutrophils are in untreated samples; CXCL1/2/3/5/6/8 lower after treatment).
  - (malignant gland structure; treated tumors have fewer, smaller glands and more single malignant cells).
- **Caveats:** field-of-view sampling, not whole sections; untreated and treated samples are from different patients; treated cases selected for poor response.

## A9. Yeh et al. 2024 — ovarian high-grade serous carcinoma immune evasion

- **Citation:** Yeh CY, Aguirre K, Laveroni O, et al. "Mapping spatial organization and genetic cell-state regulators to target immune evasion in ovarian cancer." Nat Immunol 2024. DOI 10.1038/s41590-024-01943-5. PMID 39179931. PMC11436371.
- **Platform / panel:** Discovery set: SMI (CosMx) 960 genes on tissue microarrays. Test sets: whole sections with 6,175-gene and 1,000-gene panels. Validation: Xenium (human breast panel-based) and MERFISH.
- **Cells / samples:** >2.5 million cells, 130 tumors, 94 patients overall. Discovery: 491,792 cells from 94 tumors. Test: 1,233,033 cells (4 whole sections).
- **Data:** Zenodo 10.5281/zenodo.12613839 (open; `SeuratObj.zip` 2.6 GB, `Yeh2024.zip` 9.2 GB). Single Cell Portal SCP2640, SCP2641, SCP2650, SCP2644, SCP2646, SCP2707.
- **Labels deposited:** unverified; Seurat objects likely carry cell types. Pathologist annotation of desmoplasia is described in the paper.
- **Matched data:** 648-gene DNA panel for 40 patients; clinical metadata; Perturb-seq in cell lines.
- **Highlighted niche findings:**
  - (malignant cell; location relative to T/NK cells; a malignant state that marks and predicts T/NK infiltration and response to checkpoint blockade; knocking out PTPN1 or ACTR8 induces it). Individual genes of the program: not captured — unverified.
  - (T/NK cells; within the malignant compartment they colocalize with malignant cells in this state; CXCL16 on malignant cells is named as a CD8 chemoattractant).
  - (fibroblast; normal stroma vs desmoplasia; two fibroblast subsets; top-50 desmoplasia gene list in the paper).
- **Caveats:** discovery set is TMA cores; panels differ across sets (960 / 1,000 / 6,175), so cross-set gene overlap is limited.

## A10. Magen et al. 2023 — HCC after neoadjuvant PD-1 blockade

- **Citation:** Magen A, Hamon P, Fiaschi N, et al. "Intratumoral dendritic cell–CD4+ T helper cell niches enable CD8+ T cell differentiation following PD-1 blockade in hepatocellular carcinoma." Nat Med 2023. DOI 10.1038/s41591-023-02345-0. PMID 37322116. PMC11027932.
- **Platform / panel:** MERFISH on Vizgen MERSCOPE; custom 400-gene panel.
- **Cells / samples:** 1,403,299 segmented cells; 6 tumors (3 responders, 3 non-responders); whole sections.
- **Data:** Zenodo 10.5281/zenodo.7758080 (open, CC-BY; per-region `*_cell_by_gene.csv` and `*_cell_metadata.csv`, 21 files). GEO GSE206325 for scRNA / TCR (SingleCellExperiment `.Rda`, cluster annotation CSV).
- **Labels deposited:** MERFISH cluster labels **unverified** (metadata CSVs may be vendor output only). scRNA cluster annotation is on GEO.
- **Matched data:** scRNA-seq + scTCR-seq (918,811 CD45+ cells), multiplex IHC / IF cohorts.
- **Highlighted niche findings:**
  - (mature regulatory dendritic cell, CXCL13+ helper T cell, progenitor CD8 T cell; "triads" in intratumoral immune aggregates of responders; LAMP3; CXCL13, CD200, GNG4, BTLA, TOX, TCF7, LEF1, CCR7, TIGIT).
  - (progenitor CD8 T cell; within 20 µm of these dendritic cells in responders).
  - (PD-1-high effector CD8 T cell, Treg, DC1, DC2; absent from these niches).
- **Caveats:** in MERFISH, CD4 and CD8 cells could not be separated within the "CXCL13+ TH / progenitor CD8" cluster; 6 samples; triad quantification relied mostly on protein imaging; code on request only.

## A11. Chen et al. 2024 — lung cancer "stem-immunity hubs"

- **Citation:** Chen JH, Nieman LT, Spurrell M, et al. "Human lung cancer harbors spatially organized stem-immunity hubs associated with response to immunotherapy." Nat Immunol 2024. DOI 10.1038/s41590-024-01792-2. PMID 38503922. PMC12096941.
- **Platform / panel:** MERFISH 479 genes on 4 samples (1,488,870 cells). Main cohort uses small RNA-ISH / IF panels (68 patients) and GeoMx (5 patients).
- **Data:** **unverified** (page text cut before the data statement).
- **Highlighted niche findings:**
  - (CD8 T cell, TCF7+ PD-1+; stem-immunity hubs; ~9.7-fold enriched inside hubs).
  - (macrophage; stem-immunity hubs; CXCL10+; interacts preferentially with TCF7− CD8 T cells).
  - (fibroblast; stem-immunity hubs; CCL19+).
  - (dendritic cell; stem-immunity hubs next to TCF7+ CD4 T cells and Tregs; LAMP3, CCL19, CCR7, IDO1).
  - Hubs are defined by CXCL9/10/11-high foci; they lack B-cell follicles and differ from mature tertiary lymphoid structures. Hub area is ~100-fold higher in responders.
- **Caveats:** MERFISH part is only 4 samples; hub definition rests on low-plex panels.

## A12. Sonpatki et al. 2026 — glioblastoma anatomical niches

- **Citation:** Sonpatki P, Park HJ, Xing et al. "A spatially resolved human glioblastoma atlas reveals distinct cellular and molecular patterns of anatomical niches." Nat Commun 2026. DOI 10.1038/s41467-026-69716-2. PMID 41714633. PMC13031279.
- **Platform / panel:** Xenium, custom 348-gene panel enriched for vascular and stromal markers. Also Visium, scRNA-seq / CITE-seq, protein.
- **Cells / samples:** 729,307 cells over 155 mm² from 4 patients (Xenium). scRNA / CITE-seq: 223,113 cells from 25 patients.
- **Data:** Zenodo 10.5281/zenodo.17622242 (Xenium; open, CC-BY; one tar.gz per sample, ~37 GB total) and 10.5281/zenodo.17572905 (Visium). Raw scRNA and Visium: SRA BioProject PRJNA1337938. A portal with cell-type annotations is mentioned (URL not captured).
- **Labels deposited:** "associated cell type annotations" are stated as available; anatomical-niche labels unverified.
- **Niches (anatomical features):** leading edge, cellular tumor, microvascular proliferation, pseudopalisading cells around necrosis, plus hypoxic and perivascular zones named in the paper (abbreviations IGN, HBV, PNZ — exact definitions unverified).
- **Highlighted niche findings:**
  - (immune cells; from infiltrating region to vascular regions; microglia decrease, macrophages and lymphoid cells increase).
  - (myeloid; hypoxic niches; only macrophages remain, with a hypoxic myeloid state).
  - (tumor cell; pseudopalisades; mesenchymal-hypoxic and NPC-like tumor states).
  - (oligodendrocyte; a distinct population restricted to tumor core and perivascular regions; depleted in hypoxic regions; MAG used for protein validation).
  - (endothelial, perivascular and fibroblast-like states; vascular niches; genes not captured).
- **Caveats:** 348 genes; 4 patients for Xenium; published 2026, so little independent reuse yet.

## A13. Harwood et al. 2024 — glioblastoma core vs infiltrated brain

- **Citation:** Harwood DSL, Pedersen V, et al. "Glioblastoma cells increase expression of notch signaling and synaptic genes within infiltrated brain tissue." Nat Commun 2024. DOI 10.1038/s41467-024-52167-y. PMID 39251578. PMC11385527.
- **Platform / panel:** CosMx 960-plex; GeoMx.
- **Cells / samples:** 11 grade-4 gliomas (10 IDH-wildtype GBM, 1 IDH-mutant astrocytoma). Cell count unverified.
- **Data:** Zenodo 10.5281/zenodo.10521687 (open, CC-BY; `Cosmx.zip` 6.4 GB). Code on request only.
- **Highlighted niche findings:**
  - (malignant cell, MES-like; tumor core, regions with hypoxia and microvascular proliferation; correlated with macrophages and vascular cells).
  - (malignant cell, NPC-like; with proliferating cells; DLL1, DLL3).
  - (malignant cell; infiltrated brain parenchyma vs core; notch signaling and synaptic / neurodevelopmental genes up).
- **Caveats:** few neuronal genes on the 960 panel (authors note this limits the infiltration finding in CosMx).

## A14. Moffet et al. 2023 — high-grade glioma domains

- **Citation:** Moffet JJD, Fatunla OE, Freytag S, et al. "Spatial architecture of high-grade glioma reveals tumor heterogeneity within distinct domains." Neurooncol Adv 2023. DOI 10.1093/noajnl/vdad142. PMID 38077210. PMC10699851.
- **Platform / panel:** GeoMx, CosMx, Xenium, Visium. Panel sizes unverified.
- **Cells / samples:** CosMx sample GBM-1: 11,269 cells. Xenium sample GBM-4: 133,548 cells. Patient count unverified.
- **Data:** CosMx and Xenium at Mendeley Data 10.17632/wc8tmdmsxm.2 (stated publicly accessible); GeoMx GSE232469. Code: https://github.com/SaskiaFreytag/spatial_brain_cancer/.
- **Highlighted niche findings:**
  - (tumor cell resembling normal glia; niche with microglia).
  - (mesenchymal tumor cell; niche with monocytes).
- **Caveats:** small; described by the authors as a primary study.

## A15. Denisenko et al. 2024 — ovarian cancer subclones

- **Citation:** Denisenko E, de Kock L, et al. "Spatial transcriptomics reveals discrete tumour microenvironments and autocrine loops within ovarian cancer subclones." Nat Commun 2024. DOI 10.1038/s41467-024-47271-y. PMID 38570491. PMC10991508.
- **Platform / panel:** Visium (main), CosMx on one sample. CosMx panel size unverified.
- **Cells / samples:** CosMx: 39,939 segmented cells, 26,895 after QC (Cellpose re-segmentation), one tumor.
- **Data:** CosMx data and notebooks on Zenodo https://zenodo.org/records/10048057 (open, CC-BY; `SP5_Run5452_S2.tar` 1.8 GB plus annotation and neighbor-analysis notebooks). scRNA + Visium: GSE211956. Low-pass WGS: dbGaP phs003561.
- **Highlighted niche findings:**
  - (tumor subclones defined by copy number; spatially separate; each associates with different immune, fibroblast and endothelial neighbors; 155 genes differ between the two CosMx tumor clusters; subclone-specific autocrine ligand–receptor loops).
- **Caveats:** single CosMx sample; subclones were called on Visium and matched to CosMx clusters.

## A16. Soupir et al. 2024 — clear-cell renal carcinoma after immunotherapy

- **Citation:** Soupir AC, Hayes MT, Peak TC, et al. "Increased spatial coupling of integrin and collagen IV in the immunoresistant clear-cell renal-cell carcinoma tumor microenvironment." Genome Biol 2024. DOI 10.1186/s13059-024-03435-z. PMID 39639369. PMC11622564.
- **Platform / panel:** CosMx SMI (panel size unverified).
- **Cells / samples:** 21 patients (18 tumor and 21 stroma samples); fields of view with 930–6,090 cells each (median 2,969). Total cell count unverified.
- **Data:** Zenodo https://zenodo.org/records/12730227 (open, CC-BY; `seurat_object.Rds` 544 MB). Multiplex IF: https://zenodo.org/records/13890928. Code: https://github.com/FridleyLab/ccRCC_CosMx_SMI_2023.
- **Highlighted niche findings:**
  - (CD8 T cell, neutrophil; stroma of immunotherapy-exposed tumors; more abundant than in untreated).
  - (tumor cell; immunotherapy-exposed; YES1 up).
  - (fibroblast, tumor, endothelium; stroma after immunotherapy; COL4A1–ITGAV spatial autocorrelation higher; EMT pathway spatially enriched).
- **Caveats:** field-of-view sampling; treated and untreated are different patients; malignant-cell calling by a LASSO model (97.5% / 69.5% accuracy on external data).

## A17. Dai et al. 2025 — diffuse large B-cell lymphoma niches

- **Citation:** Dai Y, Kizhakeyil A, et al. "Multi-modal spatial characterization of tumor immune microenvironments identifies targetable inflammatory niches in diffuse large B cell lymphoma." Nat Genet 57:2715–2727 (2025). DOI 10.1038/s41588-025-02353-5. PMID 41120574. PMC12597830.
- **Platform / panel:** CosMx; paper text says 1K panel (949 probe sets) on six tissue microarrays; plus spatial proteomics.
- **Cells / samples:** 78 large B-cell lymphomas + 5 controls (4 tonsil, 1 lymph node). Cell count unverified.
- **Data:** GEO GSE289194 (83 samples; CosMx flat files per slide: `exprMat`, `metadata`, `tx`, `polygons`, `fov_positions`). Open. WES / RNA-seq: EGA EGAS50000001146 (controlled). Code: https://github.com/Coolgenome/Lymphoma-spatial.
- **Labels deposited:** vendor metadata files; author cell-state / niche labels unverified.
- **Highlighted niche findings:**
  - Seven cellular niches with niche-specific T-cell and tumor B-cell phenotypes (names not captured — unverified).
  - (T cell; "diffuse" niches where immune cells intermix with tumor B cells, abundant in lymphomas from immune-privileged sites; activation and effector programs).
- **Caveats:** the GEO series title reads "6K-plex RNA CosMx data from DLBCL sections" while the paper text I read says 1K panel — check which panel the deposit holds. TMA cores.

## A18. Pei et al. 2025 — metastatic pancreatic cancer

- **Citation:** Pei G, Min J, Rajapakshe KI, et al. "Spatial mapping of transcriptomic plasticity in metastatic pancreatic cancer." Nature 2025. DOI 10.1038/s41586-025-08927-x. PMID 40269162. PMC13242257.
- **Platform / panel:** mainly standard Visium (out of scope). CosMx 1,000-plex on a subset.
- **Cells / samples:** CosMx: 84 fields, 82,348 cells, primary tumors and liver metastases from 3 patients (text is inconsistent: 5 vs 7 samples).
- **Data:** GEO GSE277783 (SuperSeries); CosMx sub-series GSE277782 (7 samples; flat files, cell-label and compartment-label images, `GSE277782_Meta.data_CoxMx.csv.gz`, SCT-normalized matrix); Visium GSE274557. Open. Code: https://github.com/Coolgenome/PDAC.
- **Highlighted niche findings (mostly from Visium, CosMx used as support):**
  - (tumor cell, basal-like; tumor core; SLC2A1, S100A2, FSCN1, FAM83A, KRT6A, KRT17, KRT16; TGFB1 correlates).
  - (myofibroblastic CAF; band at the juxtalesional zone next to basal-like tumor).
  - (antigen-presenting CAF; almost only in "intermediate"-state tumor beds).
  - (macrophage, angiogenic; basal tumor beds).
  - (plasma cell; excluded from tumor beds; CXCL12 on CAFs, CXCR4 on plasma cells).
- **Caveats:** niche claims are spot-level; CosMx part is small.

## A19. Naara et al. 2026 — skin cancer in immunosuppressed patients

- **Citation:** Naara S, Kochat V, Rao X, et al. "Spatial biology reveals altered macrophage states in immunosuppressed non-melanoma skin cancer." Cell 2026. DOI 10.1016/j.cell.2026.07.031. PMID 42556334. PMC13637808.
- **Platform / panel:** Xenium, custom 350-gene panel; also spatial ATAC, multiplex IF, scRNA-seq.
- **Cells / samples:** Xenium: 81 TMA cores from 45 cutaneous SCC patients. Cell count unverified.
- **Data:** GEO GSE306130 (Xenium; 14 samples; 95 GB). Other GEO: GSE316922 (scRNA), GSE318638 (TCR), GSE306129 (spatial ATAC), GSE308361 (multiome). Xenium maps and H&E on figshare (article 30296713); IF on Zenodo 20561071. Open. (Accessions read via page summary.)
- **Highlighted niche findings:**
  - Six macrophage states: inflammatory (IL1B, CXCL8), ECM-degrading (MMP9, SPARC), lipid-associated (APOC1, APOE, LPL), proliferating, interferon (CXCL9, CXCL10), resident-like (CD163, MS4A7, MRC1).
  - (macrophage; intratumoral niche; ECM-degrading state dominates; lipid-associated state enriched in immunocompetent patients).
  - (macrophage; CD8-rich niches; resident-like macrophages reduced in immunosuppressed patients).
- **Caveats:** many contrasts are trends; few immune cells per core; 350 genes.

## A20. Ji et al. 2026 — distal cholangiocarcinoma, perineural invasion

- **Citation:** Ji F, Chen H, Li H, et al. "A subcellular spatial atlas illuminates the microenvironmental remodeling of perineural invasion in distal cholangiocarcinoma." J Hematol Oncol 2026. DOI 10.1186/s13045-025-01773-4. PMID 41508044. PMC12784525.
- **Platform / panel:** Xenium 5K (>5,000 genes).
- **Cells / samples:** 354,982 cells; 9 patients on a tissue microarray; 20 cell types.
- **Data:** figshare, https://figshare.com/articles/dataset/Spatially_resolved_profiling_of_human_distal_cholangiocarcinoma_tissues_with_low_high_neural_invasion_status/30193333 (not opened). scRNA: ScienceDB 10.57760/sciencedb.18768.
- **Highlighted niche findings:**
  - (matrix-producing CAF + macrophage clusters; perineural-invasion niche; MMP14, SULF1, CTHRC1, THBS2).
  - (tumor cell – Schwann cell contact; LAMB3–DAG1).
  - (arteries; preferentially near Schwann cells).
  - Perineural-invasion-high tumors: more Schwann cells, cDC2, M2-like macrophages, CAFs, B/plasma cells; fewer exhausted CD8 T cells.
- **Caveats:** TMA; 9 patients.

## A21. Jones et al. 2026 — mouse lung adenocarcinoma with lineage tracing

- **Citation:** Jones MG, Sun D, Min KHJ, et al. "Spatiotemporal lineage tracing reveals the dynamic spatial architecture of tumor growth and metastasis." Nat Genet 2026. DOI 10.1038/s41588-026-02739-z. PMID 42687033. (Findings read from the preprint, PMC11526908.)
- **Platform / panel:** Slide-seqV2 (44 arrays, ~10 µm beads) and Slide-tags (5 arrays, single nuclei), whole transcriptome, with Cas9 lineage barcodes.
- **Species / model:** mouse, Kras G12D; Trp53-null lung adenocarcinoma (KP-Tracer); >100 tumors.
- **Data:** Zenodo record 19771805 "Processed data for study …" (open, CC-BY; `KPSpatial_Data.tar.gz` 6.1 GB). Code: Zenodo 21263891. GEO accession unverified.
- **Labels deposited:** unverified; the paper defines spatial "communities".
- **Highlighted niche findings:**
  - (tumor cell; hypoxic tumor interior; Slc2a1; an EMT community with Vim, Hmga2; early alveolar-like cells stay at the periphery).
  - (macrophage; near high-fitness, expanding subclones; Arg1+, with Egln3, Fcgr2b, Mrc1; Spp1 also named).
  - (fibroblast, myofibroblast-like; near expanding subclones; Postn, Vcan, Fndc1, Cald1, Vegfa).
  - (metastasis-seeding subclone; niche with more EMT and hypoxia, TGFβ and fibrosis genes; metastases have Col1a1, Col12a1 up).
  - A tumor state with neuronal genes (Piezo2, Robo1).
- **Caveats:** most data are 10 µm beads (multi-cell); only 5 Slide-tags arrays are true single-nucleus; hypoxia preceding Arg1+ cells was shown by protein staining.

## A22. Koblan et al. 2025 — PEtracer with MERFISH, mouse 4T1 metastases

- **Citation:** Koblan LW, Yost KE, Zheng P, et al. "High-resolution spatial mapping of cell state and lineage dynamics in vivo with PEtracer." Science 2025. DOI 10.1126/science.adx3800. PMID 40705858. PMC12766569.
- **Platform / panel:** MERFISH with imaging-based lineage readout; custom panel designed from 4T1 scRNA-seq (size unverified).
- **Species / model:** mouse, 4T1 syngeneic breast cancer; primary tumor, lung and liver metastases.
- **Data:** figshare 10.6084/m9.figshare.28473866 (MERFISH and lineage reconstructions); scRNA GSE290975; SRA PRJNA1231108. Code: https://github.com/jweissmanlab/PEtracer-2025.
- **Highlighted niche findings:** "distinct modules of cell-intrinsic and cell-extrinsic factors that coordinate tumor growth"; cell-type densities as a function of distance to the lung–tumor interface. Specific (cell type, niche, gene) triples: **unverified** (not captured).
- **Caveats:** method paper; tumor cell line model.

## A23. Zhu et al. 2025 — lung adenocarcinoma precursors (mouse Xenium 5K)

- **Citation:** Zhu B, Chen P, Aminu M, et al. "Spatial and multiomics analysis of human and mouse lung adenocarcinoma precursors reveals TIM-3 as a putative target for precancer interception." Cancer Cell 2025. DOI 10.1016/j.ccell.2025.04.003. PMID 40345189. PMC12151776.
- **Platform / panel:** human data are imaging mass cytometry (out of scope). Mouse: Xenium 5K, 1,407,893 cells, 12 mice (anti-TIM-3 vs control); also mouse Visium.
- **Data:** Synapse syn54951674 (Xenium 5K: syn63942456; Visium: syn61842020). Mouse scRNA: GSE293720.
- **Findings:** (macrophage, dendritic cell; precancer lesions; Havcr2 / TIM-3 high; Ceacam1 on epithelium as candidate ligand). After anti-TIM-3: fewer macrophages, more cDCs and antigen presentation, more T-cell activation. Niche-specific states are weak here.
- **Caveats:** Xenium arm is a treatment comparison, 6 mice per arm.

---

# B. Published, single-cell resolution, but data restricted, controlled, or location unverified

## B1. Seo et al. 2025 — residual breast cancer after chemotherapy

- **Citation:** Seo ES, Park S, Cho EY, et al. "Spatial and genomic profiling of residual breast cancer after neoadjuvant chemotherapy unveil divergent fates for each breast cancer subtype." Cell Rep Med 2025. DOI 10.1016/j.xcrm.2025.102164. PMID 40482645. PMC12208320.
- **Platform / panel:** CosMx 1,000-plex (88 fields, 15 triple-negative patients, 116,193 cells) and 6,000-plex (121 fields, 16 non-triple-negative samples, 109,629 cells).
- **Data:** Zenodo 10.5281/zenodo.14039854 — record is **access: restricted** (no public files as of 2026-11-28). Raw sequencing SRA PRJNA1256162. Code: https://github.com/SGIlabes/CosMx-BRCA-.
- **Highlighted niche findings:**
  - (macrophage, CXCL9+; next to CD8 T cells; chemokine and interferon-γ signaling; favorable outcome in triple-negative disease).
  - (macrophage, SPP1+; next to cancer cells; hypoxia signaling; poor outcome).
  - (cancer cell, basal-like; proximity to scarce immune cells in non-triple-negative disease; prognosis).
- **Why it matters:** direct SPP1 vs CXCL9 macrophage-by-neighbor positive control, 8 myeloid subtypes. Access request needed.

## B2. Mebane et al. 2025 — triple-negative breast cancer with tertiary lymphoid structures

- **Citation:** Mebane RH, Noel T, Ing N, et al. "Spatial transcriptomic analysis of immune checkpoint blockade response in triple negative breast cancers with tertiary lymphoid structures." iScience 2025. DOI 10.1016/j.isci.2025.112808. PMID 40599321. PMC12209978.
- **Platform / panel:** CosMx, ~1,000 genes. 651,683 cells (average 427 molecules, 193 genes per cell). 4 patients, biopsies at baseline, after pembrolizumab, and after pembrolizumab + radiation.
- **Data:** Zenodo 10.5281/zenodo.14963458 — **access: restricted**. Code: https://github.com/KnottLab/pembro-cosmx-iScience2025.
- **Highlighted niche findings:**
  - Niches include myofibroblastic-CAF-dominated niches (one with macrophages, one with inflammatory CAFs), a malignant niche (4), a normal epithelium niche (5), and a B/T-cell niche (7) taken as tertiary lymphoid structure, split into B and T zones.
  - (macrophage, CXCL9+; tumor beds of initially non-infiltrated tumors after pembrolizumab).
  - (T cell; trajectory from lymphoid structure to tumor bed; CXCL9-associated receptor expression — details unverified).
- **Related:** same group's earlier cohort is cited as GSE246613 (not checked).

## B3. Zhang et al. 2026 — small-cell lung cancer primary vs lymph-node metastasis

- **Citation:** Zhang Z, Wu D, Chen R, et al. "Single-cell spatial transcriptomics reveals tumor microenvironment heterogeneity in primary and lymph node-metastatic small cell lung cancer." Cell Rep Med 2026. DOI 10.1016/j.xcrm.2026.102713. PMID 41916294. PMC13130650.
- **Platform / panel:** CosMx 1,000-gene; >600,000 cells; 105 TMA samples from 75 patients.
- **Data:** Zenodo 10.5281/zenodo.15104582 — **access: restricted**. Code: https://github.com/ZhoulabCPH/SCLC-LNM-SMI.git.
- **Findings:** three metastasis-enriched malignant subclusters (metabolic, angiogenic) linked to immune exclusion; (endothelial + cytotoxic T cell; perivascular niche in metastasis); a "pan-immune hotspot" neighborhood that predicts survival.

## B4. Lee et al. 2026 — cutaneous SCC, PD-1 blockade response niches

- **Citation:** Lee MY, Sherman AR, et al. "Single-cell spatial transcriptomics uncovers niches that govern response to PD-1/PD-L1 blockade in cutaneous squamous cell carcinoma." J Immunother Cancer 2026. DOI 10.1136/jitc-2025-014067. PMID 41617396. PMC12863322.
- **Platform / panel:** CosMx 1,000-plex; 254,617 cells; two TMAs of 1.7 mm cores; 27 patients; pre-treatment, after 1 dose, after 3–4 doses.
- **Data:** statement says "available in a public, open access repository" with no accession. GSE289745 appears in the text, but that GEO series is titled "Cancer-induced nerve injury promotes resistance to anti-PD-1 therapy [Spatial Transcriptomics]" (PMID 40836096, 11 samples) — a different paper, possibly the same TMAs. **Location unverified.**
- **Highlighted niche findings:** six niches. Responder-enriched: high antigen presentation niche, B/plasma-cell niche (a third responder niche name was cut off). Non-responder-enriched: proliferative keratinocyte niche, low-antigen-presentation myeloid niche, fibroblast-rich EMT niche. Each niche has its own gene co-expression modules.

## B5. Storrs et al. 2026 — breast and prostate precancer-to-cancer transition (HTAN WUSTL)

- **Citation:** Storrs E, Mo CK, Chou WH, et al. "Spatial Mapping of the Precancer-to-Cancer Transition in Breast and Prostate." Cancer Discov 2026. DOI 10.1158/2159-8290.cd-26-0012. PMID 41997105. PMC13531001.
- **Platform / panel:** Xenium (including Prime 5K, 5,001 genes + 100 custom), CODEX, Visium HD, CosMx; serial sections for 3D.
- **Data:** HTAN portal (HTAN WUSTL atlas), processed data open; raw via dbGaP phs002371. Code: https://github.com/estorrs/3d-analysis.
- **Findings:** (macrophage; along DCIS-to-invasive transitions in non-triple-negative breast cancer; SPP1+ and MS4A6A+ populations distinguish morphologic regions). (prostate tumor epithelium; along invasive progression; GDF15, ALDH1A3, ANPEP, FASN up). Loss of the basal / myoepithelial boundary layer as the structural landmark.
- **Caveats:** sample and cell counts unverified; file formats on the portal unverified.

## B6. Takano et al. 2024 — lung adenocarcinoma development

- **Citation:** Takano Y, Suzuki J, Nomura K, et al. "Spatially resolved gene expression profiling of tumor microenvironment reveals key steps of lung adenocarcinoma development." Nat Commun 2024. DOI 10.1038/s41467-024-54671-7. PMID 39639005. PMC11621540.
- **Platform / panel:** Visium on 30 patients plus Xenium on selected sections (average 264,710 cells per section; panel unverified); PhenoCycler protein.
- **Data:** Japanese Genotype-phenotype Archive JGAS000613 and JGAS000677 — **controlled access**.
- **Findings:** tumor-cell phenotype changes at the non-invasive → invasive step coincide with changes in adjacent immune cells; tumor cells induce programs to "break through the immune cell barrier"; in one case, cells other than CAFs express invasion genes in the invasive area.

## B7. Prawira et al. 2025 — steatotic-liver-disease HCC

- **Citation:** Prawira A, Xu H, Mei Y, et al. "Targeting Treg–fibroblast interaction to enhance immunotherapy in steatotic liver disease-related hepatocellular carcinoma." Gut 2025. DOI 10.1136/gutjnl-2025-335084. PMID 40695620. PMC12703262.
- **Platform / panel:** CosMx 1,000-plex (Human Universal Cell Characterisation panel) and Visium; 22 steatotic and 31 non-steatotic HCC across all assays.
- **Data:** "public, open access repository" without a clear accession for CosMx; EGAS50000001034 appears in the text (role unverified). **Location unverified.**
- **Findings:** (Treg + CAF; steatotic HCC; Treg–fibroblast interaction as the immunosuppressive unit; lipid metabolism changes in both).

## B8. Li et al. 2024 — early esophageal squamous cell carcinoma

- **Citation:** Li R, Li N, Yang Q, et al. "Spatial transcriptome profiling identifies DTX3L and BST2 as key biomarkers in esophageal squamous cell carcinoma tumorigenesis." Genome Med 2024. DOI 10.1186/s13073-024-01422-4. PMID 39696540. PMC11657267.
- **Platform:** GeoMx on 11 patients; CosMx on 4 more pT1 patients.
- **Data:** GSA-Human HRA008867 — registration / request needed.
- **Findings:** epithelial changes across normal → dysplasia → cancer regions (DTX3L, BST2). Niche-state content weak.

## B9. Cho et al. 2026 — pan-cancer tertiary lymphoid structure atlas (supporting literature)

- **Citation:** Cho KS, Liu Y, Pei G, Chen et al. "Pan-cancer spatial atlas of tertiary lymphoid structures." Science 2026. DOI 10.1126/science.adz2742. PMID 42207882. PMC13656019.
- **Platform:** mostly standard Visium (340 samples, 255 individuals, 12 cancer types; 695 structures); Xenium Prime 5K only for in-house lung adenocarcinoma; protein imaging.
- **Data:** unverified (accessions in a supplementary table).
- **Why listed:** reference for what cell states are expected inside lymphoid structures by maturation stage (early / primary-follicle-like / secondary-follicle-like) and location (intra-, peri-, distal-tumoral).
  - (T cell; mature structures; Tfh markers CD4, ICOS, PD-1; also FOXP3, IL2RA, PDCD1, CTLA4, TIGIT, LAG3, HAVCR2).
  - (B / plasma; mature structures; PRDM1, XBP1, SDC1, CD38; IL10+ regulatory-B-like cells in lung adenocarcinoma).
  - (myeloid; rising with maturation; CCL2, CCL4, CXCL16, IL10, IL6; dendritic markers CD1C, CD86, LAMP3).
  - (tumor cell; near intratumoral structures; interferon, MHC-II high; MYC, EMT, G2/M, KRAS programs rise with distance).

---

# C. Near-single-cell platforms (Slide-seq beads, Stereo-seq at bin50) — use with care

## C1. Biermann et al. 2022 — melanoma brain metastasis

- **Citation:** Biermann J, Melms JC, Amin AD, et al. "Dissecting the treatment-naive ecosystem of human melanoma brain metastasis." Cell 2022. DOI 10.1016/j.cell.2022.06.007. PMID 35803246. PMC9677434.
- **Platform:** Slide-seqV2 (10 µm beads), whole transcriptome. 16 sections (11 brain metastases, 5 extracranial) from tumors also profiled by snRNA-seq.
- **Data:** GEO GSE185386 (SuperSeries of GSE200215, GSE200217, GSE200218, GSE200278, GSE205033; 101 samples; 19 GB). Raw human data in dbGaP. Code: https://github.com/IzarLab/Melanoma_Brain_Metastasis.
- **Findings:** (plasma cell; lymphoid aggregates with restricted IGHV/IGLV usage). (cancer cell; regions with MHC / antigen-presentation genes reciprocal to TIMP1 regions). (interferon niche; ISG15, IFI27, CXCL9 restricted to specific areas). (cancer cell; spatially separated oxidative-phosphorylation vs glycolysis programs).
- **Caveats:** beads mix cells; deconvolution (RCTD) required.

## C2. Liu et al. 2022 — Slide-TCR-seq (renal cell carcinoma, melanoma)

- **Citation:** Liu S, Iorgulescu JB, Li S, et al. "Spatial maps of T cell receptors and transcriptomes reveal distinct immune niches and interactions in the adaptive immune response." Immunity 2022. DOI 10.1016/j.immuni.2022.09.002. PMID 36223726. PMC9745674.
- **Platform:** Slide-seqV2 with targeted TCR capture. One clear-cell RCC patient (pre-treatment primary, post-PD-1 lung metastasis); one melanoma lymph-node metastasis; plus tonsil, lymph node, mouse spleen.
- **Data:** Single Cell Portal SCP1348; CELLxGENE collection 02b01703-bf1b-48de-b99a-23bef8cccc81. Open. Code: https://github.com/soph-liu/Slide-TCR-seq.
- **Findings:** (T-cell clonotypes; tumor interior vs boundary in RCC; some clonotypes show lower checkpoint-related expression deeper in tumor; CXCL9 marks the boundary niche). (melanoma: CD4 / Tfh-like, less expanded T cells in tertiary lymphoid structures; expanded exhausted CD8 T cells infiltrate tumor). (one expanded clone confined to a tumor lobe; GZMB, STAT3 up; neighboring monocytes CXCL10 up).
- **Caveats:** beads; TCR recovery 26% (β) / 65% (α) of T-cell beads; two patients.

## C3. Hirz et al. 2023 — prostate cancer

- **Citation:** Hirz T, Mei S, Sarkar H, et al. "Dissecting the immune suppressive human prostate tumor microenvironment via integrated single-cell and spatial transcriptomic analyses." Nat Commun 2023. DOI 10.1038/s41467-023-36325-2. PMID 36750562. PMC9905093.
- **Platform:** scRNA-seq (179,359 cells, 39 samples) + Slide-seqV2 pucks from healthy, adjacent-normal and tumor tissue (count unverified).
- **Data:** GEO GSE181294 (scRNA). Slide-seq location unverified (a Zenodo record 7526696 is cited in the text).
- **Findings:** tumor-context-dependent expression changes in non-malignant cells (an endothelial example is shown after correcting for tumor-marker admixture); suppressive myeloid cells and exhausted T cells; high stromal angiogenic activity. Specific triples unverified.

## C4. Avraham-Davidi et al. 2025 — colorectal cancer multicellular units (mouse + human)

- **Citation:** Avraham-Davidi I, Mages S, et al. "Spatially defined multicellular functional units in colorectal cancer revealed from single cell and spatial transcriptomics." eLife 2025. DOI 10.7554/elife.104815. PMID 41384492. PMC12700527.
- **Platform:** Slide-seqV2. Mouse: normal colon and Apc / Kras / Trp53-type dysplastic lesions, 10 pucks, 221,936 beads. Human Slide-seq also generated.
- **Data:** Single Cell Portal SCP1891; GEO GSE260801 with `GSE260801_slideseq.h5ad.gz` (339 MB) and `GSE260801_scRNAseq.h5ad.gz`. Open.
- **Findings:** dysplastic epithelium activates stem-like, Wnt, angiogenesis, inflammation and interferon programs; spatial regions ("functional units") combine specific epithelial programs with specific stromal / immune cells. Exact region names and gene lists unverified.

## C5. Wu et al. 2023 — liver cancer invasive zone

- **Citation:** Wu L, Yan J, Bai Y, et al. "An invasive zone in human liver cancer identified by Stereo-seq promotes hepatocyte–tumor cell crosstalk, local immunosuppression and tumor progression." Cell Res 2023. DOI 10.1038/s41422-023-00831-1. PMID 37337030. PMC10397313.
- **Platform:** Stereo-seq analyzed at bin50 (25 µm pseudo-spots, "approximately one cell"). 98 slides from 53 samples, 21 patients (HCC and intrahepatic cholangiocarcinoma); scRNA-seq of 33,111 cells.
- **Data:** CNGB CNSA CNP0002199; China Human Genetic Resources record 2022BAT2001 (stated open; access procedure unverified).
- **Findings:** (hepatocyte, damaged, "Hep1"; within 250 µm of the tumor border on the non-tumor side; SAA1, SAA2 high, driven by JAK–STAT3 after CXCL6 from tumor cells). (macrophage; recruited to the border, M2-polarized). A 500 µm-wide "invasive zone" with immunosuppression and metabolic reprogramming.
- **Caveats:** not cell-segmented; raw data would need re-binning to cells.

## C6. Zhang et al. 2024 — CCL19+ fibroblasts and tertiary lymphoid structures in colorectal liver metastasis

- **Citation:** Zhang Y, Liu G, Zeng Q, et al. "CCL19-producing fibroblasts promote tertiary lymphoid structure formation enhancing anti-tumor IgG response in colorectal cancer liver metastasis." Cancer Cell 42:1370–1385 (2024). DOI 10.1016/j.ccell.2024.07.006. PMID 39137726. (Not open access; details from search summary and NGDC records — treat as unverified.)
- **Platform:** Stereo-seq (10 patients) + scRNA-seq (14 patients). Resolution used: unverified.
- **Data:** NGDC OMIX006673 (controlled access), BioProject PRJCA026987, GSA-Human HRA008128; IF images on Mendeley 10.17632/t3x89f6724.1.
- **Findings:** (fibroblast; inside lymphoid structures; CCL19). (plasma cell; structure-positive tumors have IgG+ plasma cells, structure-negative tumors IgA+).

## C7. Feng et al. 2024 — colorectal tumor–stroma boundary and immunotherapy

- **Citation:** Feng Y, Ma W, Zang Y, et al. "Spatially organized tumor-stroma boundary determines the efficacy of immunotherapy in colorectal cancer patients." Nat Commun 2024. DOI 10.1038/s41467-024-54710-3. PMID 39592630. PMC11599708.
- **Platform:** Stereo-seq at bin level (authors state single-cell bins had too few genes); 205,362 bins; 16 samples from 15 patients; scRNA 27,154 cells.
- **Data:** processed matrices on STOmicsDB STT0000036; raw at GSA-Human HRA005647 / PRJCA020107.
- **Labels:** paper defines tumor, tumor–stroma boundary, stroma, immune aggregate regions.
- **Findings:** (dendritic cell LAMP3+ and T cell CXCL13+; boundary of immunotherapy-responsive tumors). (CAF, CXCL14+; boundary of non-responsive tumors; extracellular matrix remodeling as a barrier).

## C8. Wang et al. 2025 — breast cancer venular niche

- **Citation:** Wang X, Wang Z, Liao Q, et al. "Spatially resolved atlas of breast cancer uncovers intercellular machinery of venular niche governing lymphocyte extravasation." Nat Commun 2025. DOI 10.1038/s41467-025-58511-0. PMID 40199901. PMC11978809.
- **Platform:** Stereo-seq, bin50 and bin200; 30 primary tumors and metastatic lymph nodes.
- **Data:** OMIX004167 and CNGB CNP0004319 — raw data **controlled access**.
- **Findings:** (venular smooth muscle cell; venular niche; CCL21, CCL19). (endothelial cell; venular niche; ACKR1). Together they promote lymphocyte entry; niche abundance tracks infiltration and outcome.

## C9. Cheng et al. 2025 — HCC stromal archetypes

- **Citation:** Cheng Y, Chen X, Feng L, et al. "Stromal architecture and fibroblast subpopulations with opposing effects on outcomes in hepatocellular carcinoma." Cell Discov 2025. DOI 10.1038/s41421-024-00747-z. PMID 39870619. PMC11772884.
- **Platform:** Stereo-seq with a single-cell segmentation workflow (nuclei from ssDNA stain, boundaries from RNA) and bin50 (2,091,321 bin50, ~1,020 genes each); paired sc/snRNA and ATAC; spatial proteomics.
- **Data:** NODE OEP004110; CNGB CNP0004214 (access terms unverified).
- **Findings:** (CAF, FAP+; intratumoral "inflammatory hub" next to PDCD1+ CD8 T cells). (CAF, C7+; marginal "wound-healing hub" with SPP1+ macrophages). Opposite prognosis.

## C10. Ou et al. 2022 — cervical squamous cell carcinoma

- **Citation:** Ou Z, Lin S, Qiu J, et al. "Single-Nucleus RNA Sequencing and Spatial Transcriptomics Reveal the Immunological Microenvironment of Cervical Squamous Cell Carcinoma." Adv Sci 2022. DOI 10.1002/advs.202203040. PMID 35986392. PMC9561780.
- **Platform:** Stereo-seq (resolution used unverified) + snRNA-seq (67,003 nuclei, 5 patients).
- **Data:** CNGB CNP0002543 (Stereo-seq), CNP0002535 (snRNA).
- **Findings:** (NK cell CD56+, immature dendritic cell; hypermetabolic tumor areas). (eosinophil, immature B, Treg; hypometabolic tumor areas). (myofibroblastic CAF; ACTA2, POSTN; around tumor, limiting lymphocyte entry). LGALS9 and IDO1 as the suppressive genes raised in tumor areas.

---

# D. Benchmark datasets and vendor demos (data-rich, little niche biology)

## D1. Wang et al. 2025 — FFPE tissue-microarray benchmark

- **Citation:** Wang H, Huang R, Nelson J, et al. "Systematic benchmarking of imaging spatial transcriptomics platforms in FFPE tissues." Nat Commun 2025. DOI 10.1038/s41467-025-64990-y. PMID 41266321. PMC12635344.
- **Platforms:** Xenium (breast, lung, multi-tissue panels), MERSCOPE, CosMx 1k on serial TMA sections; 17 tumor and 16 normal tissue types; 5,017,397 cells, 394.6 M transcripts.
- **Data:** Zenodo 10.5281/zenodo.16848917 (open, CC-BY; `h5ad.zip` 743 MB, `cell_level.zip` 580 MB). Raw: GEO GSE308145, GSE308146, GSE308147, GSE308148. Viewer: https://broadinstitute.github.io/ist_benchmarking_showcase_portal/.
- **Use:** same cores on three platforms; 0.6 mm cores limit niche analysis.

## D2. Ren et al. 2025 — SPATCH benchmark

- **Citation:** Ren P, Zhang R, Wang Y, et al. "Systematic benchmarking of high-throughput subcellular spatial transcriptomics platforms across human tumors." Nat Commun 2025. DOI 10.1038/s41467-025-64292-3. PMID 41107232. PMC12534522.
- **Platforms:** Stereo-seq v1.3, Visium HD FFPE, CosMx 6K, Xenium 5K on serial sections of colon adenocarcinoma, hepatocellular carcinoma and ovarian cancer; adjacent CODEX protein; scRNA-seq on the same samples; 8.13 million cells; manual nuclear segmentation ground truth (72,405 cells).
- **Data:** http://spatch.pku-genomics.org/ (raw and processed, stated public); GSA HRA011129; BioImage Archive S-BIAD1900. Code: https://github.com/zenglab-pku/SPATCH.
- **Use:** best resource to test whether a niche-state finding holds across platforms on the same tissue, with protein as an independent check.

## D3. Cervilla et al. 2026 — six cancer types, five platforms

- **Citation:** Cervilla S, Grases D, Perez E, et al. "A technical comparison of spatial transcriptomics platforms across six cancer types." Genome Biol 2026. DOI 10.1186/s13059-026-03937-y. PMID 41526977. PMC12888464.
- **Platforms:** Visium v1, v2, Visium HD, Xenium multi-tissue, Xenium Prime 5K, CosMx. 5,809,890 Xenium cells; 667,916 CosMx cells.
- **Data:** Zenodo 18000256 (Xenium multi-tissue + 5K with segmentation: breast, lung, colorectal, ovarian, lymphoma; open, CC-BY) and Zenodo 20199229 (Xenium + CosMx; includes bladder; H&E images). Visium repository ID not captured. Code: https://github.com/scervilla/SpatialBenchmarking.

## D4. Ozirmak Lermi et al. 2025 — lung adenocarcinoma and mesothelioma

- **Citation:** Ozirmak Lermi N, Molina Ayala M, et al. "Comparison of imaging based single-cell resolution spatial transcriptomics profiling platforms using formalin-fixed paraffin-embedded tumor samples." Nat Commun 2025. DOI 10.1038/s41467-025-63414-1. PMID 41006245. PMC12474935.
- **Platforms:** CosMx, MERFISH, Xenium (289-plex lung panel; uni- and multimodal segmentation). Lung adenocarcinoma 22 patients (53 cores), pleural mesothelioma 22 patients (49 cores).
- **Data:** GEO GSE299786 (CosMx), GSE299886 (MERFISH), GSE300007 (Xenium). Code: https://github.com/KChen-lab/ST_Comparison.

## D5. Rademacher et al. 2025 — medulloblastoma cryosections

- **Citation:** Rademacher A, Huseynov A, et al. "Comparison of spatial transcriptomics technologies using tumor cryosections." Genome Biol 2025. DOI 10.1186/s13059-025-03624-4. PMID 40542418. PMC12180266.
- **Platforms:** RNAscope HiPlex, Molecular Cartography (106,403 cells), MERSCOPE (139,916 cells, 2 tumors), Xenium (345-gene panel), Visium. Medulloblastoma with extensive nodularity, a tumor with clear nodular vs internodular microanatomy.
- **Data:** BioImage Archive S-BIAD1093 (MERSCOPE, Xenium), S-BIAD825 / S-BIAD826; GEO GSE239854 (snRNA), GSE247736; Visium + Seurat objects on Zenodo.
- **Use:** built-in two-compartment anatomy (nodular = differentiated, internodular = proliferating) is a simple positive control.

## D6. Plummer et al. 2026 — Spatial Touchstone

- **Citation:** Plummer JT, Dezem FS, Cook DP, et al. "Standardized metrics for assessment and reproducibility of imaging-based spatial transcriptomics datasets." Nat Biotechnol 2026. DOI 10.1038/s41587-025-02811-9. PMID 41339526. PMC13368583.
- **Platforms:** Xenium and CosMx across sites; six tissue types (which are tumors: unverified); >8 million cells; 254 spatial profiles including public data.
- **Data:** GEO GSE277080; Zenodo community https://zenodo.org/communities/saha.

## D7. 10x Genomics Xenium Prime 5K demo datasets — no paper

- Human ovarian cancer (papillary serous carcinoma, stage III-B; matched single-cell FFPE dataset; re-analyzed Dec 2024 with Xenium Ranger v3.1): https://www.10xgenomics.com/datasets/xenium-prime-ffpe-human-ovarian-cancer
- Human prostate adenocarcinoma (development panel, 5,006 genes): https://www.10xgenomics.com/datasets/xenium-prime-ffpe-human-prostate
- Human skin, primary dermal melanoma: https://www.10xgenomics.com/datasets/xenium-prime-ffpe-human-skin
- Human breast cancer (stage II-A; 5K + 100 custom genes): https://www.10xgenomics.com/datasets/xenium-prime-ffpe-human-breast-cancer
- License CC BY 4.0 (search summary). Cell counts, formats: unverified (site returned HTTP 429 to direct fetches). Older Xenium v1 tumor demos (lung, pancreas, colon and others) exist but were not verified here.

## D8. 10x Genomics Visium HD demo datasets — no paper (except CRC = A3)

- Lung cancer, post-Xenium comparison: https://www.10xgenomics.com/datasets/visium-hd-cytassist-gene-expression-human-lung-cancer-post-xenium-expt
- 11 mm tissue array (invasive ductal breast carcinoma, colon adenocarcinoma, NSCLC): https://www.10xgenomics.com/datasets/visium-hd-cytassist-11mm-human-TA
- Breast cancer tissue microarray: https://www.10xgenomics.com/datasets/visium-hd-cytassist-11mm-human-breast-cancer-tma
- Brain cancer (oligodendroglioma): https://www.10xgenomics.com/datasets/visium-hd-cytassist-6p5mm-human-brain-cancer
- Colon cancer 6.5 mm: https://www.10xgenomics.com/datasets/visium-hd-cytassist-6p5mm-human-colon-cancer
- All from a search summary; whether each ships cell-segmented output (newer Space Ranger) is unverified.

## D9. Bruker (NanoString) CosMx demo datasets — no paper (except NSCLC = A1)

- Index: https://brukerspatialbiology.com/products/cosmx-spatial-molecular-imager/ffpe-dataset/
- Human liver, normal + hepatocellular carcinoma, 1,000-gene panel, one sample each: …/ffpe-dataset/human-liver-rna-ffpe-dataset/
- Human colon whole transcriptome (18,000+ genes); a search summary describes the sample as a stage IVA sigmoid adenocarcinoma: …/ffpe-dataset/cosmx-human-whole-transcriptome-colon-dataset/
- Human breast whole transcriptome, and breast RNA + 64-plex protein on the same slide: tumor status unverified.
- Human lymph node 6K, pancreas / kidney / skin / brain whole transcriptome: apparently non-tumor (pancreas page says normal tissue).
- Cell counts, formats, labels: unverified.

## D10. Vizgen MERSCOPE FFPE Human Immuno-oncology data release (2022) — no paper

- 16 MERFISH datasets, 8 tumor types (colon, liver, melanoma, ovarian, prostate, lung, breast, uterine), 500-gene immuno-oncology panel, ~9 million cells, ~4 billion transcripts (vendor page via search summary).
- https://info.vizgen.com/merscope-ffpe-solution ; access through a registration form.
- No annotations.

## D11. Bhuva et al. — NSCLC whole-transcriptome CosMx atlas (Zenodo, embargoed)

- Zenodo record 18870185, "A Single-Cell Spatially-Resolved Human Whole Transcriptome Atlas of Non-Small Cell Lung Cancer (NSCLC)", dated 2026-03-05, creators Bhuva DD, Tan CW, et al.
- 527 patient cores, ~750,000 cells, CosMx whole-transcriptome assay, R/Bioconductor SpatialExperiment object with cellular and nuclear counts (record description).
- **Access: embargoed**, license CC BY-NC 4.0. Associated paper: unverified.

---

## Cross-dataset notes for the method test

**Positive controls that recur across independent datasets**

| State contrast | Datasets reporting it |
|---|---|
| SPP1+ macrophage in tumor interior / hypoxic or EMT zone vs antigen-presenting, CXCL9/CXCL10+ or SELENOP+ macrophage in stroma / immune zone | A1, A3, A5, A7, B1, B5, C9, A21 (mouse: Arg1, Spp1) |
| CXCL9/10/11-high immune foci with stem-like or expanded CD8 T cells, CCL19+ fibroblasts, LAMP3+ dendritic cells | A3, A10, A11, C6, C7, B9 |
| Myofibroblastic CAF at the tumor edge vs inflammatory / antigen-presenting CAF elsewhere | A7, A8, A18, C9, C10, A20 |
| Tumor-cell EMT / mesenchymal / hypoxia state at core or invasive surface | A5, A7, A12, A13, A18, A21 |
| Tumor-cell interferon / MHC state next to T cells | A6, B9 (A9 reports a malignant state tied to T/NK infiltration; its genes are unverified here) |
| Tumor-cell state at a tissue boundary (cholesterol synthesis, notch / synaptic genes) | A5, A13 |

**Data access patterns found**

- Zenodo "restricted" records behind three CosMx papers that state the data are deposited (B1, B2, B3).
- Chinese Stereo-seq deposits (C5–C10) are mostly controlled or need a local application; C7 has processed matrices on STOmicsDB.
- Vendor demo pages blocked automated fetches, so their cell counts and formats are unverified.
