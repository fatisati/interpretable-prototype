# Single-cell-resolution spatial transcriptomics catalog: brain, aging, development, whole-transcriptome platforms

Compiled 2026-11-28 from web searches and direct reads of paper full text (PMC), repository pages (Zenodo, Dryad, GEO, CNGB, NeMO) and vendor pages.

**How to read this file**

- A field marked **unverified** was not confirmed on a page I opened. Nothing here was filled in from memory alone; where a number came only from a search-result summary rather than the page itself, it is marked "(search summary)".
- "Verified from" at the end of each section says what was actually opened.
- Accessions are only given when seen on a paper, repository or GEO page. None are invented.
- Triples are written as (cell type; niche or neighbour; key genes).
- Out of scope and left out: standard Visium spots, protein-only imaging.

**Gaps found (searched, nothing that qualifies):** stroke / infarct border, spinal cord injury, muscle injury, skin wound, and organoid datasets at single-cell spatial resolution with a public deposit. Everything found for these was Visium-spot based or a review. See "Considered, not included" at the end.

## Summary table

Strength = how strongly the paper itself reports niche- or proximity-dependent cell states (strong / moderate / weak / none).

| # | Dataset | Platform | Genes | Cells | Samples | Open data? | Niche labels deposited? | Strength |
|---|---|---|---|---|---|---|---|---|
| 1 | Zeng 2023, TauPS2APP AD mouse | STARmap PLUS | 2,766 (+64 validation) | 72,165 | 8 sections, 8 mice | Yes (Zenodo, SCP) | Plaque position files yes; distance column unverified | Strong |
| 2 | Mallach & Zielonka 2024, App NL-G-F | CosMx 950-plex + Stereo-seq | 950 / whole transcriptome | unverified | CosMx 2 samples (84 FOV); Stereo-seq 5 samples | Yes (GEO) | unverified | Strong |
| 3 | Millet 2024, human AD APOE3/4 | Xenium | 266 | 494,376 | 6 donors | Yes (Zenodo) | Plaque stain images yes; labels unverified | Moderate |
| 4 | Johnston 2025, 5xFAD x Trem2 R47H | MERFISH | 300 | unverified | unverified | Yes (BIL path) | unverified | Strong |
| 5 | Saito 2025 preprint, 3 AD mouse models + human | Xenium custom | 433 mouse / 479 human | 797,255 mouse; 188,624 human | 12 mouse sections; 1 donor | unverified | unverified | Strong |
| 6 | SEA-AD MERFISH (Gabitto 2024) | MERFISH | 140 | >=349,941 | 27 donors, 69 sections | Yes (AWS) | Cortical depth/layer; no plaque distance | Weak |
| 7 | Wang 2025, human hippocampus AD | Stereo-seq | whole transcriptome | unverified | 6 donors (search summary) | unverified | unverified | Moderate |
| 8 | 10x TgCRND8 time course (no paper) | Xenium | 248 + 99 | unverified | 6 mice | Yes (10x, CC BY) | Plaque IF images; no labels | none (demo) |
| 9 | Kukanja 2024, EAE + human MS cord | ISS + Xenium | 239 / 266 | 499,978 mouse; 240,372 human | 14 mice; 2 donors | Yes (Zenodo) | Lesion compartments reported; in-file labels unverified | Strong |
| 10 | Feng 2025, chronic active MS lesions | MERFISH | unverified | unverified | unverified | unverified | unverified | Strong |
| 11 | Androvic 2023, LPC demyelination | MERFISH | 287 | unverified | 3 sections | Yes (GEO) | unverified | Strong |
| 12 | Allen 2023, aging frontal cortex/striatum | MERFISH | 416 | ~400k aging + ~350k LPS | 3-5 mice per age, 3 ages | Yes (CELLxGENE) | unverified | Strong |
| 13 | Sun 2025, lifespan + rejuvenation | MERFISH | 300 | ~4.2M total | ~44 mice | Yes (Zenodo) | region, subregion yes; proximity no | Strong |
| 14 | Tsai 2025, cerebellar aging | MERFISH | 500 | 991,315 | 12 mice | MERFISH deposit unverified | unverified | Strong |
| 15 | Kraft 2026, human striatum | Slide-tags | whole transcriptome | ~1.1M | 19 donors | Open per NeMO; download path unverified | unverified | Moderate |
| 16 | Berackey 2026, human basal ganglia | MERFISH + Stereo-seq | unverified | unverified | 4 donors, 9 sections | Yes (Dryad) | Yes (spatial modules, matrix/striosome) | unverified |
| 17 | Moffitt 2018, hypothalamic preoptic | MERFISH | 155 | ~1M | 36 mice (Bioconductor note) | Yes (Dryad) | unverified | Moderate |
| 18 | Zhang 2023, whole mouse brain | MERFISH | ~1,122 | ~9.3M (5.8M high confidence) | 4 mice, 245 sections | Yes (BIL, ABC Atlas, CELLxGENE) | CCF region yes | Moderate |
| 19 | Yao 2023, whole mouse brain | MERFISH | 500 | ~4.3M | 1 mouse, 59 sections | Yes (BIL, ABC Atlas) | CCF region yes | Weak |
| 20 | Shi 2023, mouse CNS incl. spinal cord | STARmap PLUS | 1,022 | 1.09M | 3 mice, 20 slices | Yes (SCP, Zenodo) | 106 molecular tissue regions reported | Weak |
| 21 | Fang 2022, human MTG/STG + mouse | MERFISH | 4,000 (and 250) | unverified | unverified | Yes (Dryad) | unverified | Moderate |
| 22 | Choi 2023, mouse retina | MERFISH | 368 and 500 | >390,000 | 21 sections (500-gene set) | Yes (Zenodo) | unverified | Weak |
| 23 | Lohoff 2022, mouse embryo E8.5 | seqFISH | 387 | 57,536 | 3 embryos | Yes (lab site, Bioconductor) | unverified | Moderate |
| 24 | Chen 2022, MOSTA | Stereo-seq (bin50 + cell-bin subset) | whole transcriptome | unverified | E9.5-E16.5, many sections | Yes (CNGB) | unverified | Weak |
| 25 | Wei 2022, axolotl telencephalon | Stereo-seq cell-bin | whole transcriptome | unverified | 6 dev stages, 7 regen stages | Yes (CNGB) | Annotation metadata yes | Strong |
| 26 | Qian 2025, human fetal cortex | MERFISH | 300 | >18M | 8 areas, 7 time points | Yes (Zenodo) | unverified | Moderate |
| 27 | Farah 2024, human fetal heart | MERFISH | 238 | ~250,000 | 13 PCW heart (3 replicates) + 15 PCW ventricle | Yes (Dryad) | unverified (communities reported) | Strong |
| 28 | Pan 2026, human embryo CS12-23 | Stereo-seq | whole transcriptome | unverified | 13 embryos, 77 sections | unverified | unverified | Weak |
| 29 | Xu 2024, mouse liver regeneration | Stereo-seq | whole transcriptome | unverified | unverified | Yes (CNGB, search summary) | unverified | Moderate |
| 30 | Cadinu 2024, mouse colitis | MERFISH | 940 | 1,348,582 | 15 mice, 52 slices | Yes (Dryad) | Yes (neighborhood labels) | Strong |
| 31 | Russell 2024, Slide-tags | Slide-tags | whole transcriptome | 839 to 17,441 per tissue | 6 tissues | Yes (SCP, GEO) | unverified | Moderate |
| 32 | Schott 2024, Open-ST | Open-ST | whole transcriptome | unverified | 27 GEO samples | Yes (GEO) | unverified | Moderate |
| 33 | Oliveira 2025, human CRC | Visium HD | whole transcriptome (probe) | unverified | unverified | Yes (10x, GEO) | unverified | Strong |
| 34 | 10x Xenium Prime 5K demos (no paper) | Xenium 5K | ~5,000 | 193k to 1.3M per dataset | 1 each | Yes (10x, CC BY) | No | none (demo) |
| 35 | 10x Visium HD mouse brain demos (no paper) | Visium HD | whole transcriptome | unverified | 1 each | Yes (10x, CC BY) | No | none (demo) |
| 36 | CosMx 6K human frontal cortex (no paper) | CosMx | 6,078 | >194,000 | 1 section | Yes (vendor page) | Cell types appear provided | none (demo) |
| 37 | CosMx WTX human hippocampus (no paper) | CosMx WTX | whole transcriptome | unverified | 1 donor | Yes (vendor page) | No | none (demo) |
| 38 | Vizgen mouse brain receptor map (no paper) | MERFISH | 483 | 734,696 | 9 slices | Yes (form) | No | none (demo) |

---

# Scope A: brain / neuro

## 1. Zeng 2023 — STARmap PLUS, TauPS2APP Alzheimer's mouse

- **Citation:** Zeng H et al. *Nat Neurosci* 2023;26(3):430-446. "Integrative in situ mapping of single-cell transcriptional states and tissue histopathology in a mouse model of Alzheimer's disease." DOI 10.1038/s41593-022-01251-x. PMID 36732642.
- **Platform / genes:** STARmap PLUS; 2,766 genes; separate 64-gene validation experiment.
- **Cells:** 72,165 after QC (38,788 TauPS2APP and 38,059 control imaged).
- **Samples:** 8 coronal sections from 8 male mice: 2 TauPS2APP + 2 control at 8 months, the same at 13 months. Validation: 1 mouse per group (4 mice).
- **Tissue / condition / species:** mouse brain (cortex, hippocampus, white matter); TauPS2APP vs non-transgenic littermates.
- **Data:** Zenodo 10.5281/zenodo.7332091 (open, CC BY 4.0, 16.5 GB): `expression_matrix_raw.csv`, `expression_matrix_normalized.csv`, `metadata.csv`, per-sample `spatial_*.csv`, per-sample `plaque_*.csv` (disease samples only), glia UMAP/diffusion-map CSVs, image zips. Also Single Cell Portal SCP1375. Code: github.com/wanglab-broad/mAD-analysis.
- **Format:** CSV + image zips. No h5ad.
- **Labels deposited:** cell type and subtype are expected in `metadata.csv` but the column list is **unverified**. Plaque positions are deposited as separate files, so distance-to-plaque can be recomputed. A ready-made distance column is **unverified**.
- **Matched data:** same-section protein: X-34 (Aβ plaque), AT8 (p-tau), GFAP (validation only). No matched scRNA-seq; subtypes were compared with published human AD snRNA-seq and 5xFAD astrocyte data.
- **Highlighted niche findings:**
  - (Microglia subtype Micro3, DAM-like; within 10 µm of plaque, >70% of microglia there; Cst7, Ctsb, Trem2, Apoe)
  - (Astrocyte subtype Astro3, DAA-like; 10-40 µm shell around plaque; Gfap, Vim, Ctsb)
  - (OPC; 10-20 µm from plaque, density 64-84% above overall; genes not listed in the text I read)
  - (Oligodendrocyte subtypes; Oligo3 raised 20-40 µm from plaque at 13 months; Oligo2 raised in corpus callosum and hippocampus; Klk6, Cd9, C4b)
  - (Oligodendrocyte lineage; high p-tau regions, hippocampal alveus, 2-4x density; not listed)
  - (Cortical neurons; depleted within 10 µm of plaque)
- **Briefly mentioned / supplementary:** Supplementary Tables 1-5 and per-figure source data; contents not opened (**unverified**).
- **Caveats:** only 2 animals per group; ~9,000 cells per section, so rare states have few cells. 2,766 genes is one of the largest measured panels in a disease-niche dataset, which makes it the best candidate for finding new plaque-shell markers.
- **Verified from:** PMC11332722 full text, Zenodo record page.

## 2. Mallach & Zielonka 2024 — CosMx + Stereo-seq, App NL-G-F plaque niche

- **Citation:** Mallach A, Zielonka M, et al. *Cell Rep* 2024;43:114216. "Microglia-astrocyte crosstalk in the amyloid plaque niche of an Alzheimer's disease mouse model, as revealed by spatial transcriptomics." DOI 10.1016/j.celrep.2024.114216. PMID 38819990.
- **Platform / genes:** CosMx Mouse Neuroscience Panel (950-plex); Stereo-seq (whole transcriptome).
- **Cells:** **unverified**.
- **Samples:** CosMx: hippocampus and adjacent regions of 18-month App NL-G-F mice, 2 GEO samples, 84 FOVs of 510 x 510 µm, tissue from two mice per slide. Stereo-seq: 5 GEO samples; 3-month (mixed WT / App NL-G-F hemispheres) and 18-month (two full App NL-G-F coronal sections, one age-matched control).
- **Data:** GEO SuperSeries GSE263793; CosMx sub-series GSE263791; Stereo-seq sub-series GSE263789, which includes `GSE263789_StereoSeq_mouse_combined.h5ad`. Open.
- **Labels deposited:** **unverified** (h5ad not opened).
- **Matched data:** CosMx morphology stains include GFAP, histone, DAPI and MOAB-2 (amyloid-β) on the same section. Stereo-seq had adjacent stained slides and ssDNA nuclei image.
- **Highlighted niche findings (from GEO summary; gene lists not read):**
  - (Microglia; plaque niche; response consistent across brain regions; genes **unverified**)
  - (Astrocytes; plaque niche; response heterogeneous across regions; genes **unverified**)
  - (Astrocytes; microglia-dense plaque niches; more neurotoxic phenotype, linked to increased GABAergic and reduced glutamatergic signalling in hippocampal neurons; genes **unverified**)
  - Plaque niches differ widely in cell composition; microglial accumulation increases with age.
- **Caveats:** a search summary of the paper reports the authors could not recover clean cell-type clusters from Stereo-seq with nuclear-stain segmentation, and relied on CosMx for cell identification. Treat the Stereo-seq part as bin-level unless re-segmented. Full text was not readable (publisher blocked).
- **Verified from:** GEO series text for GSE263793, GSE263789, GSE263791; Europe PMC record.

## 3. Millet 2024 — Xenium, human AD cortex, APOE3 vs APOE4

- **Citation:** Millet A, Ledo JH, Tavazoie SF. *Immunity* 2024. "An exhausted-like microglial population accumulates in aged and APOE4 genotype Alzheimer's brains." DOI 10.1016/j.immuni.2023.12.001. PMID 38159571. PMC10805152.
- **Platform / genes / cells:** Xenium; 266 genes; 494,376 cells after QC.
- **Samples:** 6 human AD donors (3 APOE3/3, 3 APOE4/4), cortex.
- **Data:** Zenodo 10.5281/zenodo.8206638 (open, CC BY 4.0, 88.4 GB): six `xenium_output_*.tar.gz` bundles, `merged_xenium.h5ad` (315 MB), two methoxy-X04 whole-slide OME-TIFF scans.
- **Labels deposited:** paper says a "processed Squidpy structure" is deposited; whether cell-type labels are inside is **unverified**. Plaques are available only as stain images, not as annotation files.
- **Matched data:** post-Xenium methoxy-X04 (Aβ plaque) and SYTOX stain on the same sections; large snRNA-seq / multiome mouse atlas on GEO (SuperSeries GSE239999).
- **Highlighted niche findings:**
  - (Terminally inflammatory microglia, TIMs; enriched in APOE4 tissue, closer to grey matter, found in regions of high Aβ burden; genes **unverified**)
- **Caveats:** the spatial result is a short validation section of a mainly snRNA-seq paper. Human data but open. Plaque masks would need to be segmented from the images.
- **Verified from:** PMC10805152 full text, Zenodo record page.

## 4. Johnston 2025 — MERFISH, 5xFAD x Trem2 R47H

- **Citation:** Johnston KG et al. *Mol Psychiatry* 2025. "Single-cell spatial transcriptomics reveals distinct patterns of dysregulation in non-neuronal and neuronal cells induced by the Trem2 R47H Alzheimer's risk gene mutation." DOI 10.1038/s41380-024-02651-0. PMID 39103533. PMC11746152.
- **Platform / genes:** Vizgen MERFISH, 300 genes (custom panel based on Vizgen 300-gene set; includes DAM and disease-associated astrocyte markers).
- **Cells / samples:** **unverified**. Genotypes include 5xFAD and Trem2 R47H;5xFAD.
- **Data:** Brain Image Library, path `/bil/lz/kjohnst2/b72faf9d87d7fc00` (as written in the paper). Open per paper; DOI for the deposit not given.
- **Labels deposited:** **unverified**.
- **Matched data:** Aβ plaque verification on tissue (method details not read).
- **Highlighted niche findings (from the paper's introduction/abstract):**
  - (Multiple cell types; plaque proximity; cell-type-specific transcriptomic changes; genes **unverified**)
  - (DAM and disease-associated astrocytes; spatial distribution relative to plaques differs between 5xFAD and Trem2 R47H;5xFAD; genes **unverified**)
- **Caveats:** BIL landing-zone path rather than a DOI; may need a request to MODEL-AD if the path moves.
- **Verified from:** PMC11746152 full text (data statement, methods).

## 5. Saito 2025 (preprint) — Xenium custom panel, PS19 / APP/PS1 / 5xFAD + human dlPFC

- **Citation:** Saito K et al. bioRxiv 2025. "High-Resolution Spatial Profiling of Microglia Reveals Proximity Associated Immunometabolic Reprogramming in Alzheimer's Disease." DOI 10.1101/2025.05.16.654329. Not peer reviewed as of this search.
- **Platform / genes:** Xenium; custom 433-probe mouse panel, custom 479-probe human panel (immunometabolic focus).
- **Cells:** mouse 797,255 across 12 coronal sections (about 39,000 microglia); human 188,624 (11,057 microglia).
- **Samples:** PS19 (11 mo, n=3), APP/PS1 (11 mo, n=3), 5xFAD (12 mo, n=2), WT littermates; one human donor (Braak VI).
- **Data:** **unverified** (statement was past the part of the page I could read).
- **Highlighted niche findings:**
  - (Microglia; <50 µm from ThioS+ plaque vs 50-150 and >150 µm; up Trem2, Cst7, Hif1a, Apoe, Lpl, Plin2; down with proximity Cx3cr1, Tmem119, Tgfbr1)
  - (Plaque-proximal microglia; higher glycolysis and lipid/cholesterol scores, lower OxPhos/TCA)
  - (Human microglia MG1, MG6; near plaque; MERTK, GPNMB, TREM2, HIF1A, LDHA, LPL, APOE)
  - (Human microglia MG1, MG3; adjacent to VIP+ and Pvalb+ interneurons) — mentioned briefly
- **Caveats:** preprint; a single human donor; panel chosen for metabolism so not suitable for discovering unrelated markers.
- **Verified from:** bioRxiv full text (first 100k characters), Europe PMC abstract.

## 6. SEA-AD MERFISH — human middle temporal gyrus (Gabitto 2024)

- **Citation:** Gabitto MI, Travaglini KJ, et al. *Nat Neurosci* 2024;27:2366-2383. "Integrated multimodal cell atlas of Alzheimer's disease." DOI 10.1038/s41593-024-01774-5 (DOI **unverified**, not seen on the page I read). PMC11614693.
- **Platform / genes:** MERFISH (Vizgen MERSCOPE), 140 genes.
- **Cells / samples:** 27 donors, 69 sections; 349,941 cells had quantified cortical depth; total cell count **unverified**.
- **Data:** open: AWS Open Data bucket `sea-ad-spatial-transcriptomics` (cell-by-gene matrices with coordinates); viewable in the Allen Brain Cell Atlas; donor metadata at portal.brain-map.org/explore/seattle-alzheimers-disease. Raw snRNA-seq FASTQ is controlled (Synapse syn26223298); processed matrices are open (AWS `sea-ad-single-cell-profiling`, CELLxGENE collection 1ca90a2d-2943-483d-b678-b809bf464c30). The SEA-AD site also mentions Xenium data on AWS (search summary; **unverified**).
- **Labels deposited:** supertype labels mapped from the SEA-AD taxonomy and donor metadata (pathology stage) per the paper; cortical depth/layer. No plaque-distance field was mentioned.
- **Matched data:** snRNA-seq, snATAC-seq, multiome on the same donors (84 donors overall); quantitative neuropathology images (AWS `sea-ad-quantitative-neuropathology`).
- **Highlighted niche findings:**
  - (Sst and Pvalb interneuron supertypes; supragranular layers 2/3; selectively lost early; MERFISH confirms decline, r = 0.84 with snRNA-seq)
  - No plaque-proximity analysis found in the text I read.
- **Caveats:** 140 genes; the spatial data were used to localise vulnerable neurons, not to test glial niche states. Useful as a negative-control style dataset or for layer-dependent states.
- **Verified from:** PMC11614693 full text (two segments).

## 7. Wang 2025 — Stereo-seq, human hippocampus with / without AD

- **Citation:** Wang P et al. *Neuron* 2025. "Molecular pathways and diagnosis in spatially resolved Alzheimer's hippocampal atlas." DOI 10.1016/j.neuron.2025.03.002. PMID 40168986.
- **Platform:** Stereo-seq ("single-cell precision" per abstract) + snRNA-seq.
- **Cells / samples / data location / labels:** **unverified** (six individuals per a search summary of the preprint).
- **Highlighted niche findings (abstract):**
  - (Microglia then astrocytes; sequential enrichment around Aβ plaques, from Stereo-seq aligned to Aβ staining; genes **unverified**)
  - (Fimbria in AD; raised synapse-pruning genes, disrupted microglia-astrocyte communication)
  - (CA1 neurons lost, CA4 neurons spared; region-dependent)
- **Caveats:** segmentation quality of Stereo-seq in human FFPE/frozen hippocampus unknown; entry 2 reports trouble with nuclear-stain segmentation on the same platform.
- **Verified from:** Europe PMC abstract only.

## 8. 10x Genomics Xenium TgCRND8 time course — vendor demo, no paper

- **Source:** 10x dataset "Xenium In Situ Analysis of Alzheimer's Disease Mouse Model Brain Coronal Sections from One Hemisphere Over a Time Course" (application note LIT000210), dated 2023-07-13. https://www.10xgenomics.com/datasets/xenium-in-situ-analysis-of-alzheimers-disease-mouse-model-brain-coronal-sections-from-one-hemisphere-over-a-time-course-1-standard
- **Platform / genes:** Xenium; Mouse Brain panel 248 genes + 99-gene add-on (activated microglia, astrocytes, plaque-induced genes).
- **Samples:** FFPE, 3 WT (2.5, 5.7, 13.2 months) and 3 TgCRND8 (2.5, 5.7, 17.9 months) male mice, one hemisphere each.
- **Cells:** **unverified**.
- **Data:** Xenium output bundles, CC BY 4.0. Post-run Aβ immunofluorescence registered to the Xenium morphology image.
- **Labels:** none beyond default clustering (assumed; **unverified**).
- **Matched data:** Visium FFPE + IF and single-cell multiome on the same model are separate 10x datasets.
- **Caveats:** no paper; one animal per time point; prototype instrument. The 99 add-on genes were chosen as plaque-induced genes, so recovery of plaque-proximal states is partly built in.
- **Verified from:** search summary of the 10x page (the page itself returned HTTP 429 when opened).

## 9. Kukanja 2024 — ISS in EAE mouse CNS + Xenium in human MS spinal cord

- **Citation:** Kukanja P, Langseth CM, et al. *Cell* 2024;187(8):1990-2009. "Cellular architecture of evolving neuroinflammatory lesions and multiple sclerosis pathology." DOI 10.1016/j.cell.2024.02.030. PMID 38513664.
- **Platform / genes:** mouse: in situ sequencing (CartaNA high-sensitivity kit), 239 genes. Human: Xenium Human Brain panel, 266 genes. (Numbers from the bioRxiv version; final paper may differ.)
- **Cells:** mouse 499,978 (178,435 spinal cord; 321,543 brain) over 304 mm². Human 240,372.
- **Samples:** peak EAE: 4 EAE + 4 control mice; late stage (day 30 after onset): 3 EAE + 3 control. Brain (coronal) and cervical / thoracic / lumbar cord. Human: 2 cervical cord sections from 2 MS donors, active and inactive lesions.
- **Data:** Zenodo 10.5281/zenodo.8037425 (open, CC BY 4.0, 45.7 GB): `EAE_rev_ingest_only_new_v4_with_images_tmap.h5ad.zip`, `MS_xenium_data_v5_with_images_tmap.h5ad.zip`, `ISS_REVISION_DATA.zip` (36 GB), `Xenium_REVISION_DATA.zip` (7 GB), plus processing and model zips. Viewer: tissuumaps.scilifelab.se/2023_spinal_brain.html.
- **Labels deposited:** cell type and lesion-compartment labels are very likely in the two h5ad files (the paper's analysis objects) but this is **unverified**; files not opened.
- **Matched data:** none found for the same animals (**unverified**).
- **Highlighted niche findings:**
  - Lesion compartments in cord at peak: lesion core (LCC), lesion rim (LRC), peri-lesion (PLC); late lesion compartment (LLC); a brain immune-infiltrated compartment in medial corpus callosum. Active lesions evolve from the centre outward.
  - (Disease-associated astrocytes; parenchyma and peri-lesion; Gfap up, Serpina3n, Serpina3h, Igtp, Irgm1, C4b, Serping1, Mt1, Mt2; Gja1 and Ttyh1 down)
  - (Disease-associated microglia; lesion and beyond; B2m, Cd74, MHC genes up, homeostatic markers down)
  - (Disease-associated OPC/COP; Col20a1, serpins, B2m, H2-D1)
  - (Disease-associated mature oligodendrocytes MOL2; serpins, Apod) and (MOL5/6; Il12rb1, interferon-response genes, no serpins)
  - Disease-associated glia arise independently of lesions and are induced and resolved over the disease course — this is a caution for a positive control: the state is not strictly lesion-bound.
  - Human: homeostatic vs disease-associated glia distribute differently; active and inactive lesions split into sub-compartments; Xenium found lesion areas missed by pathology.
- **Caveats:** small panels. The "disease-associated glia away from lesions" result means distance-to-lesion is an imperfect label.
- **Verified from:** bioRxiv full text (first 100k characters), Zenodo record page, Europe PMC abstract.

## 10. Feng 2025 — MERFISH + snRNA-seq, chronic active MS lesions (human)

- **Citation:** Feng R, Spieth L, et al. *Immunity* 2025;58(12):2989-3005. "Single-cell spatial transcriptomic profiling defines a pathogenic inflammatory niche in chronic active multiple sclerosis lesions." DOI 10.1016/j.immuni.2025.10.003. PMID 41167189.
- **Platform:** MERFISH + snRNA-seq. Gene count, cells, donors, data location, access, labels: all **unverified** (publisher page blocked; no PMC copy).
- **Highlighted niche findings (abstract; genes from a conference poster summary, so lower confidence):**
  - (Microglia; CD8+ T cell niches in the lesion rim; interferon response and lipid-metabolism genes up; poster names GPNMB+ STAT1+ microglia next to CD8+ T cells)
  - Functional follow-up: microglial Abca1/Abcg1 deletion in EAE increases lipid-storing phagocytes and inflammation.
- **Why it matters:** same biology as entry 11 (interferon-responsive glia next to T cells in mouse demyelination) and entry 13 (T cells induce interferon response in neighbours in aged brain). Three independent datasets support a "glia near T cells: Stat1 / interferon" positive control.
- **Verified from:** Europe PMC abstract only.

## 11. Androvic 2023 — MERFISH + electron microscopy, lysolecithin demyelination (mouse)

- **Citation:** Androvic P et al. *Nat Commun* 2023;14:4115. "Spatial Transcriptomics-correlated Electron Microscopy maps transcriptional and ultrastructural responses to brain injury." DOI 10.1038/s41467-023-39447-9. PMID 37433806. PMC10336148.
- **Platform / genes:** MERFISH, 287 genes (+98 blanks).
- **Cells:** total **unverified**; 986 MERFISH cells in the lesion area of the EM-matched section; 15,830 MERFISH microglia used for imputation.
- **Samples:** 3 MERFISH sections (biological replicates), male C57BL/6J, 18 days after LPC injection into white matter.
- **Data:** GEO SuperSeries GSE202638 (open); sub-series GSE202623 (assumed MERFISH; **unverified**) and GSE202636 (Smart-seq2 scRNA-seq of CD11b+ cells, 1,332 samples, expression + metadata text files). Code: github.com/ISD-SystemsNeuroscience/STcEM.
- **Labels deposited:** **unverified**.
- **Matched data:** scanning EM on adjacent sections; Smart-seq2 scRNA-seq of microglia from control and LPC mice (3 control, 5 LPC) with lipid staining.
- **Highlighted niche findings:**
  - (Microglia, "foamy"; centre of remyelinating lesion; Gpnmb, Lgals3, Plin2, Abca1, Abcg1)
  - (Microglia, oligodendrocytes and astrocytes, interferon-responsive; co-located with rare, mostly CD8+ T cells; Stat1, Ifit1, Rsad2, Usp18)
- **Caveats:** small; one time point. Very clean two-niche design (lesion core vs T cell neighbourhood).
- **Verified from:** PMC10336148 full text, GEO series text.

## 12. Allen 2023 — MERFISH aging mouse frontal cortex and striatum (+ LPS)

- **Citation:** Allen WE, Blosser TR, Sullivan ZA, Dulac C, Zhuang X. *Cell* 2023;186(1):194-208. "Molecular and spatial signatures of mouse brain aging at single-cell resolution." DOI 10.1016/j.cell.2022.12.010 (DOI **unverified**). PMC10024607.
- **Platform / genes:** MERFISH, 416 genes (212 cell-type markers + 204 aging-related).
- **Cells:** ~400,000 (aging) + ~350,000 (LPS).
- **Samples:** female C57BL/6J; 3 ages (4, 24, 90 weeks), 3-5 animals per age; LPS (0.5 mg/kg i.p., 24 h) at each age.
- **Data:** CELLxGENE collection 31937775-0602-4e52-a799-b6acdd2bac2e (MERFISH and snRNA-seq; h5ad); snRNA-seq also GEO GSE207848. Code: github.com/ZhuangLab/SpatialBrainAgingCell22. Open.
- **Labels deposited:** cell types / clusters expected in CELLxGENE objects; exact fields and any region label **unverified**.
- **Matched data:** snRNA-seq (~80,000 nuclei, 2 mice each at 1 and 21 months), used for genome-wide imputation.
- **Highlighted niche findings:**
  - (Oligodendrocyte state Oligo-3; corpus callosum of old animals almost exclusively; C4b, Il33)
  - (Astrocyte state Astro-2; mainly corpus callosum; Gfap, C4b)
  - (Astrocyte activation; proximity to VLMCs, and with age to oligodendrocytes)
  - (Microglia activation with age; proximity to oligodendrocytes; not dependent on vascular proximity)
  - In corpus callosum, astrocyte and microglia activation correlate with each other and with the inflammation score of nearby oligodendrocytes.
- **Caveats:** female only; two regions; white-matter effect and proximity effect are partly confounded (both point to corpus callosum).
- **Verified from:** PMC10024607 full text.

## 13. Sun 2025 — MERFISH across lifespan, exercise and partial reprogramming

- **Citation:** Sun ED et al. *Nature* 2025;638(8049):160-171. "Spatial transcriptomic clocks reveal cell proximity effects in brain ageing." DOI 10.1038/s41586-024-08334-8. PMC11798877.
- **Platform / genes:** MERFISH (MERSCOPE), 300 genes.
- **Cells:** ~4.2 million total; coronal ageing 2.3 million; exercise >900,000; reprogramming >1 million.
- **Samples:** male mice; coronal sections at 20 ages (3.4-34.5 months, two cohorts of 10 mice); sagittal at 6 ages; exercise and OSKM reprogramming with 4 mice per group (about 44 mice in all). Section total **unverified** (Supplementary Table 4).
- **Data:** Zenodo 10.5281/zenodo.13883177 (open, CC BY 4.0, 12.5 GB): `aging_coronal.h5ad`, `aging_sagittal.h5ad`, `exercise.h5ad`, `reprogramming.h5ad`. Code: github.com/sunericd/spatial_aging_clocks and github.com/sunericd/SpatialAgingClock.
- **Labels deposited (verified on Zenodo page):** `mouse_id`, `slide_id`, `batch`, `age`, `cohort`, `celltype`, `region`, `subregion`. No proximity or predicted-age column listed.
- **Matched data:** none for the same animals; the paper reuses external data (entries 1, 9, 11, 12 here).
- **Highlighted niche findings:**
  - (Oligodendrocytes, pericytes and other neighbours; near T cells; pro-ageing effect, Bst2, Stat1, interferon-γ response; STAT1 protein confirmed near CD3+ cells)
  - (OPCs, pericytes and others; near neural stem cells; pro-rejuvenating effect; neighbours show endocytosis, lipid and NADH metabolism signatures, CPT1A protein; NSCs with strong effect express Cd9, trend Vegfa)
  - T cell effect extends further in distance than the NSC effect. 214 cell-cell proximity effects reported in total.
  - Effects disappear when cell positions are permuted within subregion.
- **Supplementary:** the full list of 214 proximity effects is in the supplementary tables (not opened). This is the main place to look for effects the authors did not discuss.
- **Caveats:** effects are defined on a predicted-age score, not directly on expression states; 300 genes. T cells and NSCs are rare, so near-cell sets are small.
- **Verified from:** PMC11798877 full text (two segments), Zenodo record page.

## 14. Tsai 2025 — MERFISH, cerebellar microglia in aging

- **Citation:** Tsai AP, Henze DE, et al. *Cell Rep* 2025. "Spatial and single-cell transcriptomics reveal the reorganization of cerebellar microglia with aging." DOI 10.1016/j.celrep.2025.116624. PMID 41307999. PMC12904544.
- **Platform / genes / cells:** MERFISH, 500 genes; 991,315 cells, 38 major classes, 7 brain regions.
- **Samples:** 6 mouse brains per sex, young (3 months) and aged (24 months).
- **Data:** paper states "Sequencing data are available through GEO: GSE290806". The GEO record describes snRNA-seq only (12 samples). **MERFISH deposit unverified; it may not be public.** Code: github.com/doughenze/Aging_CB.
- **Highlighted niche findings:**
  - (Microglia; within ~40 µm of cerebellar granule cells, more so in aged mice; "neuron-associated microglia" signature; gene list **unverified**)
  - Aged cerebellar microglia sit closer to granule cells than young ones.
- **Caveats:** check MERFISH availability before planning on it.
- **Verified from:** PMC12904544 full text, GEO series text.

## 15. Kraft 2026 — Slide-tags, human striatum across adult aging

- **Citation:** Kraft AW, Lee M, et al. *Cell* 2026. "Mesoscale molecular architecture of the striatum across cell types and adult aging." DOI 10.1016/j.cell.2026.10.029. PMID 43020021. Preprint DOI 10.64898/2026.03.04.709715.
- **Platform / genes:** Slide-tags single-nucleus spatial; whole transcriptome.
- **Cells / samples:** abstract: 1.1 million cells, 19 postmortem donors. The NeMO collection text says 20 donors and >500,000 cells (probably an earlier version). Companion mouse spatial atlas; zone labels imputed onto a 131-donor snRNA-seq cohort.
- **Data:** NeMO collection `nemo:dat-aqicdbo` ("Molecular zonation of the human striatum across cell types and people"), BICAN, listed as open, CC BY 4.0, but no download URLs were shown on the page. Link between this collection and the Cell paper is by title and authors, not by a statement in the paper (**unverified**). A viewer is registered as RRID:SCR_028255 (search summary).
- **Labels deposited:** **unverified**.
- **Highlighted niche findings (abstract):**
  - (Spiny projection neurons; six striatal zones; zone-defining genes **unverified**)
  - (Astrocytes; zonated, with spatially coordinated neuron-astrocyte interaction networks; other glia not zonated per NeMO description)
  - Dorsal zones change most with age; zone-defining expression differences weaken with age.
- **Caveats:** very recent; human data from BICAN, check access terms. Slide-tags recovers a fraction of nuclei per area, so neighbour graphs are sparse compared with imaging methods.
- **Verified from:** Europe PMC abstract, NeMO collection page.

## 16. Berackey 2026 — MERFISH + Stereo-seq, human basal ganglia

- **Citation:** Berackey B et al. *Cell* 2026. "Multiscale spatial atlas of human basal ganglia cell types and communities." DOI 10.1016/j.cell.2026.09.027 (from the Dryad page; paper itself not opened).
- **Platform:** MERFISH (gene count **unverified**) and Stereo-seq.
- **Samples:** 4 adult donors; 6 MERFISH sections, 3 Stereo-seq sections. Cells **unverified**.
- **Data:** Dryad 10.5061/dryad.gxd25483c (9.35 GB): nine `.h5ad` files + README. Open; licence wording not specific.
- **Labels deposited (verified on Dryad page):** MERFISH: five-level cell-type labels (neighborhood, class, subclass, group, cluster) with confidence values, spatial modules from community analysis, matrix / striosome compartment labels for spiny projection neurons, coordinates, UMAP, Leiden clusters. Stereo-seq: spatial module labels only.
- **Highlighted niche findings:** **unverified** (paper not read). Matrix vs striosome is a known compartment-dependent neuron state and would serve as a labelled positive control.
- **Verified from:** Dryad dataset page only.

## 17. Moffitt 2018 — MERFISH, mouse hypothalamic preoptic region

- **Citation:** Moffitt JR, Bambah-Mukku D, et al. *Science* 2018;362:eaau5324. "Molecular, spatial, and functional single-cell profiling of the hypothalamic preoptic region." DOI 10.1126/science.aau5324. PMID 30385464. PMC6482113.
- **Platform / genes:** MERFISH, 155 genes in the paper text (85 preselected + 70 from scRNA-seq). The Bioconductor MerfishData vignette says 161 genes, 1,027,848 cells, 36 mice (search summary); the difference is probably the extra sequential-FISH genes (**unverified**).
- **Data:** Dryad 10.5061/dryad.8t8s248 (open; CSV per search summary); scRNA-seq GEO GSE113576; also Bioconductor `MerfishData`.
- **Labels deposited:** cell class and neuron cluster, animal, sex, behaviour condition, bregma position (per commonly used CSV; **unverified** here).
- **Matched data:** scRNA-seq of the same region.
- **Highlighted findings:** neuronal clusters occupy specific nuclei; behaviour-activated (cFos+) clusters. No glial proximity analysis that I saw.
- **Caveats:** older than the requested window, small panel; mainly a standard benchmark.
- **Verified from:** PMC6482113 full text (data statement, gene panel paragraph).

## 18. Zhang 2023 — MERFISH whole mouse brain (Zhuang lab)

- **Citation:** Zhang M, Pan X, Jung W, et al. *Nature* 2023;624:343-354. "Molecularly defined and spatially resolved cell atlas of the whole mouse brain." DOI 10.1038/s41586-023-06808-9. PMID 38092912. PMC10719103.
- **Platform / genes:** MERFISH; 1,122 genes shared across the two panels used.
- **Cells:** ~10 million imaged; ~9.3 million after preprocessing; 8.4 million after CCF filtering; 5.8 million pass label-transfer confidence.
- **Samples:** 4 mice (1 female, 3 male), 245 sections (150, 67, 25, 3).
- **Data:** open. Raw and processed at Brain Image Library; Allen Brain Cell Atlas datasets Zhuang-ABCA-1 to -4 (alleninstitute.github.io/abc_atlas_access); CELLxGENE collection 0cca8620-8dee-45d0-aef5-23f032a5cf09.
- **Labels deposited:** class / subclass / supertype / cluster from the Allen taxonomy; CCF coordinates and parcellation.
- **Matched data:** Allen whole-brain 10x scRNA-seq (NeMO dat-qg7n1b0), used for label transfer and imputation.
- **Highlighted niche findings:**
  - (Endothelial cells; proximal to border-associated macrophages; Cytl1 up) and (Pericytes; proximal to BAMs; Ccl19 up)
  - (Endothelial cells; proximal to smooth muscle cells; Eln, Fbln2, Fbln5 up)
  - Spatial gradients within subclasses: cortical IT neurons by depth; D1/D2 medium spiny neurons along a dorsolateral-ventromedial axis; lateral septum neurons; tanycytes.
- **Supplementary:** significant proximal subclass pairs (Supp. Table 4); ligand-receptor pairs and genes up in proximal pairs (Supp. Tables 5, 6). These tables are the place to look for proximity effects not discussed in the text.
- **Caveats:** healthy adult only. Very large; subset by region.
- **Verified from:** PMC10719103 full text (two segments).

## 19. Yao 2023 — MERFISH whole mouse brain (Allen Institute)

- **Citation:** Yao Z et al. *Nature* 2023;624:317-332. "A high-resolution transcriptomic and spatial atlas of cell types in the whole mouse brain." DOI 10.1038/s41586-023-06812-z. PMID 38092916. PMC10719114.
- **Platform / genes / cells:** MERFISH, 500 genes, ~4.3 million QC-passed cells (search summary of the paper).
- **Samples:** 1 male mouse, 59 coronal sections at 200 µm spacing.
- **Data:** open. Brain Image Library DOI 10.35077/g.610; processed data through the Allen Brain Cell Atlas (github.com/AllenInstitute/abc_atlas_access). scRNA-seq at NeMO and GEO GSE246717.
- **Labels deposited:** 34 classes, 338 subclasses, 1,201 supertypes, 5,322 clusters; CCF registration.
- **Highlighted niche findings:** none of the proximity kind that I saw; region-specific cell types and regional glia.
- **Related:** Jin 2025 (*Nature*, DOI 10.1038/s41586-024-08350-8, PMC11798837) is the ageing follow-up; it is scRNA-seq with four small Resolve Molecular Cartography validation datasets of 100 genes each (BIL 10.35077/g.1157). Not a stand-alone spatial dataset for this purpose.
- **Verified from:** PMC10719114 data statement; PMC11798837 for the Jin note.

## 20. Shi 2023 — STARmap PLUS mouse CNS atlas (brain + spinal cord)

- **Citation:** Shi H, He Y, Zhou Y, et al. *Nature* 2023;622:552-561. "Spatial atlas of the mouse central nervous system at molecular resolution." DOI 10.1038/s41586-023-06569-5. PMID 37758947. PMC10709140.
- **Platform / genes / cells:** STARmap PLUS, 1,022 genes; 1.09 million cells; 11,844 genes imputed (not measured).
- **Samples:** 3 mice, 20 slices: 16 coronal brain, 3 sagittal brain, 1 lumbar spinal cord.
- **Data:** open. Single Cell Portal SCP1830; Zenodo 10.5281/zenodo.8327576 (~29.6 GB per search summary); browser brain.spatial-atlas.net. Code: github.com/wanglab-broad/mCNS-atlas.
- **Labels deposited:** 230 molecular cell types and 106 molecular tissue regions were defined; presence in the deposit is likely (a `cluster.csv` is listed) but **unverified**.
- **Highlighted niche findings:** tissue regions defined from spatial-niche expression; region-specific glial types. No disease or proximity analysis.
- **Caveats:** healthy adult; the only spinal cord data at this resolution found here, and it is one slice.
- **Verified from:** PMC10709140 full text.

## 21. Fang 2022 — MERFISH 4,000 genes, human MTG/STG and mouse cortex

- **Citation:** Fang R, Xia C, et al. *Science* 2022;377:56-62. "Conservation and divergence of cortical cell organization in human and mouse revealed by MERFISH." DOI 10.1126/science.abm1741. PMID 35771910. PMC9262715.
- **Platform / genes:** MERFISH with expansion microscopy; 4,000 genes (human MTG and STG); additional 250-gene human and ~242-gene mouse datasets.
- **Cells / donors:** **unverified** (Dryad file names suggest three human donor IDs; search summary).
- **Data:** Dryad 10.5061/dryad.x3ffbg7mw (open, ~13.2 GB per search summary). SMART-seq reference at portal.brain-map.org (human MTG).
- **Labels deposited:** cell-type labels (>100 populations reported); **unverified** in files.
- **Highlighted niche findings:**
  - (Neurons; soma contact or proximity with oligodendrocytes and OPCs; enriched above chance in human, not in mouse; one neuron often contacts several oligodendrocytes/OPCs in human)
  - (Microglia and oligodendrocytes, not astrocytes; somatic contact with blood vessels; more frequent in human than mouse)
  - More neuron to non-neuronal proximity enrichment in human overall. Gene differences between contacting and non-contacting cells: **unverified** (not found in the text I read).
- **Caveats:** healthy adult; expansion changes physical scale. A 4,000-gene imaging panel in human cortex is rare and useful for marker discovery.
- **Verified from:** PMC9262715 full text.

## 22. Choi 2023 — MERFISH mouse retina

- **Citation:** Choi J et al. *Nat Commun* 2023;14:4929 (article number **unverified**). "Spatial organization of the mouse retina at single cell resolution by MERFISH." DOI 10.1038/s41467-023-40674-3. PMID 37582959. PMC10427710.
- **Platform / genes / cells:** MERFISH; 368-gene and 500-gene panels; >390,000 cells.
- **Samples:** 21 retinal cross-sections for the 500-gene set, dorsal-ventral and temporal-nasal orientations.
- **Data:** Zenodo 10.5281/zenodo.8144355 (open): includes `VA45_integrated.h5ad` (500 genes) with cell-type labels and coordinates, and a 368-gene file (search summary of the Zenodo page). Code: github.com/RCHENLAB/SpatialMmMERFISH.
- **Highlighted findings:** layer positions of subtypes; little regional difference at major-type level. No injury or proximity states.
- **Verified from:** PMC10427710 full text.

---

# Scope B: development / regeneration

## 23. Lohoff 2022 — seqFISH, mouse embryo at 8-12 somites

- **Citation:** Lohoff T, Ghazanfar S, et al. *Nat Biotechnol* 2022;40:74-85. "Integration of spatial and single-cell transcriptomic data elucidates mouse organogenesis." DOI 10.1038/s41587-021-01006-2. PMID 34489600. PMC8763645.
- **Platform / genes / cells:** seqFISH, 387 genes (351 barcoded + 36 non-barcoded per a data-catalog page); 57,536 cells.
- **Samples:** 3 embryos (E8.5-E8.75), sagittal sections.
- **Data:** open. marionilab.cruk.cam.ac.uk/SpatialMouseAtlas/ (processed expression, segmentation, metadata); Bioconductor `MouseGastrulationData`. Raw images on request. Code: github.com/MarioniLab/SpatialMouseAtlas2020.
- **Labels deposited:** cell types mapped from the gastrulation atlas; **unverified** which metadata columns.
- **Matched data:** integrated with the E8.5 scRNA-seq gastrulation atlas for whole-transcriptome imputation.
- **Highlighted niche findings:**
  - (Gut tube "lung precursor" cells; dorsal vs ventral side of the gut tube; two scRNA-seq clusters separate by position: dorsal to esophagus, ventral to lung/trachea; genes **unverified**)
  - (Neural cells; position relative to the midbrain-hindbrain boundary; patterning axes; genes **unverified**)
- **Verified from:** PMC8763645 full text.

## 24. Chen 2022 — MOSTA, Stereo-seq mouse organogenesis

- **Citation:** Chen A, Liao S, Cheng M, et al. *Cell* 2022;185:1777-1792 (pages **unverified**). "Spatiotemporal transcriptomic atlas of mouse organogenesis using DNA nanoball-patterned arrays." DOI 10.1016/j.cell.2022.04.003. PMID 35512705.
- **Platform:** Stereo-seq, whole transcriptome. Most of the atlas is bin50 (not single cell). Segmented cell-bin files exist for a subset.
- **Data:** open. CNGB STOmics dataset STDS0000058, project CNP0001543; download page db.cngb.org/stomics/mosta/download. Cell-bin files named there: `E16.5_E1S3_cell_bin.h5ad` (5.7 GB), `E16.5_E1S3_cell_bin_whole_brain.h5ad` (699 MB), `Dorsal_midbrain_cell_bin.h5ad` (1.7 GB) (search summary of the download page).
- **Cells / labels:** **unverified**.
- **Highlighted niche findings:** **unverified** (paper not read).
- **Caveats:** only the cell-bin subset meets the single-cell criterion; segmentation is from nucleic-acid stain.
- **Verified from:** search summaries of CNGB pages; Europe PMC record.

## 25. Wei 2022 — Stereo-seq cell-bin, axolotl telencephalon development and regeneration

- **Citation:** Wei X, Fu S, Li H, et al. *Science* 2022;377:eabp9444. "Single-cell Stereo-seq reveals induced progenitor cells involved in axolotl brain regeneration." DOI 10.1126/science.abp9444. PMID 36048929.
- **Platform:** Stereo-seq with single-cell segmentation; whole transcriptome. Species: axolotl (outside human/mouse, included because it was named in scope).
- **Samples:** 6 developmental stages; regeneration at 2, 5, 10, 15, 20, 30, 60 days after cortical injury (press-release level; **unverified** in paper).
- **Data:** open. CNGB ARTISTA, dataset STDS0000056, db.cngb.org/stomics/artista/download: 31 h5ad files (segmented cell-bin matrix, coordinates, annotation metadata; e.g. `Regeneration.h5ad` 3.6 GB, `Development.h5ad`), plus RDS, bin1 `.gem.gz`, cell-bin CSV, stain images, and loom files for RNA velocity.
- **Labels deposited:** cell-type annotation metadata, yes. Injury-site / distance labels **unverified**.
- **Highlighted niche findings (abstract):**
  - (Ependymoglial cells, injury-induced cluster "reaEGC"; at the wound site; progenitor state resembling developmental neurogenesis; genes **unverified**)
  - (Neurons; at the lesion site; regress to an immature neuron-like state; genes **unverified**)
- **Caveats:** axolotl gene annotation; mapping to mouse orthologs needed for comparison.
- **Verified from:** Europe PMC abstract; CNGB ARTISTA download page.

## 26. Qian 2025 — MERFISH, human fetal cortex

- **Citation:** Qian X, Coleman K, et al. *Nature* 2025;644:153-163. "Spatial transcriptomics reveals human cortical layer and area specification." DOI 10.1038/s41586-025-09010-1. PMID 40369074. PMC12328223.
- **Platform / genes / cells:** MERFISH, 300 genes; >18 million cells.
- **Samples:** 8 cortical areas, 7 developmental time points (second and third trimester); donor count **unverified**.
- **Data:** open. Zenodo 10.5281/zenodo.14422018 (processed MERFISH objects, snRNA-seq, Visium) and 10.5281/zenodo.15127709 (MERFISH data). Browser: walshlab.org/research/cortexdevelopment. Visium raw: BioProject PRJNA1231045.
- **Labels deposited:** **unverified**.
- **Matched data:** snRNA-seq and Visium.
- **Highlighted niche findings:**
  - (Excitatory neuron subtypes; V1 vs V2 side of a sharp border present by gestational week 20; subtype genes **unverified**)
  - (V1 layer 4 neurons; early synaptogenesis genes up)
- **Caveats:** the states are area- and layer-dependent rather than neighbour-cell dependent. Human fetal tissue but deposited openly.
- **Verified from:** PMC12328223 full text.

## 27. Farah 2024 — MERFISH, developing human heart

- **Citation:** Farah EN, Hu RK, Kern C, et al. *Nature* 2024;627:854-864. "Spatially organized cellular communities form the developing human heart." DOI 10.1038/s41586-024-07171-z. PMID 38480880. PMC10972757.
- **Platform / genes / cells:** MERFISH, 238 genes (+20 by sequential FISH per Dryad page); ~250,000 MERFISH cells.
- **Samples:** 12-13 PCW hearts (three replicate experiments of a 13 PCW heart) and 15 PCW ventricles.
- **Data:** Dryad 10.5061/dryad.w0vt4b8vp (open, ~28 GB): `overall_merfish.h5ad`, `ventricle_merfish.h5ad`, `ventricle_15pcw_merfish.h5ad`, plus compartment `.rds` objects. Raw scRNA-seq is controlled (dbGaP phs002031); processed scRNA-seq at cells.ucsc.edu/?ds=hoc. Code: github.com/ChiLab-UCSD/Heart_MERFISH_analysis.
- **Labels deposited:** cell populations expected; community labels **unverified**.
- **Matched data:** scRNA-seq (~143,000 cells, 75 subpopulations).
- **Highlighted niche findings:**
  - (Ventricular cardiomyocyte subpopulations; laminar position across the ventricular wall, forming distinct cellular communities; genes **unverified**)
  - (Compact ventricular fibroblasts SEMA3C+ SEMA3D+ and other cells; intermediate left-ventricle community; SEMA3C, SEMA3D, SEMA6A, SEMA6B signalling to PLXNA2 / PLXNA4)
  - Many cell types split into subpopulations exclusive to one community.
- **Verified from:** PMC10972757 full text; Dryad search summary.

## 28. Pan 2026 — Stereo-seq, whole human embryos CS12-23

- **Citation:** Pan J, Li Y, Lin Z, et al. *Nature* 2026. "Spatiotemporal transcriptome atlas of human embryos after gastrulation." DOI 10.1038/s41586-026-10545-0. PMID 42203883.
- **Platform:** Stereo-seq + snRNA-seq. Whether analysis is cell-bin or binned: **unverified**.
- **Samples:** 13 embryos, 77 sagittal sections, Carnegie stage 12-23.
- **Data location / access / labels:** **unverified** (publisher page redirected to login).
- **Highlighted findings (abstract):** regulatory profiles for 50 organs and 198 substructures; no niche-dependent state claims in the abstract.
- **Caveats:** human embryo data may be controlled access. Include only if cell-bin files are released.
- **Verified from:** Europe PMC abstract only.

## 29. Xu 2024 — Stereo-seq, mouse liver homeostasis and regeneration

- **Citation:** Xu J, Guo P, Hao S, et al. *Nat Genet* 2024;56:953-969. "A spatiotemporal atlas of mouse liver homeostasis and regeneration." DOI 10.1038/s41588-024-01709-7. PMID 38627598.
- **Platform:** Stereo-seq whole-lobe + single-cell profiling of 473,290 cells. Whether the spatial analysis is cell-bin or binned: **unverified**.
- **Samples:** partial hepatectomy time course; numbers **unverified**.
- **Data:** CNGB project CNP0002310 ("Spatiotemporal multi-omics atlas of liver homeostasis and regeneration") (search summary of the CNGB page; link to this paper by title). Open assumed, **unverified**.
- **Highlighted niche findings (abstract):**
  - (Hepatocytes; zonation gradients and proliferation pattern during regeneration; TBL1XR1 links inflammation to Wnt/β-catenin signalling)
- **Caveats:** if only bin-level, it is out of scope. Liver zonation is a clean continuous niche gradient and a useful sanity check.
- **Verified from:** Europe PMC abstract; search summary of CNGB.

## 30. Cadinu 2024 — MERFISH, mouse colon through DSS colitis and recovery

- **Citation:** Cadinu P, Sivanathan KN, et al. *Cell* 2024;187(8):2010-2028. "Charting the cellular biogeography in colitis reveals fibroblast trajectories and coordinated spatial remodeling." DOI 10.1016/j.cell.2024.03.013. PMID 38569542. PMC11017707.
- **Platform / genes / cells:** MERFISH, 940 genes; 1,348,582 cells.
- **Samples:** 15 mice, 52 slices; days 0, 3, 9, 21 and 35.
- **Data:** Dryad 10.5061/dryad.rjdfn2zh3 (open, ~109 GB): per-slice CSV and `.h5ad` objects.
- **Labels deposited (Dryad description, search summary):** cell IDs, class (Tier1), cluster (Tier3), and neighborhood labels. This is one of the few deposits with niche labels included.
- **Highlighted niche findings:**
  - (Fibroblast IAF1; day 3 lamina propria, neighbourhood MU4 together with inflammation-associated epithelium IAE1; Egr1, Fos, Nr4a1)
  - (Fibroblast IAF2; crypt base, days 3 and 9; Igfbp5, Grem1, Col18a1, low Il11)
  - (Fibroblast IAF3; crypt base, day 9; Col18a1, Mmp2 higher)
  - (Fibroblast IAF4; crypt top / ulcerated neighbourhood MU8; Il11, Il1b, Il1rl1, Mmp3, Mmp10, Mmp13, Plau)
  - 25 cellular neighbourhoods; ulcer neighbourhood MU8 lacks epithelium and healthy fibroblasts and is rich in neutrophils and monocytes.
- **Caveats:** not brain, but the strongest fully labelled niche-state dataset found, with ~1,000 genes.
- **Verified from:** PMC11017707 full text; Dryad search summary.

---

# Scope C: whole-transcriptome or very large panel

## 31. Russell 2024 — Slide-tags (mouse hippocampus, mouse E14 brain, human cortex, tonsil, melanoma)

- **Citation:** Russell AJC, Weir JA, Nadaf NM, et al. *Nature* 2024;625:101-109. "Slide-tags enables single-nucleus barcoding for multimodal spatial genomics." DOI 10.1038/s41586-023-06837-4. PMID 38093010. PMC10764288.
- **Platform:** Slide-tags snRNA-seq, whole transcriptome; also multiome (RNA + ATAC) for melanoma.
- **Nuclei with positions:** mouse hippocampus 839; mouse E14 brain 4,584; human prefrontal cortex 17,441; human tonsil 5,778; melanoma 4,804 (RNA) and 2,529 (multiome).
- **Data:** open. Single Cell Portal SCP2162 (mouse brain), SCP2170 (mouse embryonic brain), SCP2167 (human brain), SCP2169 (tonsil), SCP2171 (melanoma), SCP2176 (melanoma multiome). GEO GSE244355 (mouse raw and processed). Code: github.com/broadchenf/Slide-tags.
- **Labels deposited:** cell-type labels on SCP expected; **unverified**.
- **Highlighted niche findings:**
  - (Germinal-centre B cells; dark zone vs light zone states; T follicular helper cells enriched in light zone; CD40-CD40LG interaction)
  - (Melanoma tumour cells; two spatial compartments; mesenchymal-like vs melanocytic-like state, JUN/FOS and IRF vs MITF motif activity; CD8 T cells in compartment 2 with expanded clonotype and higher GZMB)
  - (Human cortex; many genes vary spatially within a cell type, including in OPCs) — briefly mentioned
- **Caveats:** small numbers per tissue; sparse sampling of nuclei, so physical neighbours are often missing.
- **Verified from:** PMC10764288 full text (two segments); GEO series text.

## 32. Schott 2024 — Open-ST

- **Citation:** Schott M, León-Periñán D, et al. *Cell* 2024;187(15):3953-3972. "Open-ST: High-resolution spatial transcriptomics in 3D." DOI 10.1016/j.cell.2024.05.055. PMID 38917789.
- **Platform:** Open-ST (sequencing-based, subcellular capture spots, segmentation from H&E), whole transcriptome.
- **Samples (GEO):** E13 mouse head (sagittal), P60 mouse brain hemisphere (coronal), human HNSCC primary tumour, healthy and metastatic lymph node from the same patient; 19 serial sections of one sample for 3D. 27 GEO samples.
- **Data:** GEO GSE251926 (open), includes `GSE251926_metastatic_lymph_node_3d.h5ad.gz`. Protocols and software: rajewsky-lab.github.io/openst.
- **Cells / labels:** **unverified**.
- **Highlighted niche findings (abstract):**
  - (Tumour and immune cell states; organised around cell-cell communication hotspots in the primary tumour but not in the metastasis; genes **unverified**)
  - (Cells at the 3D tumour / lymph node boundary; candidate biomarkers; genes **unverified**)
- **Caveats:** human sequencing data on GEO appears open; check whether raw reads are restricted.
- **Verified from:** GEO series text; Europe PMC abstract.

## 33. Oliveira 2025 — Visium HD, human colorectal cancer

- **Citation:** Oliveira MF, Romero JP, Chung M, et al. *Nat Genet* 2025;57(6):1512-1523. "High-definition spatial transcriptomic profiling of immune cell populations in colorectal cancer." DOI 10.1038/s41588-025-02193-3. PMID 40473992. PMC12165841.
- **Platform:** Visium HD (2 µm bins, probe-based whole transcriptome, FFPE). Analysis in the paper is mainly on 8 µm bins with deconvolution rather than segmented cells (**unverified**); segmentation would need to be redone (for example with a nuclei-based binning tool).
- **Data:** open. 10x dataset page (10xgenomics.com/products/visium-hd-spatial-gene-expression/dataset-human-crc); GEO GSE280318 (SuperSeries of GSE280311-GSE280315, 39 samples); large source tables as Parquet at github.com/10XGenomics/HumanColonCancer_VisiumHD; code Zenodo record 15042463.
- **Matched data:** single-cell (Flex) reference and Xenium on adjacent sections (**unverified** detail).
- **Highlighted niche findings (abstract):**
  - (Macrophage subpopulations; distinct tumour niches, in contact with tumour cells or T cells; pro- and anti-tumour profiles; genes **unverified** — the commonly cited pair is SELENOP+ and SPP1+ macrophages, not confirmed on a page I read)
- **Caveats:** tumour-focused; included as the reference Visium HD dataset. All authors are 10x employees.
- **Verified from:** PMC12165841 data statement; GEO series text.

## 34. 10x Genomics Xenium Prime 5K preview datasets — vendor demo, no paper

- **Datasets (search summary of 10x pages; the pages returned HTTP 429 when opened):**
  - Fresh-frozen mouse brain hemisphere, 5K Mouse Pan Tissue and Pathways panel, 9-week male C57BL/6, dated 2024-07-31. Cells **unverified**. https://www.10xgenomics.com/datasets/xenium-prime-fresh-frozen-mouse-brain
  - FFPE neonatal (1-day) whole mouse pup, 5K mouse panel + add-on, 1,298,870 cells, median 241 transcripts per cell. https://www.10xgenomics.com/datasets/xenium-prime-ffpe-neonatal-mouse
  - FFPE human prostate adenocarcinoma (~193,000 cells; 5,006-gene development panel), cervical cancer, skin melanoma; fresh-frozen ovarian cancer (~200,900 cells).
- **Format / access:** Xenium output bundles; CC BY 4.0.
- **Labels:** none beyond default clustering.
- **Use here:** the mouse pup is a development sample with many tissue boundaries and 5,000 genes; the mouse brain is the healthy-brain large-panel reference. No published niche-state claims to recover.
- **Caveats:** one sample each; lower per-gene sensitivity than small panels.

## 35. 10x Genomics Visium HD mouse brain datasets — vendor demo, no paper

- **Datasets (search summary of 10x pages):** FFPE mouse brain, 8-week male C57BL/6, dated 2025-07-03, processed with Space Ranger 4.0.1, which outputs segmented-cell matrices; fresh-frozen and fixed-frozen mouse brain versions (2024, Space Ranger 3.1.1, bins only); a Visium HD 3' (poly-A) fresh-frozen mouse brain. https://www.10xgenomics.com/datasets/visium-hd-cytassist-gene-expression-libraries-of-mouse-brain-he-v4 and https://www.10xgenomics.com/datasets/visium-hd-three-prime-mouse-brain-fresh-frozen
- **Access:** CC BY 4.0. Cells: **unverified**.
- **Caveats:** healthy tissue only; segmentation is nucleus-expansion from H&E.

## 36. CosMx SMI 6K human frontal cortex — vendor demo, no paper

- **Source:** Bruker / NanoString. https://brukerspatialbiology.com/products/cosmx-spatial-molecular-imager/ffpe-dataset/human-frontal-cortex-ffpe-dataset/
- **Platform / genes:** CosMx, 6,078-plex (pre-commercial Human 6K Discovery panel).
- **Cells:** >194,000 cells, ~331 million transcripts, ~100 mm² (search summary of the older NanoString page; not on the page I opened).
- **Data:** "Download Data" link on the vendor page; ~15 GB of basic data files per a third-party tutorial. Licence not stated ("research use only").
- **Labels:** the page shows a cell-type map, so cell-type labels are probably included; **unverified**. Donor information not stated.
- **Caveats:** no licence text; single section; normal tissue.

## 37. CosMx whole-transcriptome human hippocampus — vendor demo, no paper

- **Source:** Bruker. https://brukerspatialbiology.com/products/cosmx-spatial-molecular-imager/ffpe-dataset/cosmx-human-whole-transcriptome-brain-dataset/
- **Platform:** CosMx Whole Transcriptome panel (gene count not stated on the page). FFPE normal hippocampus, 63-year-old male donor.
- **Cells / files / licence:** not stated on the page (**unverified**). Morphology channels: histone, rRNA, GFAP, DAPI; H&E image.
- **Labels:** none described.
- **Other tissues:** the vendor lists whole-transcriptome FFPE datasets for colon, breast, kidney, pancreas and skin (search summary).
- **Caveats:** the only imaging-based whole-transcriptome brain dataset found; normal tissue, one donor, no annotations.

## 38. Vizgen MERFISH Mouse Brain Receptor Map (and FFPE immuno-oncology release) — vendor demo, no paper

- **Source:** Vizgen Data Release V1.0, May 2021. https://info.vizgen.com/mouse-brain-data
- **Platform / genes / cells:** MERSCOPE MERFISH, 483 genes; 734,696 cells; 9 coronal slices (3 positions x 3 replicates).
- **Data:** cell-by-gene, cell boundaries, transcripts, DAPI / polyT mosaics; free after a registration form.
- **Labels:** none.
- **Also:** Vizgen FFPE Human Immuno-oncology release (May 2022): 16 datasets, 8 tumour types, 500 genes, ~9 million cells, form required. Tumour-only, listed for completeness.
- **Verified from:** search summary of Vizgen pages (not opened directly).

---

# Cross-dataset positive controls suggested by this catalog

These are niche-dependent states reported by more than one independent dataset above, so a recovered state can be checked against a second source.

1. **Glia next to T cells: interferon response (Stat1, Bst2, Ifit1, Rsad2, Usp18).** Sun 2025 (aged mouse brain), Androvic 2023 (demyelinated lesion), Feng 2025 (human MS lesion rim, GPNMB+ STAT1+ microglia). Data open for the first two.
2. **Microglia at the plaque: DAM (Cst7, Trem2, Apoe, Ctsb, Lpl), then an astrocyte shell (Gfap, Vim).** Zeng 2023, Saito 2025, Mallach 2024, Wang 2025, 10x TgCRND8 demo, Millet 2024 images.
3. **Lipid-loaded / foamy microglia in a lesion core (Gpnmb, Lgals3, Plin2, Abca1, Abcg1).** Androvic 2023; Feng 2025 (lipid-storing microglia); Saito 2025 (Plin2, Lpl near plaque).
4. **White-matter glial activation with age (C4b, Il33, Gfap, Serpina3n).** Allen 2023; the same genes mark disease-associated glia in Kukanja 2024. Caution: Kukanja reports these states also away from lesions.
5. **Inflammation-associated fibroblasts by crypt position (Il11, Mmp3, Grem1).** Cadinu 2024, with neighbourhood labels deposited.

# Considered, not included

- **Stroke / infarct border, spinal cord injury, muscle injury, skin wound, organoids:** searches (web and Europe PMC, platform names combined with each condition) returned only Visium-spot studies, reviews, or preprints without data. No entry qualifies. Examples seen: a 2024 Sci Transl Med ischemic stroke atlas (Visium + snRNA-seq), a 2024 Nat Commun stroke astrocyte study (Visium), the 2024 *Nature* spinal cord injury atlas (DOI 10.1038/s41586-024-07504-y; spatial platform not confirmed), a 2021 PNAS mouse wound study (Visium).
- **Lerma-Martin 2024, *Nat Neurosci*, subcortical MS lesions** (DOI 10.1038/s41593-024-01796-z): snRNA-seq + Visium, controlled access (EGA EGAD50000000520-522). Out of scope (spots), but its niche findings (inflamed lesion rim, cilia-forming astrocytes in the scar) can support interpretation.
- **Jin 2025, *Nature*, ageing mouse brain** (DOI 10.1038/s41586-024-08350-8): scRNA-seq with four 100-gene Resolve validation datasets.
- **Maimon 2024 preprint** (DOI 10.1101/2024.01.27.575940): MERFISH of aged neurogenic niches; data location not checked.
- **Glioma:** a 2025 CosMx study of tumour-infiltrated grey and white matter (DOI 10.1186/s40478-025-02106-9) was found; not catalogued because data access was not checked and it is tumour-focused.
- **Chen 2020 *Cell* (plaque-induced genes, in situ sequencing):** before the time window and partly spot-based. Not opened in this search; listed from background knowledge only (**unverified**). The 10x TgCRND8 add-on panel describes itself as targeting "plaque-inducible genes", a term that comes from this line of work.

# Environment

Searches run 2026-11-28 with web search and page fetch tools, plus a small Python 3.14 script (standard library only) that read PMC full text through NCBI E-utilities, GEO series text, and the Europe PMC search API. No datasets were downloaded; no file contents were inspected.
