# Methods, benchmarks and metrics survey: metacells, niche-aware methods, rare-state evaluation

Compiled 2026-11-28 from web search and opened paper pages.

**Verification legend**

- **[V]** = I opened the paper page (PMC / arXiv / bioRxiv / official site) in this session and the details listed come from it. Most pages were truncated at ~100k characters, so Methods sections were often not read in full.
- **[S]** = confirmed only through search-result snippets or a secondary page (existence, venue and DOI are reliable; details are not).
- **[M]** = from memory, not checked in this session. Treat DOI and details as unverified until opened.

---

## 1. Metacell methods and how they were evaluated

### 1.1 Summary table

| Method | Venue / ID | Core idea | Datasets in paper | Metrics | Baselines | Status |
|---|---|---|---|---|---|---|
| **MetaCell** (Baran 2019) | Genome Biol, doi:10.1186/s13059-019-1812-2 | kNN graph on HVGs, resampled graph partition, outlier removal | PBMC, mouse/organism atlases | Within-metacell variance vs multinomial expectation (basis of INV) | none comparable at the time | [M] |
| **MetaCell-2 / MC2** (Ben-Kiki 2022) | Genome Biol, doi:10.1186/s13059-022-02667-1 | Divide-and-conquer over ~10k-cell piles; rare-gene-module piles to protect rare cells | Large atlases (MOCA etc.) | Scalability, INV-style homogeneity, outlier rate | MetaCell | [M]; properties confirmed via Bilous review [V] |
| **SuperCell** (Bilous 2022) | BMC Bioinformatics, doi:10.1186/s12859-022-04861-1 | Walktrap on PCA kNN graph; hierarchical graining levels | 4 scRNA-seq sets incl. 5 cancer cell lines (3,918 cells), T cells (40,560), tumor DCs | Purity; conservation of clustering (ARI), DE-gene recovery, annotation; time/memory | Random grouping, subsampling, MetaCell | [S] |
| **SEACells** (Persad 2023) | Nat Biotechnol, doi:10.1038/s41587-023-01716-9 (PMC10713451) | Kernel archetypal analysis on adaptive-Gaussian affinity matrix | 10x PBMC multiome, CD34+ HSPC multiome (~6.8k), full hematopoiesis multiome, mouse gastrulation (downsampled), lung adenocarcinoma, PBMC CITE-seq, BMMC, COVID-19 PBMC (175k cells, 40 donors) | **Compactness** (mean SD of diffusion components within metacell, lower better), **separation** (distance to nearest metacell in diffusion space), **purity**, robustness (NMI across initializations); downstream: peak-gene correlation vs GC-matched background, gene scores, TF activity, chromVAR, Palantir pseudotime, **rare-state recovery (types <0.2%)**, sample entropy among 10 NN for integration | MetaCell, MetaCell-2, SuperCell; Harmony/scVI + Milo for the cohort analysis | [V] |
| **MetaQ** (Li 2025) | Nat Commun, doi:10.1038/s41467-025-56424-6 (PMC11782697) | Autoencoder + learnable codebook (VQ); each entry reconstructs counts of assigned cells; usage-based entry re-initialisation | Human fetal atlas (~433k), BM CITE-seq (30.7k), mouse kidney multiome (14.5k), human pancreas (14.8k, 5 sources), PBMC perturbation (240k), thyroid cancer (46k) | Classifier **accuracy / balanced accuracy** trained on metacells; purity; compactness (within-metacell Pearson, size-weighted); separation; Louvain AMI/ARI/homogeneity after Harmony; cLISI/iLISI; **DE concordance (Kendall tau, Pearson)**; time/memory to 1M cells; **rare-type subsampling** (thyroid types down to ~0.01%) | SEACells, MetaCell-2, SuperCell, EpiCarousel, random subsampling | [V] |
| **mcRigor** (Liu & Li 2025) | Nat Commun, doi:10.1038/s41467-025-63626-5 (PMC12480752) | Not a partitioner: statistical test for heterogeneous ("dubious") metacells (mcDiv = deviation of feature-correlation matrix from identity vs double-permutation null); tunes graining level by DubRate vs ZeroRate | Semi-synthetic from bmcite CITE-seq; scATAC multiplets; 5 cell lines; COVID PBMC; HSPC multiome; Zman-seq; Drop-seq + smFISH; bulk + scRNA hESC | Dubious rate, zero rate, F-score for dubious detection, downstream co-expression / enhancer-gene / DE F-score | MetaCell, SEACells, SuperCell, MetaCell-2, MetaQ (semi-synthetic only) | [V] |
| **SuperSpot** (Teleman 2024) | Bioinformatics, doi:10.1093/bioinformatics/btae734 (PMC11725322) | Metacell idea for spatial: kNN graph on **coordinates**, edges weighted by expression similarity, walktrap; optional annotation-pure splitting | STARmap PLUS brain, Visium cortex and breast cancer, CosMx pancreas (48.9k cells), VisiumHD CRC and brain | ARI vs annotation, variability of deconvolved composition, intra-metaspot distance, size distribution, sparsity, time/memory | Random aggregation, 16 um grid bins | [V] |
| **scProto** (Golpayegani 2025) | ICLR 2025 LMRL **workshop**, openreview.net/forum?id=mTjWUeyll5; code github.com/theislab/scproto | **CVAE (from scPoli) + SwAV-style prototypes decoded into metacells**; per-batch SwAV loss; propagation (min-max) loss so rare types get a prototype | not listed on the pages read | scIB, **scGraph**, marker recovery | scIB-style integration methods | [V] abstract + README only |
| **COEM** (Mao 2022) | arXiv:2207.07734 | Multi-modal VAE latent + spectral clustering | Multiome | Compactness, separation, purity (SEACells definitions) | SEACells | [S] |
| **CAMP** (2025) | bioRxiv doi:10.64898/2025.12.11.693725 | Coreset-accelerated metacell partitioning | not read | not read | SuperCell, MC2, SEACells, MetaQ (per snippet) | [S] |
| **scDeepCluster-type deep clustering** | Tian 2019 Nat Mach Intell (doi:10.1038/s42256-019-0037-0) | ZINB autoencoder + DEC clustering loss | Standard labelled scRNA-seq sets | ARI, NMI, clustering accuracy | DEC, DCA+k-means, SIMLR etc. | [M] |

### 1.2 Review and toolkit

**Bilous, Herault, Gabriel, Teleman, Gfeller. "Building and analyzing metacells in single-cell genomics data." Mol Syst Biol 2024, doi:10.1038/s44320-024-00045-6 (PMC11220014). [V]** Toolkit: github.com/GfellerLab/MetacellAnalysisToolkit.

Metrics it defines and its caveats (these are the ones a metacell reviewer will expect):

| Metric | Definition | Caveat stated in the review |
|---|---|---|
| Purity | Fraction of cells from the most abundant annotated type | Needs annotation; ceiling effect (close to 1 for every tool at coarse labels) |
| Compactness | Variance of diffusion components within a metacell | **Latent-space dependent**: favours tools that build on PCA (SEACells, SuperCell) over gene-space tools (MetaCell, MC2); favours dense regions |
| Separation | Distance to nearest metacell in latent space | Latent dependent; **trades off with compactness** |
| INV (inner normalized variance) | Mean normalized gene variance within a metacell | Only annotation-free, latent-independent metric |
| Size distribution | Homogeneity of sizes | Very large metacells inflate detected genes and confound analyses |
| Representativeness | Even coverage of the manifold including sparse regions | Trades off with size homogeneity |
| Conservation of downstream results | Clustering ARI/AMI, DE overlap/AUC/TPR, pseudotime correlation, RNA-velocity angle, single-cell vs metacell | Requires verifying that metacell-level correlations also exist at single-cell level |

Other points from the review relevant to our claims:

- **Rare types**: metacells merge rare types into abundant ones at high graining, or MetaCell/MC2 discard them as outliers. Recommended graining 10-50 (median used in the literature ~80 for MetaCell, ~55 for others).
- **Batches**: two accepted workflows: (i) batch-correct then build metacells across samples; (ii) build per sample then integrate metacells (SEACells COVID analysis). No metacell tool handled batch natively as of the review. A method that builds cross-batch metacells directly is a gap, but scProto (workshop) and MetaQ + Harmony already touch it.
- **Spatial data is not discussed** in the review. SuperSpot is the same lab's later answer.
- Authors warn against silhouette/modularity for choosing metacell number.

### 1.3 What this means for our evaluation

- The de facto standard panel is: purity, compactness, separation (SEACells definitions), plus at least one downstream gain (peak-gene links, DE concordance, co-expression) and scalability. MetaQ added balanced accuracy and rare-type subsampling; mcRigor added a null-calibrated homogeneity test.
- "Within-cluster graph cohesion" on the same graph we train on is the kind of latent-dependent metric the review explicitly warns about. Report compactness/separation in a **neutral space not used for training** (e.g. diffusion components of raw-expression PCA, or held-out genes), plus INV and mcRigor DubRate, which need no latent space.

---

## 2. Niche-aware / spatial-context methods

### 2.1 Methods that find niche-dependent states within a cell type (novelty risk for claim 1)

| Method | Venue / ID | Output | What it claims | Datasets | Metrics / validation | Code | Risk |
|---|---|---|---|---|---|---|---|
| **BANKSY** (Singhal 2024) | Nat Genet, doi:10.1038/s41588-024-01664-3 (PMC10937399) [V] | Neighbour-augmented feature matrix -> PCA -> Leiden. lambda=0.2 "cell typing", 0.8 "domain" | **Explicitly shows cell-typing mode splitting one type by niche**: mature oligodendrocytes into white-matter vs grey-matter subclusters (hypothalamus MERFISH), fornix vs thalamic oligodendrocytes (hippocampus), submucosal M2-like macrophages (colon CosMx); nonspatial clustering did not separate them | Slide-seq v1/v2 cerebellum, hypothalamus MERFISH (486k cells), CRC MERSCOPE (677k), VeraFISH hippocampus, DLPFC Visium, STARmap, CODEX intestine, CosMx colon, scDesign2 simulation | ARI/NMI/MCC vs manual layers (DLPFC median ARI 0.518); validation of subtypes by DEGs and by **re-clustering independent scRNA-seq** | github.com/prabhakarlab/Banksy (R), Banksy_py [M] | **High** |
| **scVIVA** (Levy 2025; "nicheVI") | bioRxiv doi:10.1101/2025.06.01.657182 [V] | scvi-tools VAE: latent from expression that must also predict niche composition and niche expression; niche DE | "Fine-grained partitions of cells reflecting internal state and surrounding tissue": region-specific astrocyte modules, invasive-niche endothelium, tumour-adjacent vs immune-adjacent CD8 T cells | MERFISH brain (~250k), Xenium breast (~280k), MERSCOPE pan-cancer (~10M) | scIB (cell type and, per cell type, region as label); **coordinate-shuffle negative control** (shuffle positions within one cell type; LISI must collapse to random; BANKSY fails this test) | scvi-tools; github.com/LevyNat/scVIVA-reproducibility | **High** (closest in architecture and claim: expression-only encoder, spatial information as training target) |
| **SIMVI** (Dong 2025) | Nat Commun 16:2990, doi:10.1038/s41467-025-58089-7 (PMC11950362) [V] | Two latents: intrinsic (expression encoder) and spatial (GNN on neighbours); per-gene spatial-effect estimate via double ML; variance decomposition | Splits tumour cells and macrophages into spatial-effect-defined states; GC B-cell dark/light zone | MERFISH cortex MTG/STG, Slide-seqV2 hippocampus, Slide-tags tonsil and melanoma multiome, CosMx melanoma cohort (25 patients) | scIB-style (graph connectivity, batch silhouette, kBET, Leiden NMI/ARI, label silhouette) against layer / region labels; Kendall tau vs known layered axis for spatial effects | PyPI `simvi` | **High** |
| **MEcell** (Liu 2026) | Nucleic Acids Res 54:gkaf1477, doi:10.1093/nar/gkaf1477 (PMC12774649) [V] | Expression kNN graph re-ranked by microenvironment similarity -> Louvain; microenvironment index per cell | Clustering that gives cell identity shaped by microenvironment | 90 simulated scenarios (NB counts, concentric-layer layouts, "same" vs "different" microenvironment); CosMx, Xenium, MERSCOPE, VisiumHD, Slide-seqV2, Open-ST, MERFISH | ARI vs simulated truth; real data: marker / ISH agreement only | github.com/liuqivandy/MEcell | Medium-high |
| **SPACE** (Li 2024) | Cell Systems, "Tissue module discovery ... via cell-cell interaction-aware cell embedding", cell.com/cell-systems/fulltext/S2405-4712(24)00124-8 [S] (page returned 403) | Graph autoencoder embedding of expression + neighbours; clusters = "spatially informed cell subtypes" and tissue modules | Spatially informed subtypes of astrocytes / oligodendrocytes in MERFISH | MERFISH mouse brain (per snippet) | not read | PyPI `space-srt` | Medium-high |
| **scNiche** (Qian 2025) | Nat Commun, doi:10.1038/s41467-025-57029-9 (PMC11830827) [V] | Multi-view (expression, neighbour expression, neighbour composition) embedding -> niche labels | Niche labels; then shows macrophage / tumour phenotypes differ between niches | **scCube** simulations from multi-condition scRNA-seq; CODEX spleen, IMC, STARmap, MERFISH (3M cells), DLPFC, MIBI-TOF TNBC, Seq-Scope liver | ARI, macro-F1 | github.com/ZJUFanLab/scNiche [S] | Medium |
| **NiCo** (Agrawal 2024) | Nat Commun, doi:10.1038/s41467-024-54973-w [S] | Label transfer + niche composition regression + covariation of latent factors between neighbouring types | Extrinsic drivers of within-type state variation | Mouse embryo, intestine, liver | qualitative / known biology | nico-sc-sp.readthedocs.io | Medium |
| **MintFlow** (Akbarnejad 2025) | bioRxiv doi:10.1101/2025.06.24.661094 [S] | Flow-based generative model separating intrinsic vs microenvironment-induced expression | Microenvironment-induced gene programs; in-silico tissue perturbation | Atopic dermatitis, melanoma, ccRCC | not read | mintflow.readthedocs.io | Medium |
| **HEIST** (Madhu 2026) | ICLR 2026, arXiv:2506.11152 [V] | Hierarchical graph foundation model | Reports "spatially informed subclusters within L4-IT neurons" as a case study | 7 downstream datasets | NMI, F1, AUROC | see arXiv | Low-medium |
| **NOLAN** | ICLR 2025 (track not confirmed), iclr.cc/virtual/2025/37393 [S] | Self-supervised neighbourhood-aware cell representation | "variation within niches and dynamics at interfaces" | 8 cancer tissues | not read | n/a | Low-medium |

**Read on novelty.** The statement "one cell type is split by spatial niche when the niche changes expression" is already demonstrated by BANKSY (2024), SIMVI (2025), scVIVA (2025), MEcell (2026) and SPACE (2024). None of them produces metacells, none evaluates aggregation-level outcomes (DE power, sparsity, peak-gene links), and BANKSY/MEcell/SPACE require coordinates at assignment time. What remains ours: (a) metacell granularity, (b) assignment from expression only (so it transfers to dissociated cells, like scVIVA's encoder), (c) one model for both spatial and multi-batch settings. The paper should cite these five and compare directly to BANKSY and scVIVA at matched cluster number.

### 2.2 Niche / domain methods a reviewer expects as baselines or comparisons

| Method | Venue / ID | Output | Datasets | Metrics | Baselines used | Code |
|---|---|---|---|---|---|---|
| **CellCharter** (Varrone 2024) | Nat Genet, doi:10.1038/s41588-023-01588-4 [S] | Multi-scale neighbourhood aggregation of a (scVI-type) latent -> GMM niches | CODEX spleen, CosMx NSCLC, others | Domain ARI-type accuracy, cluster stability for choosing K | STAGATE, DR.SC, BayesSpace, UTAG, SEDR (unverified list) | github.com/CSOgroup/cellcharter [M] |
| **NicheCompass** (Birk 2025) | Nat Genet 57:897, doi:10.1038/s41588-025-02120-6 (PMC11985353) [V] | Graph VAE; embeddings = signalling-program activities; niche labels | seqFISH organogenesis, Slide-seqV2 hippocampus, CosMx NSCLC (~800k), Xenium breast, STARmap PLUS, MERFISH whole brain (8.4M), **SRTsim-based simulation with injected niche programs** | Six spatial-consistency / niche-coherence / batch metrics aggregated; F1 for recovered programs in simulation | GraphST, CellCharter, BANKSY, STACI | github.com/Lotfollahi-lab/nichecompass |
| **COVET / ENVI** (Haviv 2025) | Nat Biotechnol, doi:10.1038/s41587-024-02193-4; preprint PMC10153165 [V preprint] | COVET = niche gene-gene covariance; ENVI = CVAE joint embedding of spatial + scRNA, imputes genes and infers niche for dissociated cells | seqFISH gastrulation, osmFISH, ExSeq, MERFISH motor cortex | Imputation Pearson, MSSI, balanced accuracy of label transfer | Tangram, gimVI, NovoSpaRc, Scanorama | github.com/dpeerlab/ENVI [M] |
| **Nicheformer** (Tejada-Lapuerta / Schaar 2025) | Nat Methods 22:2525, doi:10.1038/s41592-025-02814-z [S] | Transformer foundation model (110M cells incl. 53.8M spatial) | SpatialCorpus-110M | Niche / region label prediction, neighbourhood density and composition prediction | Geneformer, scGPT, UCE | github.com/theislab/nicheformer [M] |
| **NCEM** (Fischer 2023) | Nat Biotechnol, doi:10.1038/s41587-022-01467-z [M] | Graph regression of a cell's expression on neighbour types; sender-receiver effects | MERFISH brain, MIBI-TOF, CODEX, Visium deconvolved | Held-out R2 of expression prediction vs non-spatial baseline | Non-spatial linear / nonlinear models | github.com/theislab/ncem |
| **MENDER** (Yuan 2024) | Nat Commun, doi:10.1038/s41467-023-44367-9 (PMC10770058) [S] | Multi-range cell-state frequency context -> domains; very fast | MERFISH ageing brain, 40-patient TNBC, others | NMI / ARI vs annotations, runtime | SpaGCN, SpaceFlow, STAGATE | github.com/yuanzhiyuan/MENDER [M] |
| **SpaGCN / STAGATE / GraphST** | Nat Methods 2021 doi:10.1038/s41592-021-01255-8; Nat Commun 2022 doi:10.1038/s41467-022-29439-6; Nat Commun 2023 doi:10.1038/s41467-023-36796-3 [M] | Spatial-domain embeddings / clusters | DLPFC, Slide-seq, Stereo-seq etc. | ARI / NMI vs manual layers | each other, BayesSpace | public |
| **Niche-DE** (Mason 2024) | Genome Biol 25, doi:10.1186/s13059-023-03159-6 (PMC10785550) [V] | Per (index type, niche type) niche-DE genes; niche-LR | Visium liver metastasis, Slide-seq cerebellum, CosMx NSCLC, Xenium breast | Type-I error QQ plots, power vs effect size and sample size (simulation, see section 4) | C-SIDE on real data | github.com/kaishumason/NicheDE [M] |
| **C-SIDE** (Cable 2022) | Nat Methods, doi:10.1038/s41592-022-01575-3 [S] | Cell-type-specific DE along a covariate (region, distance, neighbour density), mixture-aware | Slide-seq, MERFISH, Visium | Simulation FDR / power | n/a | spacexr |
| **2DE** (Levy 2025) | ICLR 2025 MLGenX **workshop**, iclr.cc/virtual/2025/37085 [V] | Filters niche-DE hits that are explained by neighbour contamination (segmentation errors) | Xenium breast | Precision of discoveries | upstream DE methods | scvi-tools |
| **MISTy** (Tanevski 2022) | Genome Biol, doi:10.1186/s13059-022-02663-5 [M] | Multi-view random-forest: how much of a marker is explained by intra / juxta / para views | IMC breast, Visium | Gain in R2 | n/a | mistyR |
| **SpiceMix** (Chidester 2023) | Nat Genet, doi:10.1038/s41588-022-01256-z [S] | NMF + hidden Markov random field metagenes | seqFISH+, STARmap, Visium, simulation | ARI | NMF, HMRF, Seurat | github.com/ma-compbio/SpiceMix |
| **Starfysh** (He 2025) | Nat Biotechnol, doi:10.1038/s41587-024-02173-8 [S] | Deep generative deconvolution with archetypes + histology; "hubs" | Visium breast cancer | Deconvolution accuracy on simulation | cell2location etc. | github.com/azizilab/starfysh |
| **NicheFlow** (Sakalyan 2025) | NeurIPS 2025, arXiv:2511.00977 [V] | Flow matching over niche point clouds across time | see section 5 | see section 5 | see section 5 | github.com/kristiyansakalyan/nicheflow |

**Contamination caveat that reviewers now raise.** scVIVA and 2DE both stress that in imaging-based data, apparent niche-dependent expression within a type is often **transcript mis-assignment from neighbours** (segmentation error). scVIVA re-segmented Xenium with Proseg; BANKSY validated subtypes by re-clustering independent dissociated scRNA-seq. Any claim (1) result on Xenium/CosMx/MERFISH needs one of these controls.

---

## 3. Benchmarks and accepted metrics

### 3.1 Spatial clustering / domain / niche benchmarks

| Benchmark | ID | Scope | Metrics | Notes |
|---|---|---|---|---|
| Yuan et al. 2024, "Benchmarking spatial clustering methods with SRT data" | Nat Methods 21:712, doi:10.1038/s41592-024-02215-8 [S] | 13 methods, 34 slices / 7 datasets | Accuracy: NMI, HOM, COM; continuity: ASW, CHAOS, PAS; marker scores | site sdmbench.drai.cn |
| Hu et al. 2024, "Benchmarking clustering, alignment, and integration methods for spatial transcriptomics" | Genome Biol, doi:10.1186/s13059-024-03361-0 (PMC11312151) [V] | 16 clustering methods (incl. BANKSY), 10 datasets / 68 slices | ARI, NMI, AMI, HOM; ASW, CHAOS, PAS, SCS | BASS best accuracy; BANKSY high on accuracy, continuity and runtime; warns that methods are overfit to DLPFC |
| Niche-identification benchmark (Wang et al. 2026) | bioRxiv doi:10.64898/2026.02.27.708202 [V], preprint | 16 methods (BANKSY, MENDER, CellCharter, NicheCompass, scNiche, STACI, Novae, Nicheformer ...) on expert-annotated CosMx lymph node + simulations | ARI, macro-F1, composition similarity, connectivity, silhouette | Most methods fail to recover expert niches at default settings; MENDER, NicheCompass, STACI rank highest |
| Spatial batch-integration benchmark (2026) | bioRxiv doi:10.64898/2026.01.12.699017 [S] | 11 integration methods on a large cancer spatial atlas | not read | relevant if we show multi-sample spatial results |
| Open Problems (Luecken et al. 2025) | Nat Biotechnol 43:1035, doi:10.1038/s41587-025-02694-w; openproblems.bio [S] | 12 tasks incl. batch integration, spatial decomposition, spatially variable genes | task specific | No "niche-dependent state" or "metacell" task exists; cannot cite a leaderboard |
| iSTBench | not found by search | n/a | n/a | **Unverified: could not confirm existence under this name** |
| "SpatialBench" | arXiv:2512.21907 [S] | Benchmark of **AI agents** on spatial analysis tasks, not of methods | n/a | Not relevant as a method benchmark |

Known criticisms (from the secondary synthesis at liudengzhang.github.io/awesome-spatial-omics-niche and from Hu et al.) [V secondary]:

- DLPFC layer ARI tests contiguous anatomical domains, not niches; a high DLPFC score says little about distributed niches in tumours.
- No spatial transcriptomics dataset has community-accepted expert niche labels. Closest: Schurch 2020 CRC CODEX neighbourhoods (themselves derived from a composition-clustering method, so partly circular) and the 2026 lymph-node CosMx annotation.
- ARI between methods that define "niche" differently is not meaningful.

### 3.2 Integration benchmarks and rare-population metrics

| Item | ID | What it provides | Known issues |
|---|---|---|---|
| **scIB** (Luecken 2022) | Nat Methods, doi:10.1038/s41592-021-01336-8 (PMC8748196) [V] | 14 metrics. Batch: PCR, batch ASW, graph connectivity, iLISI, kBET. Label: NMI, ARI, cell-type ASW, cLISI, **isolated-label F1**, **isolated-label ASW**. Label-free: cell cycle, HVG, trajectory. Splatter simulations (6 and 16 batches) | Isolated label = label present in the **fewest batches**, not the least abundant; F1 is the **best over Louvain resolutions 0.1-2** (optimistic, resolution-tuned); on many datasets it reduces to one or two labels, hence high variance |
| **Silhouette critique** (Rautenstrauch & Ohler) | Nat Biotechnol, doi:10.1038/s41587-025-02743-4; preprint doi:10.1101/2025.01.21.634098 [S] | Shows batch ASW gives near-maximal scores regardless of integration; silhouette fails with nested batch effects and non-spherical clusters. Proposes **BRAS** (batch-removal-adapted silhouette) and recommends **CiLISI + ARI**; warns against single aggregate scores | Any ASW-based number we report will draw this citation from reviewers |
| **scIB-E** (Yi et al. 2025) | Genome Biol, doi:10.1186/s13059-025-03869-z [S] | Adds **intra-cell-type conservation** metrics (does integration keep variation within a type); validated with multi-layer annotations | New; directly relevant to "keeps fine states" |
| **Balanced metrics** (Maan et al. 2024) | Nat Biotechnol, doi:10.1038/s41587-023-02097-9; code github.com/hsmaan/balanced-clustering [S] | **bARI, bAMI, balanced homogeneity / completeness / V-measure**: each ground-truth type weighted equally. Iniquitate pipeline: downsample or ablate one type in one batch and measure effect | Still needs labels; exact formulas not opened in this session |
| **scGraph** (Wang, Leskovec, Regev 2025) | Nat Biotechnol "Limitations of cell embedding metrics assessed using drifting islands"; preprint doi:10.1101/2024.04.02.587824; code github.com/genentech/islander [S] | Shows a model can top scIB while distorting biology; scGraph compares cell-type affinity graph of an embedding to a per-batch consensus graph | Assumes functionally similar types are close; needs labels |
| **rBET** | Commun Biol, doi:10.1038/s42003-025-07947-7 [S] | Reference-informed batch test sensitive to over-correction | less adopted |
| **HLCA** (Sikkema 2023) | Nat Med, doi:10.1038/s41591-023-02327-2 [M] | Benchmarked 12 integration methods with scIB on lung; rare types (ionocytes, tuft, neuroendocrine) recovered by iterative re-clustering and checked with marker-based precision / recall | **Unverified in this session** (search did not return the rare-type analysis) |
| **Coralysis** (2025) | PMC12614221 [S] | Integration method aimed at imbalanced cell types; useful as a competing claim for (2) | n/a |
| Multi-sample rare-cell benchmark (2025) | Genes, doi:10.3390/genes17010031 (PMC12840603) [S] | Compares per-sample, pooled, batch-corrected-pooled rare detection with CellSIUS, GapClust, GiniClust, scCAD, SCISSORS, scGPT + isolation forest; finds batch-corrected pooling best | Runs **against** our claim (2) framing; must be cited and addressed |

### 3.3 Rare-cell detection papers and their ground truth

| Method | ID | Ground truth used | Metrics |
|---|---|---|---|
| **scCAD** (Xu 2024) | Nat Commun 15:7561, doi:10.1038/s41467-024-51891-9 (PMC11364754) [V] | 25 real datasets, labels from original studies, rare types well under 1%; artificial 2,500-cell set with 1% minor type; **293T/Jurkat mixture subsampled to 1% Jurkat**; DE-gene-count sweep | **F1 on rare types** (primary), rare-type accuracy, G-mean, Cohen kappa, MCC; a type counts as found if >30% of its cells are recovered |
| GiniClust (Jiang 2016; GiniClust3 2020) | Genome Biol doi:10.1186/s13059-016-1010-4 [M] | Known rare populations, simulated mixtures | recovery of known population |
| FiRE (Jindal 2018) | Nat Commun doi:10.1038/s41467-018-07234-6 [M] | 293T/Jurkat titration (genotype-derived labels), downsampled PBMC types | F1 |
| CellSIUS (Wegmann 2019) | Genome Biol doi:10.1186/s13059-019-1739-7 [S] | Mixture of 8 cell lines with known identity at controlled rare fractions | specificity / selectivity |
| CIARA (Lubatti 2023) | Cell Systems [M], not found by search | Gastrulation rare types (PGCs etc.) | MCC |
| scSID | not found by search | **Unverified** | n/a |
| **RareQ** (2025) | Zenodo 17190972; github.com/fabotao/RareQ; journal not confirmed [S] | Simulated and real datasets incl. Xenium | accuracy, sensitivity |

Pattern: the accepted ground truths are (i) cell-line or genotype mixtures at a controlled fraction, (ii) a well-annotated type **downsampled** to a target frequency, (iii) author annotations for types below ~1%. Primary metric is per-type F1 (or MCC); a titration curve over frequency is the standard figure.

### 3.4 Robust vs criticised

| Considered robust / safe to report | Criticised or fragile |
|---|---|
| ARI / AMI / NMI against **independent** labels, with balanced variants (bARI/bAMI) when classes are imbalanced | Plain ARI on imbalanced data (dominated by large types) |
| Per-type recall / F1 / balanced accuracy with a frequency titration and seeds | Single-number rare F1 on one or two labels (unstable); resolution-optimised F1 without saying so |
| cLISI / iLISI, CiLISI, graph connectivity, BRAS | Any ASW / silhouette (batch or label); kBET at scale |
| INV and mcRigor DubRate for metacell homogeneity; purity as a sanity check | Compactness / separation computed in the method's own latent or graph; purity alone (ceiling) |
| Single-cell vs metacell conservation with a **null** (random grouping at same size distribution) | Correlation of fold changes between metacells and their own member cells without a null: averaging alone raises it |
| Simulation / semi-synthetic recovery with known truth plus a negative control (coordinate shuffle) | Niche purity where the niche label comes from the same embedding used in training |
| DLPFC only as one of several datasets | DLPFC-only spatial evaluation |

---

## 4. Semi-synthetic and simulation approaches with known ground truth

| Approach | Used by | Design | Suits |
|---|---|---|---|
| **Multiplicative niche spike-in on real spatial data** | Niche-DE, Genome Biol 2024 [V] | Take real Visium data, compute expected expression, multiply index-type expression by exp(beta x effective niche) for 2,000 genes, beta = 0.1-1, draw NB counts; null set with beta = 0; bootstrap to 1k-10k observations; 25% spatial bleeding via SpotClean model | Claim 1: power / FDR vs effect size; directly gives a titration of "how strong must the niche effect be" |
| **SRTsim with injected niche-specific gene programs** | NicheCompass, Nat Genet 2025 [V]; SRTsim: Zhu, Shang, Zhou, Genome Biol 2023, doi:10.1186/s13059-023-02879-z [S] | 10,000 cells, 8 niches, 1,105 genes; ground-truth programs added with an additive model over k=6 neighbourhoods; F1 for recovered programs | Claim 1 with spatial pattern control |
| **scCube** | scNiche, Nat Commun 2025 [V]; scCube: Qian et al., Nat Commun 2024, doi:10.1038/s41467-024-49445-0 [S] | Place cells from **multi-condition scRNA-seq** into spatial niches so that the same cell type carries condition-specific expression in different niches; vary continuity, composition complexity, dropout | **Best fit for claim 1**: real expression differences within a type (e.g. stimulated vs control PBMC), spatial layout fully known, and segmentation contamination is absent by construction |
| **Coordinate shuffle within a cell type (negative control)** | scVIVA 2025 [V] | Permute positions among cells of one type; any niche separation must vanish | Addresses circularity: shows separation is driven by expression, not by leaking coordinates. BANKSY fails it |
| **NB simulation with designed layouts** | MEcell, NAR 2026 [V] | Concentric layers, "same" vs "different" microenvironment, scattered cells; vary transcriptional distinction and dispersion; 90 scenarios; ARI | Simple, fully synthetic; weaker with reviewers than semi-synthetic |
| **scDesign2 / scDesign3 spatial** | BANKSY used scDesign2 fitted to STARmap [V]; scDesign3: Song et al., Nat Biotechnol 2024, doi:10.1038/s41587-023-01772-1 [M] | Fit marginals + copula to real data, regenerate with altered spatial covariate | Realistic counts with a tunable spatial effect |
| **scMultiSim** | Li et al.; preprint PMC10543280; journal version reported in Nat Methods 2025 [S, venue unverified] | GRN + cell-cell interaction + spatial layout simulator | Ground-truth neighbour-induced expression |
| **Splatter** | scIB simulations (6-batch and 16-batch) [V]; Zappia 2017 Genome Biol doi:10.1186/s13059-017-1305-0 [M] | Groups with controlled DE probability, batch effects, group proportions | Claim 2: rare group at a set fraction with a set separation from its parent |
| **Downsampling a real annotated population** | SEACells (gastrulation atlas downsampled; states <0.2%) [V]; MetaQ (thyroid types to ~0.01%) [V]; scCAD / FiRE (Jurkat at 1%) [V / M]; Maan et al. Iniquitate (ablate or downsample one type in one batch) [S] | Titrate frequency of a known type, measure whether it keeps its own cluster / metacell | **Best fit for claim 2**; do it per batch (rare in one batch, absent in others) to mimic the integration failure mode |
| **Semi-synthetic contamination for homogeneity tests** | mcRigor (bmcite-based) [V] | Build metacells of known purity to test detection of heterogeneous metacells | Checks our metacells are not merging states |
| **Independent-modality validation** | SEACells (CITE-seq protein as truth), mcRigor (smFISH), BANKSY (re-cluster dissociated scRNA-seq) [V] | Truth from a modality not used in training | Strongest non-circular evidence for real data |

Suggested combination for the paper: (a) scCube-style or Niche-DE-style semi-synthetic with effect-size titration and the coordinate-shuffle null for claim 1; (b) per-batch downsampling titration of an annotated type (plus one Splatter sweep) for claim 2; (c) one real dataset per claim with labels from an independent source (anatomical region, protein, or dissociated reference).

---

## 5. ML-venue precedents and deadlines

### 5.1 Examples (2024-2026)

| Paper | Venue | Datasets | Baselines | Main table / figure | Ablations | Bio case study |
|---|---|---|---|---|---|---|
| **NicheFlow** (Sakalyan et al.) | NeurIPS 2025 main; arXiv:2511.00977 [V] | 3 (Stereo-seq mouse embryo, Stereo-seq axolotl brain, MERFISH brain ageing) | 3 (+ moscot in case study) | Table 1: mean +/- SD over 5 seeds of 1NN-F1, PSD, SPD for 4 models x 3 objectives x 3 datasets | Objective variants, lambda sweep, OT and region ablations (appendix) | Yes, short (spinal cord and neural-crest trajectories vs moscot) |
| **Celcomen** (Megas et al.) | ICLR 2025 main; arXiv:2409.05804 [S] | Simulation with known gene-gene interactions; fetal spleen Xenium; glioblastoma; Perturb-map lung | Mostly a shuffled-data random baseline | Identifiability (Spearman 0.5-0.6 across slides); counterfactual vs measured (Spearman 0.28-0.47, p = 0.0079) | limited | Yes |
| **CFGen** (Palma et al.) | ICLR 2025 main; arXiv:2407.11734 [V] | 7 (PBMC3K, dentate gyrus, Tabula Muris, HLCA, PBMC10K multiome, NeurIPS-2021 BM, C. elegans, PBMC COVID) | scVI, scDiffusion, scGAN, MultiVI, PeakVI, scANVI, scPoli | Table 1-2: MMD and Wasserstein; Table 3: scIB batch / bio scores; Fig. 4: **per-type recall gain for rare types after augmentation** | Guidance-strength sweeps only | No |
| **HEIST** (Madhu et al.) | ICLR 2026 main; arXiv:2506.11152 [V] | Pretrain 22.3M cells; 7 downstream | STAGATE, GraphST, scFoundation, CellPLM, Novae, scGPT-spatial | Tables: imputation Pearson, tissue-level AUROC, annotation F1, clustering NMI | 8-component ablation table | Yes, short (niches across Braak stages) |
| **CellPLM** (Wen et al.) | ICLR 2024 main; bioRxiv doi:10.1101/2023.10.03.560734 [V] | ~9 across 5 tasks | 3-8 per task | Per-task tables: ARI/NMI, RMSE/MAE, Pearson, macro-F1 | None formal | No |
| **scCello** (Yuan et al.) | NeurIPS 2024 (repo says spotlight; track not confirmed from the page); arXiv:2408.12373 [V] | Pretrain 22M; 1 ID + 6 OOD sets; marker and drug-response sets | Geneformer, scGPT, scTab, UCE, Seurat, Harmony, scVI, scANVI | Tables: NMI/ARI/ASW AvgBio; accuracy / macro-F1; AUROC; PCC | Loss-term ablation table | No |
| **scSSL-Bench** (Ovcharenko et al.) | ICML 2025 spotlight; arXiv:2506.10031 [V abstract] | 9 | 19 SSL methods | Benchmark tables (scIB-type) for batch correction, annotation, missing-modality prediction | Augmentation study | No |
| **scProto** | ICLR 2025 LMRL workshop [V] | n/a | n/a | scIB and scGraph | n/a | No |
| **2DE** | ICLR 2025 MLGenX workshop [V] | Xenium breast | DE methods | Precision of discoveries | n/a | Yes |
| **LLOKI, TissueMosaic, SIID** | RECOMB 2025 (55 of 339 accepted); proceedings in Genome Research [S] | not read | not read | not read | n/a | n/a |
| "Identifying Cellular Niches in Spatial Transcriptomics" | ACL 2025 long paper, aclanthology.org/2025.acl-long.455 [S, PDF too large to open] | not read | not read | not read | n/a | n/a |

Pattern across accepted main-track papers: 3-7 datasets, 3-7 baselines, mean +/- SD over seeds in one main table, a component ablation table, and at most a short biological case study. Simulation with known truth is common when the claim is about recovering a mechanism (Celcomen). scIB is the default integration table; newer papers add scGraph. None of the ML-venue precedents found is a metacell paper, so the metacell-specific panel must come from the journal literature (section 1).

### 5.2 Deadlines, mid-January to mid-February 2027

| Venue | Deadline | Source | Status |
|---|---|---|---|
| **ICML 2027** (Jul 31 - Aug 6, 2027; Rio de Janeiro per third-party sites) | Abstract **Jan 14, 2027**; full paper **Jan 22, 2027** (AoE) | icml.cc/Conferences/2027/Dates | **Verified on official page** (location not shown on that page) |
| **ISMB/ECCB 2027** proceedings (Jul 18-22, Copenhagen) | **Jan 14, 2027**, 23:59 AoE, no extension; published in Bioinformatics | iscb.org/ismbeccb2027/call-for-submissions/proceedings | **Verified on official page** |
| **KDD 2027** research track, cycle 2 (Aug 2027, San Jose) | "February 2027", exact day not posted | kdd2027.kdd.org/research-track-call-for-papers (lists only cycle 1: Jul 19 / Jul 26, 2026) | **Unverified** |
| **UAI 2027** | ~Feb 12, 2027, projected by an aggregator from prior cycles (UAI 2026 was Feb 25; UAI 2025 was Feb 10) | opencurious.com | **Unverified, no official call found** |
| IJCAI 2027 | An aggregator shows 2027-01-04 with unclear column meaning | myhuiban.com | **Unverified** |
| RECOMB 2027 (May 17-20, Toronto) | Abstract Oct 28, 2026; paper Nov 4, 2026 | recomb.org/recomb2027/keydates_and_deadlines | Verified; **already passed** |
| ACM BCB 2027 (Aug 10-13, Boston) | Abstract Mar 19; paper Mar 26, 2027 | conferences.databio.org | Third-party; outside the window |
| NeurIPS 2027 | not announced (historically mid-May) | n/a | n/a |

Note that ICML abstract registration and the ISMB proceedings deadline fall on the same day (Jan 14). Both venues forbid dual submission of the same paper.

---

## 6. Recommendations

### 6.1 Baselines likely missing

1. **BANKSY (lambda = 0.2) + Leiden at matched cluster number**, and BANKSY embedding fed to SEACells / MetaQ. Answers "is a metacell-specific model needed, or does any metacell tool on a niche-aware embedding do the same".
2. **scVIVA** (and/or SIMVI) latent + over-clustering. Closest prior art: expression-only encoder trained with a spatial objective.
3. **MetaQ** as the deep-learning metacell baseline, alongside SEACells, SuperCell, MetaCell-2; **SuperSpot** for spatial.
4. **scProto** (CVAE + prototypes -> cross-batch metacells with a rare-type loss). Closest architecture; workshop paper only, but from a well-known group.
5. For claim 2: **per-sample SEACells + Harmony** (the SEACells paper's own workflow), **scVI / scANVI / scPoli + over-clustering**, and one rare-cell detector (**scCAD**) run on batch-corrected pooled data.

Also worth one row each: MEcell (parameter-free spatial cell typing), CellCharter and MENDER (fast niche labels to use as independent niche annotation), Niche-DE (as an evaluator, see below).

### 6.2 Metrics

1. **Semi-synthetic recovery with titration + coordinate-shuffle null** (claim 1). Balanced ARI / per-niche F1 of the within-type split as a function of injected effect size, with the scVIVA shuffle control. Known truth removes circularity.
2. **Independent-label niche separation on real data** (claim 1). Within one annotated type, balanced accuracy of metacell membership against niche labels that did not come from the training graph (anatomical region, expert annotation, or CellCharter / MENDER labels), plus recovery of Niche-DE / C-SIDE genes at metacell vs single-cell level, compared with size-matched random grouping.
3. **Standard metacell panel in a neutral space**: purity, compactness, separation (SEACells definitions on held-out representation), INV, size distribution, and **mcRigor dubious rate**. Required for comparability with SEACells / MetaQ.
4. **Rare-state titration** (claim 2): per-type recall / F1 and MetaQ-style balanced accuracy of majority-vote labels as a function of downsampled frequency, per batch, over seeds; summarised with **bARI / bAMI** and scIB isolated-label F1 (state the resolution rule).
5. **Integration quality without silhouette**: cLISI / iLISI or CiLISI, graph connectivity, BRAS, **scGraph**, and scIB-E intra-cell-type conservation; plus DE concordance (Kendall tau, as in MetaQ) as the downstream-gain measure.

### 6.3 Novelty risks

- Claim 1 as a phenomenon is already published by BANKSY, SIMVI, scVIVA, MEcell and SPACE. Position the contribution as metacell-level aggregation with expression-only assignment, and show a downstream gain those methods cannot give (DE power per niche, sparsity reduction, transfer to dissociated cells).
- The architecture overlaps scProto (CVAE + prototypes -> metacells, batch-aware, rare-type loss) and MetaQ (codebook = prototypes). The graph-affinity objective and the spatial use case are the distinguishing parts.
- The 2025 multi-sample rare-cell benchmark reports that batch-corrected pooling is the best strategy for rare-cell detection, which cuts against the framing of claim 2; scope the claim to specific failure modes (rare in one batch, close to an abundant type), following Maan et al.
- Segmentation contamination can fake niche-dependent expression in imaging data (scVIVA, 2DE). Needs a control.

### 6.4 Gaps in this survey

- Not opened: CellCharter, Nicheformer, NCEM, MISTy, SpiceMix, Starfysh, C-SIDE, SPACE, MetaCell, MetaCell-2, HLCA, CIARA, GiniClust, FiRE, scDesign3, Splatter primary pages (marked [S] or [M]).
- Not found: iSTBench, scSID.
- No dedicated peer-reviewed benchmark of metacell methods beyond the Bilous review and mcRigor was found; no spatial metacell method other than SuperSpot was found. Two searches each; absence is not proof.
- ML-venue list is biased toward papers that surfaced in search; ICML main-track single-cell method papers other than scSSL-Bench were not confirmed.
