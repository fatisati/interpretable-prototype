# Literature assessment of the 24 ranked candidates: Vannan et al. 2025 Xenium (pulmonary fibrosis)

**Date.** 2026-11-28.

**Order of work.** The ranking and the candidate list in `candidates_ranked_before_literature.csv` were fixed before this literature step. Nothing here changed the rank, the list, or any gene. This file only adds an assessment per candidate.

**Inputs read.** `candidates_ranked_before_literature.csv`, `discovery/controls/vannan2025_xenium.md` (what the paper itself reports), and the panel/label list.

**How it was done.** Web search plus opening the papers (PubMed Central full text where available) and the Europe PMC public search API to confirm each citation's DOI and PMID and to read abstracts. No analysis was run on the dataset. No software versions matter for this file (no computed result).

**Evidence levels used below.**
- `[full text]` = I opened the full text and the statement is in it.
- `[abstract]` = I read only the abstract.
- `[snippet]` = I saw only a search-engine summary of the paper; the citation (DOI/PMID) is confirmed, the content is not.
- `[memory]` = stated from background knowledge, not checked in this session.

**Fields that are unverified (read this before using the table).**
1. `novelty` = "not in the Vannan paper" means not in its main text, figures legends or extended-data legends. Its Supplementary Tables (7-9, 19) were not available, so a candidate could still be in a supplementary gene list.
2. `interest_and_actionability`: "no trial found" is from web search only. ClinicalTrials.gov and EU CTR were not queried directly.
3. Candidate 5: that CD103+ CD8 T cells have lower GZMK and KLRG1 than CD103- cells was not found in any paper I opened (Piet 2011 reports perforin and granzyme B only). Lower KLRG1 in lung TRM is from a review snippet.
4. Candidates 1, 2, 10, 21, 22: the marker split "pericyte = PDGFRB high / ACTA2 low, smooth muscle = ACTA2 high" was not read in a primary human lung paper (the relevant part of Travaglini 2020 was beyond what I could read). Adams 2020 separates the two with other genes (RGS5, COX4I2 versus DES, ACTG2, PLN) `[full text]`.
5. Candidate 9: AXL on airway macrophages (Fujimori 2015, Grabiec 2017) and the two interstitial macrophage subsets (Chakarov 2019, Schyns 2019) are `[snippet]` only; Ural 2020 is `[abstract]`.
6. Candidate 6: Cruz 2021 is `[snippet]` only (a research letter with no abstract).
7. Candidate 7: Watanabe 2025 is `[abstract]` only (publisher page refused the fetch).
8. Candidate 23: Kontodimas 2026 is a preprint, `[abstract]` only, not peer reviewed.
9. `[memory]` statements: MMP7 and CCL18 as blood biomarkers of IPF; SOD2 as an NF-kB-driven gene that is high in neutrophils and monocytes; RNASE1 and EPAS1 being high in endothelium; nintedanib inhibiting PDGF receptors; AXL on airway basal cells (Fujino 2017, `[snippet]`).

## Summary table

| rank | cell type | region | most likely explanation | novelty | actionability |
|---|---|---|---|---|---|
| 1 | SMCs/Pericytes | Artery | label granularity / composition | reported elsewhere, well established | none specific |
| 2 | SMCs/Pericytes | Muscularized Artery | label granularity / composition | reported elsewhere, well established | none specific |
| 3 | Alveolar FBs | Artery | label granularity / composition | no report found | none found |
| 4 | Alveolar FBs | Muscularized Artery | label granularity / composition | no report found | none found |
| 5 | CD8+ T-cells | Small Airway | known niche-dependent state | reported elsewhere, well established | none in PF; GZMK side is of interest |
| 6 | NK/NKT | Mixed Inflammation | label granularity / composition | reported elsewhere, limited evidence | none found |
| 7 | Activated Fibrotic FBs | Minimally Remodeled Alveoli | label granularity / composition | no report found (for this location) | WNT5A: none clinical; PAK preclinical |
| 8 | Alveolar FBs | Fibroblastic Focus | known niche-dependent state | reported elsewhere, well established | generic antifibrotics only |
| 9 | Interstitial Macrophages | Small Airway | known niche-dependent state | reported elsewhere, limited evidence | AXL inhibitors preclinical in PF |
| 10 | SMCs/Pericytes | Minimally Remodeled Alveoli | label granularity / composition | reported elsewhere, well established | none specific |
| 11 | Venous | Minimally Remodeled Alveoli | label granularity / composition | reported elsewhere, well established | none found |
| 12 | Alveolar FBs | Mixed Inflammation | known niche-dependent state | reported elsewhere, limited evidence | CCN2 antibody failed phase 3 |
| 13 | Basal | Small Airway | spillover or technical | reported elsewhere, limited evidence | MMP7 biomarker only |
| 14 | Activated Fibrotic FBs | Fibrosis | label granularity / composition | reported elsewhere, limited evidence | none found |
| 15 | Alveolar FBs | Venule | label granularity / composition | no report found | none found |
| 16 | Basal | Remodeled Epithelium | spillover or technical | reported elsewhere, limited evidence | MMP7 biomarker only |
| 17 | Activated Fibrotic FBs | Fibroblastic Focus | known niche-dependent state | reported in the Vannan paper | none clinical for CTHRC1/POSTN |
| 18 | Capillary | Fibrosis | plausibly new state | reported elsewhere, limited evidence | none clinical; SPARCL1 mechanistic |
| 19 | Interstitial Macrophages | Fibrosis | label granularity / composition | reported elsewhere, limited evidence | none found |
| 20 | Interstitial Macrophages | Muscularized Artery | spillover or technical | no report found | none found |
| 21 | SMCs/Pericytes | Airway Smooth Muscle | label granularity / composition | reported elsewhere, well established | none specific |
| 22 | SMCs/Pericytes | Venule | label granularity / composition | reported elsewhere, well established | none specific |
| 23 | Venous | Fibrosis | known niche-dependent state | reported elsewhere, limited evidence | ACKR1 inhibition preclinical (preprint) |
| 24 | Venous | Small Airway | label granularity / composition | reported elsewhere, well established | none found |

Counts: label granularity / composition 14; known niche-dependent state 6; spillover or technical 3; plausibly new state 1.

## Per-candidate assessment

Citations are given by short key; the full list with DOI and PMID is at the end.

### 1. SMCs/Pericytes in Artery (ACTA2 up; MEG3, COL1A2, LUM, CD44, DCN, COL3A1 down)
- **most_likely_explanation:** label granularity / composition. The label merges vascular smooth muscle, airway smooth muscle and pericytes; arterial walls hold smooth muscle (ACTA2 high), the rest of the tissue holds mostly capillary pericytes. The collagen/LUM/DCN decrease is likely less fibroblast spillover inside a compact muscle wall than in fibrotic interstitium.
- **literature_support:** Adams 2020 separates smooth muscle (DES, ACTG2, PLN) from pericytes (RGS5, COX4I2) as distinct cell types, dissociated single-cell `[full text]`. Travaglini 2020 localises pericytes to alveoli by smFISH (COX4I2) `[full text]`. Nothing reports an arterial "state" of a single mural cell type beyond this.
- **novelty:** reported elsewhere, well established (as two cell types, not as a state).
- **interest_and_actionability:** Low. PDGF receptor signalling in mural cells is hit by nintedanib (approved for IPF) `[memory]` and by inhaled seralutinib in pulmonary arterial hypertension (Frantz 2021, phase 2 design paper), but this candidate adds nothing to that.
- **suggested_check:** Split the label into two groups by ACTA2 versus PDGFRB/CSPG4 (all in panel) and re-run the test inside each group; the candidate should vanish.

### 2. SMCs/Pericytes in Muscularized Artery (ACTA2 up; collagens, CD44, MEG3, DCN, LUM, PTGDS down)
- **most_likely_explanation:** label granularity / composition. Same as candidate 1; a muscularized artery is by definition more smooth muscle.
- **literature_support:** as candidate 1.
- **novelty:** reported elsewhere, well established.
- **interest_and_actionability:** Low; none specific.
- **suggested_check:** same split as candidate 1.

### 3. Alveolar FBs in Artery (LUM, PTGDS, COL3A1, COL1A2, DCN, PDGFRA, CD44 all down)
- **most_likely_explanation:** label granularity / composition. Every fibroblast identity gene falls and nothing rises, which is what a cell that is not really an alveolar fibroblast looks like: perivascular cells (smooth muscle, adventitial fibroblasts) given the default fibroblast label. A technical cause (fewer counts per nucleus in dense vessel wall) would give the same picture.
- **literature_support:** Travaglini 2020: alveolar fibroblasts localise to alveoli, adventitial fibroblasts (SFRP2, PI16, SERPINF1) around vessels, by smFISH `[full text]`. Tsukui 2020: adventitial, peribronchial and alveolar fibroblasts are anatomically separate subsets `[snippet]`. Vannan 2025 labels PI16+/MFAP5+ adventitial fibroblasts near vessels (row VAN19). No paper reports alveolar fibroblasts losing these genes next to arteries.
- **novelty:** no report found.
- **interest_and_actionability:** Low; none found.
- **suggested_check:** Compare total counts per nucleus and ACTA2, PI16, MFAP5 in these cells against Alveolar FBs elsewhere and against the SMCs/Pericytes and Adventitial FBs labels in the same regions.

### 4. Alveolar FBs in Muscularized Artery (PTGDS, LUM, MEG3, DCN, COL1A2, CD44, SOD2 down)
- **most_likely_explanation:** label granularity / composition. Same pattern and same reading as candidate 3; only 7 patients.
- **literature_support:** as candidate 3.
- **novelty:** no report found.
- **interest_and_actionability:** Low; none found.
- **suggested_check:** as candidate 3.

### 5. CD8+ T-cells in Small Airway (ITGAE up; GZMK, KLRG1 down; COL1A2, LUM, PTGDS, VIM down)
- **most_likely_explanation:** known niche-dependent state. CD103 (ITGAE)+ tissue-resident memory CD8 T cells sit inside airway epithelium. The COL1A2/LUM/PTGDS decrease is spillover (T cells in epithelium have no fibroblast neighbours); VIM may be the same.
- **literature_support:** Piet 2011: CD103+ CD8 T cells lie within small-airway epithelium above the basement membrane (immunohistochemistry, spatial) and have low perforin and granzyme B compared with CD103- cells (flow cytometry) `[full text]`. Hombrink 2016: CD103+ CD8 TRM "reside within the epithelial barrier of human lungs" with a distinct transcriptome (sorted cells, dissociated) `[abstract]`. Snyder 2019: CD103+ TRM in human airways, single-cell, dissociated airway samples `[abstract]`. GZMK and KLRG1 being lower in the CD103+ subset: not verified (see header). In fibrosis specifically: Yue 2026 reports GZMK+ CD8 T cells enriched in IPF lung with a profibrotic role (dissociated single-cell plus mouse knockout) `[abstract]`; it does not place them relative to airways.
- **novelty:** reported elsewhere, well established (not in the Vannan paper, which makes no within-T-cell claim).
- **interest_and_actionability:** The airway TRM itself is textbook. The useful reading is the reverse: the GZMK-high, KLRG1-high CD8 cells are the non-airway (interstitial/fibrotic) ones, and GZMK+ CD8 cells have just been tied to IPF progression (Yue 2026; that paper tests a TGF-beta receptor/ALK4 inhibitor, TEW-7197, in mice). No drug in PF targets CD103 or GZMK; none found.
- **suggested_check:** In this dataset, GZMK versus ITGAE in CD8 T cells as a function of distance to the nearest epithelial cell, after dropping the fibroblast genes; then ask which regions hold the GZMK-high cells (Fibrosis? TLS?).

### 6. NK/NKT in Mixed Inflammation (IL7R up; NKG7, CCL5, GNLY, GZMA, FGFBP2, GZMB down)
- **most_likely_explanation:** label granularity / composition. IL7R up with the whole cytotoxic set down is the signature that separates innate lymphoid cells and CD56-bright NK cells (and T cells) from cytotoxic CD56-dim NK cells, so the mix inside the label most likely shifts in inflamed regions. IL7R spillover from the dense T cells around is a second, technical, explanation.
- **literature_support:** Lopes 2022: IL7R, LTB, RGS1 distinguish ILC1 from NK cells, which are defined by NKG7, GZMA, PRF1, EOMES, in mouse and human (dissociated, multi-tissue) `[abstract]`. Allan 2017: blood CD56-bright NK cells preferentially express IL7R (bulk transcriptome) `[snippet]`. Cruz 2021: in IPF lower lobes, tissue-resident (CD56-bright) NK cells increase and cytotoxic genes fall (re-analysis of dissociated single-cell data) `[snippet]`. Marquardt 2019: human lung tissue-resident NK cells (CD49a+, CD103+) `[abstract]`. No spatial report in fibrotic lung.
- **novelty:** reported elsewhere, limited evidence (the population is known; its location in inflammatory aggregates of fibrotic lung is not).
- **interest_and_actionability:** Moderate at most. None found for fibrosis.
- **suggested_check:** Within this label, test whether IL7R-positive cells carry CD3D/CD3E/CD3G/TRAC (T-cell leak) or KIT/KLRB1 without CD3 (ILC-like), and whether IL7R scales with the number of T cells within about 10 micrometres.

### 7. Activated Fibrotic FBs in Minimally Remodeled Alveoli (WNT5A up; LUM, PTGDS, SFRP2, MEG3 down)
- **most_likely_explanation:** label granularity / composition. The dataset has a separate WNT5A+ "Myofibroblasts" label placed around alveolar ducts (Vannan row VAN20); alveolar-duct myofibroblasts carrying the Activated label in near-normal alveoli would give exactly WNT5A up and matrix-fibroblast genes down. A real early-activation state is the alternative and cannot be excluded.
- **literature_support:** Travaglini 2020: classical myofibroblasts (WIF1+, FGF18+, ASPN+) localise to alveolar ducts, smFISH `[full text]`. Watanabe 2025: WNT5A+ CTHRC1+ myofibroblasts enriched in fibroblastic foci and dense fibrosis (spatial transcriptomics plus single-cell) `[abstract]`; that is a different location from this candidate. Vuga 2009: WNT5A higher in fibroblasts cultured from UIP lungs `[snippet]`. Nothing found on WNT5A-high activated fibroblasts in minimally remodeled alveoli.
- **novelty:** no report found (for this location).
- **interest_and_actionability:** If real it is interesting, because the paper's own emphasis is early remodeling and WNT5A is among its homeostasis-stage airspace genes. No WNT5A-directed drug in PF found. PAK inhibition is preclinical only (Watanabe 2025).
- **suggested_check:** Do these cells have the CTHRC1/POSTN/FAP levels of Activated Fibrotic FBs elsewhere, or do they match the mean profile of the Myofibroblasts label? One correlation per cell against the two label centroids settles it.

### 8. Alveolar FBs in Fibroblastic Focus (COL1A1, COL3A1, COL1A2 up; PTGDS, CD44 down)
- **most_likely_explanation:** known niche-dependent state. Alveolar fibroblasts on the way to the fibrotic (CTHRC1+) state raise collagen and lose alveolar markers; cells part-way along are still labelled Alveolar FBs. Collagen spillover is a real risk here: foci have the highest collagen transcript density in the tissue.
- **literature_support:** Tsukui 2024: fibrotic fibroblasts derive from alveolar fibroblasts (mouse lineage tracing); alveolar markers fall along the trajectory; in human IPF, COL1A1-high CTHRC1+ cells are inside fibroblastic foci by in situ hybridisation `[full text]`. Tsukui 2020: CTHRC1+ cells with the highest collagen expression concentrate in fibroblastic foci (immunostaining, in situ) `[snippet]`. Eyres 2022: foci versus adjacent alveolar septa enriched for COL1A1, TNC, COL5A1 (digital spatial profiling of whole regions, not per cell type) `[snippet]`.
- **novelty:** reported elsewhere, well established.
- **interest_and_actionability:** Central to fibrosis but not new. Approved antifibrotics (nintedanib, pirfenidone, nerandomilast: Richeldi 2025) act broadly; nothing specific to this transition is in the clinic. None found beyond that.
- **suggested_check:** Check that CTHRC1/POSTN are also raised below the labelling threshold in these cells, and repeat using only Alveolar FBs with no Activated Fibrotic FB within about 10 micrometres (to rule out spillover).

### 9. Interstitial Macrophages in Small Airway (HERPUD1, AXL up; FN1, CCL18, MRC1 down)
- **most_likely_explanation:** known niche-dependent state. Mouse work describes an airway/nerve-associated interstitial macrophage subset that is MHC-II high and CD206 (MRC1) low, against a vessel-associated CD206-high subset; lower MRC1, CCL18 and FN1 near airways fits that, and also fits fewer profibrotic (CCL18+, FN1+) macrophages away from scar. The two "up" genes are weaker: AXL is expressed by airway basal cells (Fujino 2017 `[snippet]`) and HERPUD1 by secretory epithelium `[memory]`, so both may be epithelial spillover.
- **literature_support:** Chakarov 2019: Lyve1-low MHC-II-high nerve-associated versus Lyve1-high MHC-II-low vessel-associated interstitial macrophages, mouse imaging, with parallel human populations `[snippet]`. Schyns 2019: CD206-high and CD206-low mouse subsets `[snippet]`. Ural 2020: CD169+ nerve- and airway-associated macrophages localised around airways in the bronchovascular bundle, mouse imaging `[abstract]`. Tang 2022: bronchus-associated CX3CR1-high MHC-II-high macrophages under the bronchial epithelium, mouse two-photon imaging `[abstract]`. AXL: Fujimori 2015 (mouse; Axl on airway but not interstitial macrophages) and Grabiec 2017 (human airway macrophages) `[snippet]`; these are luminal macrophages, not the interstitial label used here. Human fibrotic lung, spatial: nothing found.
- **novelty:** reported elsewhere, limited evidence (mouse spatial; no human spatial report).
- **interest_and_actionability:** Moderate. AXL/GAS6 is a studied PF pathway: the AXL inhibitor bemcentinib (R428/BGB324) reduced fibrosis in humanised mice (Espindola 2018 `[full text]`) and AXL loss or inhibition reduced bleomycin fibrosis via macrophage polarisation (Kim 2025 `[abstract]`). No bemcentinib trial in IPF found. CCL18 is a blood prognostic marker in IPF `[memory]`.
- **suggested_check:** Plot MRC1, CCL18, FN1 in interstitial macrophages against distance to the nearest airway epithelial cell; re-test AXL and HERPUD1 after removing macrophages within about 10 micrometres of Basal or Secretory cells.

### 10. SMCs/Pericytes in Minimally Remodeled Alveoli (MEG3, PDGFRB, EPAS1 up; ACTA2, SPARCL1 down)
- **most_likely_explanation:** label granularity / composition. Mirror of candidates 1 and 2: alveolar walls hold pericytes (PDGFRB high, ACTA2 low). EPAS1 is high in neighbouring capillary endothelium `[memory]`, so that gene may be spillover.
- **literature_support:** Travaglini 2020: pericytes in alveoli by smFISH `[full text]`. Adams 2020: pericytes and smooth muscle as separate types `[full text]`. Pericyte states in fibrosis exist (Mayr 2021: SSTR2+ pericyte state tracking severity, dissociated `[abstract]`; Sava 2017: pericytes gain alpha-SMA on IPF matrix `[snippet]`) but the gene set here is plain pericyte identity, not those states.
- **novelty:** reported elsewhere, well established.
- **interest_and_actionability:** Low. HIF-2-alpha (EPAS1) inhibitors reverse pulmonary hypertension in animal models (Dai 2018); no trial in PF or pulmonary hypertension found.
- **suggested_check:** same split as candidate 1.

### 11. Venous in Minimally Remodeled Alveoli (EPAS1 up; POSTN, SPARCL1, PLVAP, ACKR1 down)
- **most_likely_explanation:** label granularity / composition. The Venous label merges pulmonary veins with COL15A1+/PLVAP+ systemic (bronchial-type) venous cells; near-normal alveoli have few of the latter. Lower ACKR1 with higher EPAS1 also suggests capillary-like cells inside the label. POSTN is probably fibroblast spillover in the comparison regions.
- **literature_support:** Schupp 2021: COL15A1+ systemic-venous cells (VWA1, PLVAP) are in bronchial and pleural vessels and absent from alveolar vasculature (immunofluorescence); ACKR1 is pan-venous `[full text]`. Adams 2020: COL15A1+ endothelium is 54% of vascular endothelium in IPF versus 9% in controls and sits in fibrotic and bronchiolized areas (immunohistochemistry) `[full text]`.
- **novelty:** reported elsewhere, well established.
- **interest_and_actionability:** Low on its own (it is the complement of candidates 23 and 24). None found.
- **suggested_check:** Split Venous by COL15A1 and re-test within each half.

### 12. Alveolar FBs in Mixed Inflammation (SOD2, PTGDS up; CCN2, FN1 down)
- **most_likely_explanation:** known niche-dependent state. An inflammatory fibroblast state derived from alveolar fibroblasts is described, and it is TGF-beta-low; SOD2 up with the TGF-beta targets CCN2 and FN1 down fits. SOD2 is also very high in neutrophils and monocytes `[memory]`, so SOD2 alone could be spillover in inflamed tissue.
- **literature_support:** Tsukui 2024: inflammatory fibroblasts arise from alveolar fibroblasts before the fibrotic state; TGF-beta suppresses the inflammatory state; in human IPF two inflammatory clusters (SFRP2/CCL2/CXCL12 and SFRP4/CXCL14) lie next to fibroblastic foci by in situ hybridisation. SOD2 is not named in that paper `[full text]`. No paper found placing this state in pathologist-annotated inflammatory regions.
- **novelty:** reported elsewhere, limited evidence (state known; these genes and this region not reported).
- **interest_and_actionability:** Moderate. The inflammation-versus-fibrosis switch in one lineage matters for therapy (Tsukui 2024: blocking the fibrotic state worsened inflammation). CCN2 was a clinical target: pamrevlumab failed phase 3 in IPF (Raghu 2024). SOD2: none found.
- **suggested_check:** Regress SOD2 in Alveolar FBs on the number of neutrophils/monocytes within about 10 micrometres; if it survives, compare these cells with the dataset's own "Inflammatory FBs" label.

### 13. Basal in Small Airway (SCGB1A1, XBP1, EPAS1 up; MMP7 down)
- **most_likely_explanation:** spillover or technical. SCGB1A1 is the most abundant transcript in small-airway epithelium and basal cells sit directly under club cells; XBP1 is a secretory-cell gene `[memory]` and would spill from the same neighbours. The MMP7 decrease is more likely real: MMP7 marks the disease basal/basaloid programme, which is in the comparison regions.
- **literature_support:** Carraro 2020: a secretory-primed basal subset exists in normal lung and expands in IPF, including honeycomb regions; defined by serpins and CEACAM5/6, not SCGB1A1; IPF basal cells express MMP7 (dissociated single-cell plus immunostaining) `[full text]`. Rustam 2023: basal cells of terminal bronchioles have regional memory and generate SCGB3A2+ secretory cells in culture; SCGB1A1 in basal cells not reported (dissociated single-cell, imaging mass cytometry) `[full text]`. Adams 2020: MMP7 in aberrant basaloid cells `[full text]`.
- **novelty:** reported elsewhere, limited evidence (secretory-primed basal cells are known; SCGB1A1 in basal cells of small airways specifically is not).
- **interest_and_actionability:** Low unless the spillover check is passed. MMP7 is a blood biomarker of IPF `[memory]`, not a drug target in development that I found.
- **suggested_check:** SCGB1A1 in Basal nuclei against distance to the nearest Secretory/RASC cell; if it is flat with distance the state is real, if it decays it is spillover.

### 14. Activated Fibrotic FBs in Fibrosis (PTGDS, SFRP2, LUM up)
- **most_likely_explanation:** label granularity / composition. In established scar the Activated label takes in matrix-type and SFRP2+ fibroblasts with weaker CTHRC1/POSTN, compared with the purer activated cells in foci and under remodeled epithelium. Exact mirror of candidate 7.
- **literature_support:** Vannan 2025 (row VAN08): the broad fibrotic niche T9 has lower active fibrotic markers than T6 (niche level, not per cell type). Tsukui 2024: SFRP2+ inflammatory fibroblasts sit adjacent to, not inside, fibroblastic foci (in situ hybridisation) `[full text]`. Watanabe 2025: dense fibrosis and foci differ in fibroblast make-up (spatial) `[abstract]`.
- **novelty:** reported elsewhere, limited evidence.
- **interest_and_actionability:** Low; none found.
- **suggested_check:** Test whether CTHRC1/POSTN/FAP are lower in the same cells (just under threshold); if so this is a mixed label, not a state.

### 15. Alveolar FBs in Venule (SPARCL1 up; PTGDS, LUM down)
- **most_likely_explanation:** label granularity / composition. Same loss of fibroblast identity genes as candidates 3 and 4 (perivascular cells under the fibroblast label); SPARCL1 is an endothelial and mural-cell gene and is most likely spillover from the vessel wall.
- **literature_support:** as candidate 3. Zhao 2024 lists Sparcl1 among capillary endothelial genes (mouse) `[snippet]`.
- **novelty:** no report found.
- **interest_and_actionability:** Low; none found.
- **suggested_check:** as candidate 3, plus SPARCL1 against distance to the nearest endothelial cell.

### 16. Basal in Remodeled Epithelium (SCGB1A1, EPAS1, XBP1 down)
- **most_likely_explanation:** spillover or technical. Mirror of candidate 13: metaplastic/bronchiolized epithelium has fewer club cells next to basal cells. A real loss of secretory priming in disease basal cells is the alternative.
- **literature_support:** as candidate 13. Note Carraro 2020 reports the opposite direction for disease (secretory-primed basal cells expanded in IPF honeycomb regions) `[full text]`, which argues against reading this as a known state.
- **novelty:** reported elsewhere, limited evidence.
- **interest_and_actionability:** Low; none found.
- **suggested_check:** same distance test as candidate 13, run in Remodeled Epithelium.

### 17. Activated Fibrotic FBs in Fibroblastic Focus (POSTN, CTHRC1 up)
- **most_likely_explanation:** known niche-dependent state. The label's own defining genes are highest in foci; this is the screen recovering the paper's headline fibroblast finding and serves as a positive control.
- **literature_support:** Vannan 2025 (row VAN07): CTHRC1/FAP/POSTN fibroblasts in patchy foci (Xenium, spatial). Tsukui 2020 and 2024: CTHRC1+ collagen-high fibroblasts inside fibroblastic foci (in situ hybridisation, immunostaining) `[snippet]` / `[full text]`. Mayr 2024: CTHRC1+ myofibroblasts in a fibrotic niche (Visium plus in situ imaging) `[snippet]`.
- **novelty:** reported in the Vannan paper (and well established elsewhere).
- **interest_and_actionability:** Biologically central; not new. No CTHRC1- or POSTN-directed drug in PF development found. Cthrc1-lineage ablation reduces fibrosis in mice (Tsukui 2024).
- **suggested_check:** None needed; keep as the positive control when scoring the screen.

### 18. Capillary in Fibrosis (SPARCL1 up; IL7R down)
- **most_likely_explanation:** plausibly new state. IL7R is a marker of general capillary endothelium, so its loss with a gain of SPARCL1 points to capillaries in scar losing general-capillary identity or being activated. Composition is the main rival: COL15A1+ bronchial-type vessels that replace capillaries in fibrosis may carry the Capillary label. IL7R down is not T-cell spillover (fibrotic tissue has more T cells, not fewer).
- **literature_support:** Schupp 2021: IL7R listed with GPIHBP1, CD36, FCN3 as a general capillary marker (dissociated, six control cohorts) `[full text]`. Zhao 2024: Sparcl1 rises in lung capillary endothelium after influenza injury in mice and is higher in COVID-19 lung endothelium; it drives inflammatory macrophage activation `[abstract]`. Raslan 2024: activated capillary and ACKR1+ venous endothelial states with reduced identity genes persist in aged fibrotic mouse lung and are detectable in human fibrotic lung `[abstract]`. Engelbrecht 2025 and Adams 2020: capillary loss and COL15A1+ expansion in fibrotic parenchyma `[abstract]` / `[full text]`. No paper reports SPARCL1-high, IL7R-low capillaries in fibrotic regions of human lung.
- **novelty:** reported elsewhere, limited evidence (related injury states in mouse and COVID; not this gene pair in human fibrosis, not spatial).
- **interest_and_actionability:** Interesting: capillary loss is the first step away from homeostasis in the paper's own timeline (row VAN13), and SPARCL1 has a proposed mechanism (macrophage activation). No drug in clinical development found.
- **suggested_check:** In the Capillary label inside Fibrosis, test FCN3 and CA4 (general capillary), APLN/APLNR, and COL15A1/PLVAP. COL15A1/PLVAP rising says composition; FCN3/CA4 falling without COL15A1 says identity loss. Then compare SPARCL1 and IL7R in general capillary cells, IPF versus control, in GSE136831.

### 19. Interstitial Macrophages in Fibrosis (MS4A7, RNASE1 up, both small)
- **most_likely_explanation:** label granularity / composition. Two small changes at the threshold; most simply a larger share of tissue-resident-type (RNASE1+, MS4A7+) interstitial macrophages versus monocyte-like cells in scar. RNASE1 is also high in endothelium `[memory]`, so partial spillover is possible.
- **literature_support:** Adams 2020 and Morse 2019 describe profibrotic macrophage expansion in IPF centred on SPP1, which has its own label here `[full text]` / `[snippet]`. Search summaries of 2026 preprints mention a FOLR2+ interstitial macrophage axis increased in IPF; not opened, not peer reviewed. Nothing found on RNASE1 or MS4A7 by region.
- **novelty:** reported elsewhere, limited evidence.
- **interest_and_actionability:** Low; none found.
- **suggested_check:** Check whether MRC1, C1QC and TREM2 move the same way (resident-type shift) and whether CD14/FCN1/S100A8 fall (fewer monocyte-like cells).

### 20. Interstitial Macrophages in Muscularized Artery (HLA-DRA, MS4A7 up)
- **most_likely_explanation:** spillover or technical. Two genes barely over threshold, 391 cells, 5 patients. HLA-DRA is a common spillover gene from dendritic cells and B cells in perivascular infiltrates. The mouse literature predicts the opposite (vessel-associated macrophages are MHC-II low; Chakarov 2019 `[snippet]`).
- **literature_support:** none found for this direction.
- **novelty:** no report found.
- **interest_and_actionability:** Low; none found.
- **suggested_check:** Test HLA-DQA1 and HLA-DQB1 (also in panel) in the same cells; a real MHC-II state moves all three.

### 21. SMCs/Pericytes in Airway Smooth Muscle (EPAS1, PDGFRB down)
- **most_likely_explanation:** label granularity / composition. Airway smooth muscle is a distinct cell type with low PDGFRB compared with pericytes; no capillaries inside the muscle bundle explains lower EPAS1.
- **literature_support:** Travaglini 2020: airway smooth muscle as its own cluster (ACTG2) `[full text]`. Adams 2020 `[full text]`.
- **novelty:** reported elsewhere, well established.
- **interest_and_actionability:** Low; none specific.
- **suggested_check:** same split as candidate 1.

### 22. SMCs/Pericytes in Venule (ACTA2 up; MEG3 down)
- **most_likely_explanation:** label granularity / composition. Venule walls hold smooth muscle rather than capillary pericytes; same as candidates 1 and 2.
- **literature_support:** as candidate 1.
- **novelty:** reported elsewhere, well established.
- **interest_and_actionability:** Low; none specific.
- **suggested_check:** same split as candidate 1.

### 23. Venous in Fibrosis (POSTN, ACKR1 up)
- **most_likely_explanation:** known niche-dependent state. Venous endothelium in fibrotic tissue with raised ACKR1 matches recent descriptions of activated ACKR1+ venous cells in fibrosis. POSTN is most likely spillover from activated fibroblasts. Composition also contributes: ACKR1 is pan-venous, so more true venules and fewer mis-assigned capillary-like cells in scar would raise it.
- **literature_support:** Kontodimas 2026 (preprint): ACKR1+ venous endothelial cells with a profibrotic programme lie next to fibroblastic foci in human and mouse fibrotic lung (single-cell plus spatial transcriptomics); ACKR1 inhibition reduced bleomycin fibrosis `[abstract]`. Raslan 2024: activated ACKR1+ venous endothelial state in fibrotic mouse lung, detectable in human `[abstract]`. Adams 2020: ectopic COL15A1+ venous-type endothelium in fibrotic areas by immunohistochemistry `[full text]`. Vannan 2025 (row VAN04) reports COL15A1+ venous cells widely in PF but not ACKR1 or a within-label change.
- **novelty:** reported elsewhere, limited evidence (one preprint and mouse work for the ACKR1 state; the ectopic venous expansion itself is well established).
- **interest_and_actionability:** Interesting. ACKR1 on venules controls leukocyte entry; pharmacological ACKR1 inhibition is preclinical only (Kontodimas 2026, preprint). No clinical programme found.
- **suggested_check:** Re-test ACKR1 after splitting Venous by COL15A1, and test POSTN against distance to the nearest Activated Fibrotic FB.

### 24. Venous in Small Airway (COL15A1, PLVAP up)
- **most_likely_explanation:** label granularity / composition. These are the bronchial-circulation (systemic venous) endothelial cells, a known separate subtype that lives around airways, merged into the Venous label.
- **literature_support:** Schupp 2021: COL15A1+ systemic-venous cells with VWA1 and PLVAP localise to the bronchial vascular plexus and pleura (immunofluorescence) `[full text]`. Travaglini 2020: bronchial endothelial cells with PLVAP and VWA1 around bronchi (smFISH) `[full text]`. Adams 2020: COL15A1+ peribronchial endothelium restricted to airways in controls (immunohistochemistry) `[full text]`.
- **novelty:** reported elsewhere, well established.
- **interest_and_actionability:** Not new; a good anatomical positive control for the screen. None found.
- **suggested_check:** None needed beyond confirming the cells are COL15A1-bimodal.

## Shortlist

Up to five worth following up as possibly real, interesting, and not already well established. Each depends on the one check named in its section.

1. **Rank 18, Capillary in Fibrosis (SPARCL1 up, IL7R down).** The only candidate with a marker-level argument for a state change (IL7R is a general-capillary identity gene), a mechanistic lead for SPARCL1 from injury models, and no report in human fibrosis. The rival explanation (bronchial-type vessels under the Capillary label) is testable with COL15A1/PLVAP on the same cells.
2. **Rank 23, Venous in Fibrosis (ACKR1 up).** Agrees with an independent 2026 preprint proposing ACKR1+ venous cells as a profibrotic niche and a drug target; this dataset could give 19-patient spatial support. Drop POSTN from the claim.
3. **Rank 12, Alveolar FBs in Mixed Inflammation (SOD2 up, CCN2/FN1 down).** Places the inflammatory, TGF-beta-low fibroblast state in pathologist-defined inflammatory tissue, which has not been shown in human lung; it bears on the inflammation-versus-fibrosis trade-off. Needs the neutrophil/monocyte spillover test for SOD2.
4. **Rank 9, Interstitial Macrophages in Small Airway (MRC1/CCL18/FN1 down).** A human, spatial counterpart of the mouse airway-associated macrophage subset would be new. Carry the three "down" genes; treat AXL and HERPUD1 as unproven until the epithelial spillover test.
5. **Rank 7, Activated Fibrotic FBs in Minimally Remodeled Alveoli (WNT5A up).** Lowest confidence of the five: likely alveolar-duct myofibroblasts under the wrong label. Kept because early remodeling is the disease stage that matters most and the centroid comparison is a ten-minute check.

Known and correct, keep as positive controls rather than findings: rank 17 (CTHRC1/POSTN in foci), rank 24 (COL15A1/PLVAP venous cells at airways), rank 5 (CD103+ CD8 T cells at airways), rank 8 (collagen-high alveolar fibroblasts in foci).

Drop:
- Ranks 1, 2, 10, 21, 22: smooth muscle versus pericyte mix inside one label.
- Ranks 3, 4, 15: perivascular cells under the Alveolar FBs label (or low counts).
- Rank 11: complement of ranks 23 and 24.
- Ranks 13, 16: SCGB1A1 spillover from club cells until the distance test says otherwise.
- Rank 14: mixed label in dense scar.
- Rank 6: ILC / CD56-bright / T-cell mix inside NK/NKT.
- Ranks 19, 20: two threshold-level genes each; rank 20 has 5 patients.

## References

All DOI and PMID values were confirmed against Europe PMC or the PubMed Central page on 2026-11-28.

- Adams 2020. Adams TS et al. Single-cell RNA-seq reveals ectopic and aberrant lung-resident cell populations in idiopathic pulmonary fibrosis. Sci Adv 6:eaba1983. doi:10.1126/sciadv.aba1983. PMID 32832599. GEO GSE136831.
- Allan 2017. Allan DSJ et al. Transcriptome analysis reveals similarities between human blood CD3- CD56bright cells and mouse CD127+ innate lymphoid cells. Sci Rep. doi:10.1038/s41598-017-03256-0. PMID 28615725.
- Carraro 2020. Carraro G et al. Single-cell reconstruction of human basal cell diversity in normal and idiopathic pulmonary fibrosis lungs. Am J Respir Crit Care Med 202:1540-1550. doi:10.1164/rccm.201904-0792OC. PMID 32692579.
- Chakarov 2019. Chakarov S et al. Two distinct interstitial macrophage populations coexist across tissues in specific subtissular niches. Science. doi:10.1126/science.aau0964. PMID 30872492.
- Cruz 2021. Cruz T et al. Reduced proportion and activity of natural killer cells in the lung of patients with idiopathic pulmonary fibrosis. Am J Respir Crit Care Med. doi:10.1164/rccm.202012-4418LE. PMID 34077698.
- Dai 2018. Dai Z et al. Therapeutic targeting of vascular remodeling and right heart failure in pulmonary arterial hypertension with a HIF-2-alpha inhibitor. Am J Respir Crit Care Med. doi:10.1164/rccm.201710-2079OC. PMID 29924941.
- Engelbrecht 2025. Engelbrecht E et al. Ectopic expansion of pulmonary vasculature in fibrotic lung disease and lung adenocarcinoma marked by proangiogenic COL15A1+ endothelial cells. Pulm Circ. doi:10.1002/pul2.70102. PMID 40463493.
- Espindola 2018. Espindola MS et al. Targeting of TAM receptors ameliorates fibrotic mechanisms in idiopathic pulmonary fibrosis. Am J Respir Crit Care Med 197:1443-1456. doi:10.1164/rccm.201707-1519OC. PMID 29634284.
- Eyres 2022. Eyres M et al. Spatially resolved deconvolution of the fibrotic niche in lung fibrosis. Cell Rep 40:111230. doi:10.1016/j.celrep.2022.111230. PMID 35977489.
- Frantz 2021. Frantz RP et al. TORREY, a phase 2 study to evaluate the efficacy and safety of inhaled seralutinib for the treatment of pulmonary arterial hypertension. Pulm Circ. doi:10.1177/20458940211057071. PMID 34790348.
- Fujimori 2015. Fujimori T et al. The Axl receptor tyrosine kinase is a discriminator of macrophage function in the inflamed lung. Mucosal Immunol. doi:10.1038/mi.2014.129. PMID 25603826.
- Fujino 2017. Axl on tracheal basal cells (J Exp Med). Seen only in a search summary; DOI and PMID not confirmed.
- Grabiec 2017. Grabiec AM et al. Diminished airway macrophage expression of the Axl receptor tyrosine kinase is associated with defective efferocytosis in asthma. J Allergy Clin Immunol. doi:10.1016/j.jaci.2017.03.024. PMID 28412392.
- Habermann 2020. Habermann AC et al. Single-cell RNA sequencing reveals profibrotic roles of distinct epithelial and mesenchymal lineages in pulmonary fibrosis. Sci Adv. doi:10.1126/sciadv.aba1972. PMID 32832598. GEO GSE135893. (Named as a check dataset; not used as evidence above.)
- Hombrink 2016. Hombrink P et al. Programs for the persistence, vigilance and control of human CD8+ lung-resident memory T cells. Nat Immunol. doi:10.1038/ni.3589. PMID 27776108.
- Kim 2025. Kim DH et al. Inhibition of AXL ameliorates pulmonary fibrosis via attenuation of M2 macrophage polarisation. Eur Respir J. doi:10.1183/13993003.00615-2024. PMID 39788632.
- Kontodimas 2026. Kontodimas K et al. ACKR1-expressing venous endothelial cells establish a pro-fibrotic niche in pulmonary fibrosis. Preprint, not peer reviewed. doi:10.64898/2026.07.31.742106.
- Lopes 2022. Lopes N et al. Tissue-specific transcriptional profiles and heterogeneity of natural killer cells and group 1 innate lymphoid cells. Cell Rep Med. doi:10.1016/j.xcrm.2022.100812. PMID 36384102.
- Marquardt 2019. Marquardt N et al. Unique transcriptional and protein-expression signature in human lung tissue-resident NK cells. Nat Commun. doi:10.1038/s41467-019-11632-9. PMID 31451696.
- Mayr 2021. Mayr CH et al. Integrative analysis of cell state changes in lung fibrosis with peripheral protein biomarkers. EMBO Mol Med. doi:10.15252/emmm.202012871. PMID 33650774.
- Mayr 2024. Mayr CH et al. Spatial transcriptomic characterization of pathologic niches in IPF. Sci Adv. doi:10.1126/sciadv.adl5473. PMID 39121212.
- Morse 2019. Morse C et al. Proliferating SPP1/MERTK-expressing macrophages in idiopathic pulmonary fibrosis. Eur Respir J. doi:10.1183/13993003.02441-2018. PMID 31221805.
- Piet 2011. Piet B et al. CD8+ T cells with an intraepithelial phenotype upregulate cytotoxic function upon influenza infection in human lung. J Clin Invest 121:2254-2263. doi:10.1172/JCI44675. PMID 21537083.
- Raghu 2024. Raghu G et al. Pamrevlumab for idiopathic pulmonary fibrosis: the ZEPHYRUS-1 randomized clinical trial. JAMA. doi:10.1001/jama.2024.8693. PMID 38762797.
- Raslan 2024. Raslan AA et al. Lung injury-induced activated endothelial cell states persist in aging-associated progressive fibrosis. Nat Commun. doi:10.1038/s41467-024-49545-x. PMID 38937456.
- Richeldi 2025. Richeldi L et al. Nerandomilast in patients with idiopathic pulmonary fibrosis. N Engl J Med. doi:10.1056/NEJMoa2414108. PMID 40387033.
- Rustam 2023. Rustam S et al. A unique cellular organization of human distal airways and its disarray in chronic obstructive pulmonary disease. Am J Respir Crit Care Med 207:1171-1182. doi:10.1164/rccm.202207-1384OC. PMID 36796082.
- Sava 2017. Sava P et al. Human pericytes adopt myofibroblast properties in the microenvironment of the IPF lung. JCI Insight. doi:10.1172/jci.insight.96352. PMID 29263297.
- Schupp 2021. Schupp JC et al. Integrated single-cell atlas of endothelial cells of the human lung. Circulation 144:286-302. doi:10.1161/CIRCULATIONAHA.120.052318. PMID 34030460.
- Schyns 2019. Schyns J et al. Non-classical tissue monocytes and two functionally distinct populations of interstitial macrophages populate the mouse lung. Nat Commun. doi:10.1038/s41467-019-11843-0. PMID 31481690.
- Snyder 2019. Snyder ME et al. Generation and persistence of human tissue-resident memory T cells in lung transplantation. Sci Immunol. doi:10.1126/sciimmunol.aav5581. PMID 30850393.
- Tang 2022. Tang XZ et al. Bronchus-associated macrophages efficiently capture and present soluble inhaled antigens and are capable of local Th2 cell activation. eLife. doi:10.7554/eLife.63296. PMID 36173678.
- Travaglini 2020. Travaglini KJ et al. A molecular cell atlas of the human lung from single-cell RNA sequencing. Nature. doi:10.1038/s41586-020-2922-4. PMID 33208946.
- Tsukui 2020. Tsukui T et al. Collagen-producing lung cell atlas identifies multiple subsets with distinct localization and relevance to fibrosis. Nat Commun 11:1920. doi:10.1038/s41467-020-15647-5. PMID 32317643.
- Tsukui 2024. Tsukui T, Wolters PJ, Sheppard D. Alveolar fibroblast lineage orchestrates lung inflammation and fibrosis. Nature 631:627-634. doi:10.1038/s41586-024-07660-1. PMID 38987592.
- Ural 2020. Ural BB et al. Identification of a nerve-associated, lung-resident interstitial macrophage subset with distinct localization and immunoregulatory properties. Sci Immunol. doi:10.1126/sciimmunol.aax8756. PMID 32220976.
- Vannan 2025. Vannan A, Lyu R et al. Spatial transcriptomics identifies molecular niche dysregulation associated with distal lung remodeling in pulmonary fibrosis. Nat Genet 57:647-658. doi:10.1038/s41588-025-02080-x. PMID 39901013.
- Vuga 2009. Vuga LJ et al. WNT5A is a regulator of fibroblast proliferation and resistance to apoptosis. Am J Respir Cell Mol Biol. doi:10.1165/rcmb.2008-0201OC. PMID 19251946.
- Watanabe 2025. Watanabe N et al. Integrated spatial and single-cell transcriptomics reveal PAK kinase as a therapeutic target in fibroblastic foci and dense fibrosis of idiopathic pulmonary fibrosis. Eur Respir J. doi:10.1183/13993003.00022-2025. PMID 40675771.
- Yue 2026. Yue B et al. Integrated single-cell TCR analysis across tissue identifies GZMK+ CD8+ T cells promoting fibrosis in idiopathic pulmonary fibrosis. Int J Biol Sci 22:7862-7886. doi:10.7150/ijbs.134974. PMID 42807546.
- Zhao 2024. Zhao G et al. Vascular endothelial-derived SPARCL1 exacerbates viral pneumonia through pro-inflammatory macrophage activation. Nat Commun. doi:10.1038/s41467-024-48589-3. PMID 38762489.
