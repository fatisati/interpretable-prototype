# Cadinu 2024, MERFISH mouse colitis

Cadinu et al. 2024, *Cell*, doi:10.1016/j.cell.2024.03.013 (author manuscript PMC11017707).
Data: Dryad doi:10.5061/dryad.rjdfn2zh3. Download and conversion commands: `docs/runbook.md`.
Output: `datasets/processed/cadinu2024_colitis/cadinu2024_colitis.h5ad`.

**The download is manual.** Dryad refuses scripted downloads (HTTP 401, and a bot check in the
browser). Open the Dryad page in a browser and save `adata.h5ad` (17.96 GB),
`adata_day35.h5ad` (1.51 GB) and `cell_properties.csv` (0.3 GB) into
`datasets/raw/cadinu2024_colitis/`. Not needed: `X.csv` / `X_raw.csv` (the same counts as
text, 33 GB each) and about 90 per-slice transcript files.

Checksums (sha256, our download of 2026-11-28):

| file | bytes | sha256 |
|---|---|---|
| `adata.h5ad` | 17,963,853,784 | `b1bf32c92b9f041901d73dfabd701776a72cf125f8c39f14eb8c8826ee05ffc0` |
| `adata_day35.h5ad` | 1,512,488,270 | `6e624b399d0697b5117933d26e610d42af6f57fd06ccf48ddbc096de9b9abbe7` |
| `cell_properties.csv` | 299,133,694 | `cc1863ecf9e3f97c7024e98eca83de254c16196a3d20c14573aac020833e520e` |

Counted by us, 2026-11-28:

- 1,348,582 cells x 990 features, 52 slices, 15 mice. In the authors' file `X` is normalized;
  the raw integer counts are in `.raw` (the converter keeps those). Median 69 counts and 53
  genes per cell. The paper reports a 940-gene panel; whether the other 50 features are blank
  controls is not checked yet.
- Conditions (`Sample_type`): Healthy 3 mice / 239,450 cells; DSS3 4 / 299,274; DSS9 6 / 660,977;
  DSS21 2 / 148,881. Day 35 (90,960 cells) is a separate file with no `Tier2` labels; not merged.
- Cell types: `Tier1` 8, `Tier2` 66, `Tier3` 72. Fibroblasts: 9 regular types and 5
  inflammation-associated ones (IAF 1-5).
- `Leiden_neigh`: 25 tissue neighbourhoods plus `others` (e.g. MU1-MU11 mucosa, SM1-SM3
  submucosa, ME1-ME4 muscle, FOL1-FOL3 follicles, LUM lumen, MES1-MES3 mesentery).

Things to keep in mind:
- The fine labels already encode the niche states (IAFs are their own labels). The test on
  this dataset is whether a method recovers them from the broad `Tier1` label alone.
- Several neighbourhoods exist almost only at one time point (e.g. MU8 at day 9), so few mice
  carry them: a patient-paired test often has under 5 mice for exactly the interesting pairs.

## Environment (conversion, Mac Studio, 2026-11-28)

Python 3.11.18, anndata 0.12.19, pandas 2.3.3, numpy 2.4.6, scipy 1.17.1 (conda env `scproto-spatial`).
