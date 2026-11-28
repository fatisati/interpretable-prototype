#!/bin/bash
# Download the tier-1 spatial datasets (see docs/spatial-search/ for the catalog entries).
# Run from the repo root:  bash datasets/scripts/download_spatial_tier1.sh
# Each study goes in its own folder under datasets/raw/. `-C -` resumes a broken download.
# Total about 30 GB. Image archives and per-slice transcript files are deliberately skipped.
set -u
get() { # get <folder> <filename> <url>
  mkdir -p "datasets/raw/$1"
  echo "[$(date '+%H:%M:%S')] $1/$2"
  curl -L --fail --retry 5 --retry-delay 10 -C - -sS -o "datasets/raw/$1/$2" "$3" \
    || echo "FAILED: $1/$2"
}

# 1. Vannan 2025, Xenium lung fibrosis (GEO GSE250346): corrected Seurat object, README,
#    pathologist H&E region annotations. 1.0 GB.
G=https://ftp.ncbi.nlm.nih.gov/geo/series/GSE250nnn/GSE250346/suppl
for f in GSE250346_Seurat_GSE250346_CORRECTED_SEE_RDS_README_082024.rds GSE250346_RDS_README.txt \
         GSE250346_HE_annotations.tar.gz; do
  get vannan2025_xenium "$f" "$G/$f"
done

# 2. Zeng 2023, STARmap PLUS Alzheimer's model (Zenodo 7332091): counts, metadata, cell and
#    plaque coordinates. 1.7 GB. Skipped: image zips (14.8 GB) and the 64-gene validation set.
Z=https://zenodo.org/api/records/7332091/files
for f in expression_matrix_raw.csv expression_matrix_normalized.csv metadata.csv \
         spatial_8months-control-replicate_1.csv spatial_8months-control-replicate_2.csv \
         spatial_8months-disease-replicate_1.csv spatial_8months-disease-replicate_2.csv \
         spatial_13months-control-replicate_1.csv spatial_13months-control-replicate_2.csv \
         spatial_13months-disease-replicate_1.csv spatial_13months-disease-replicate_2.csv \
         plaque_8months-disease-replicate_1.csv plaque_8months-disease-replicate_2.csv \
         plaque_13months-disease-replicate_1.csv plaque_13months-disease-replicate_2.csv; do
  get zeng2023_starmap_ad "$f" "$Z/$f/content"
done

# 3. Pentimalli 2025, CosMx NSCLC 3D (Zenodo 15240431): preprocessed objects + the authors'
#    notebooks. 4.2 GB. Skipped: raw CosMx flat files (4.75 GB).
P=https://zenodo.org/api/records/15240431/files
for f in preprocessed_objects.zip analysis_notebooks.zip; do
  get pentimalli2025_nsclc3d "$f" "$P/$f/content"
done

# 4. Cadinu 2024, MERFISH mouse colitis (Dryad 10.5061/dryad.rjdfn2zh3): AnnData objects and
#    the per-cell table. 19.8 GB. Skipped: X.csv / X_raw.csv (same counts as text, 33 GB each)
#    and about 90 per-slice transcript files. Dryad may refuse scripted downloads; if these
#    fail, download the three files in a browser into datasets/raw/cadinu2024_colitis/.
D=https://datadryad.org/api/v2/files
get cadinu2024_colitis cell_properties.csv "$D/3040602/download"
get cadinu2024_colitis adata_day35.h5ad    "$D/3040613/download"
get cadinu2024_colitis adata.h5ad          "$D/3040600/download"

echo "[$(date '+%H:%M:%S')] done"
( cd datasets/raw && shasum -a 256 vannan2025_xenium/* zeng2023_starmap_ad/* \
    pentimalli2025_nsclc3d/* cadinu2024_colitis/* > spatial_tier1.sha256 2>/dev/null )
ls -la datasets/raw/vannan2025_xenium datasets/raw/zeng2023_starmap_ad \
       datasets/raw/pentimalli2025_nsclc3d datasets/raw/cadinu2024_colitis
