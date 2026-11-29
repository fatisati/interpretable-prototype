# Vannan 2025 Xenium lung fibrosis: step 1 of 2, Seurat .rds -> plain files Python can read.
# Run from the repo root:  Rscript datasets/scripts/convert_vannan_step1.R
# Needs only SeuratObject (not Seurat). Step 2: datasets/scripts/convert_vannan_step2.py
suppressPackageStartupMessages({library(SeuratObject); library(Matrix)})
src <- "datasets/raw/vannan2025_xenium/GSE250346_Seurat_GSE250346_CORRECTED_SEE_RDS_README_082024.rds"
out <- "datasets/processed/vannan2025_xenium/from_rds"
dir.create(out, recursive = TRUE, showWarnings = FALSE)

o <- readRDS(src)
counts <- Matrix(o@assays$RNA@counts, sparse = TRUE)   # genes x cells, nucleus-only transcript counts (stored dense in the file)
stopifnot(identical(colnames(counts), rownames(o@meta.data)))
writeMM(counts, file.path(out, "counts_genes_by_cells.mtx"))
writeLines(rownames(counts), file.path(out, "genes.txt"))
writeLines(colnames(counts), file.path(out, "cells.txt"))
write.csv(o@meta.data, file.path(out, "meta.csv"))

# The "niche" assay: 47 features per cell (the authors' neighbourhood cell-type composition).
niche <- Matrix(o@assays$niche@counts, sparse = TRUE)
writeMM(niche, file.path(out, "niche_features_by_cells.mtx"))
writeLines(rownames(niche), file.path(out, "niche_features.txt"))

for (r in c("umap", "pca")) {
  write.csv(o@reductions[[r]]@cell.embeddings, file.path(out, paste0(r, ".csv")))
}
writeLines(c(R.version.string,
             paste("SeuratObject", packageVersion("SeuratObject")),
             paste("Matrix", packageVersion("Matrix")),
             paste("object built with Seurat", as.character(o@version)),
             paste("cells", ncol(counts), "genes", nrow(counts))),
           file.path(out, "step1_environment.txt"))
cat("done\n")
