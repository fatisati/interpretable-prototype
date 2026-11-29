# Vannan 2025 Xenium lung fibrosis: step 1 of 2, Seurat .rds -> plain files Python can read.
# Run from the repo root:  Rscript datasets/scripts/convert_vannan_step1.R
# Needs only SeuratObject (not Seurat). Step 2: datasets/scripts/convert_vannan_step2.py
#
# Memory: the RNA counts are stored dense in the file (343 x 1.63M doubles = 4.5 GB). To run on a
# 16 GB machine, the small parts are written first, everything but the counts is dropped, and the
# counts are made sparse in chunks of cells (2026-11-29; output identical to the one-shot version).
suppressPackageStartupMessages({library(SeuratObject); library(Matrix)})
src <- "datasets/raw/vannan2025_xenium/GSE250346_Seurat_GSE250346_CORRECTED_SEE_RDS_README_082024.rds"
out <- "datasets/processed/vannan2025_xenium/from_rds"
dir.create(out, recursive = TRUE, showWarnings = FALSE)
say <- function(...) cat(format(Sys.time(), "%H:%M:%S"), ..., "\n")

say("reading .rds")
o <- readRDS(src)
dense <- o@assays$RNA@counts   # genes x cells, nucleus-only transcript counts (dense in the file)
stopifnot(identical(colnames(dense), rownames(o@meta.data)))
genes <- rownames(dense); cells <- colnames(dense)
writeLines(genes, file.path(out, "genes.txt"))
writeLines(cells, file.path(out, "cells.txt"))
say("writing meta.csv")
write.csv(o@meta.data, file.path(out, "meta.csv"))

# The "niche" assay: 47 features per cell (the authors' neighbourhood cell-type composition).
niche <- Matrix(o@assays$niche@counts, sparse = TRUE)
writeMM(niche, file.path(out, "niche_features_by_cells.mtx"))
writeLines(rownames(niche), file.path(out, "niche_features.txt"))
rm(niche)

for (r in c("umap", "pca")) {
  write.csv(o@reductions[[r]]@cell.embeddings, file.path(out, paste0(r, ".csv")))
}
built_with <- as.character(o@version)
rm(o); invisible(gc())

say("making counts sparse in chunks")
step <- 100000L
starts <- seq(1L, length(cells), by = step)
parts <- lapply(starts, function(s) {
  e <- min(s + step - 1L, length(cells))
  as(dense[, s:e, drop = FALSE], "CsparseMatrix")
})
rm(dense); invisible(gc())
counts <- do.call(cbind, parts); rm(parts); invisible(gc())
dimnames(counts) <- list(genes, cells)
say("writing counts .mtx")
writeMM(counts, file.path(out, "counts_genes_by_cells.mtx"))

writeLines(c(R.version.string,
             paste("SeuratObject", packageVersion("SeuratObject")),
             paste("Matrix", packageVersion("Matrix")),
             paste("object built with Seurat", built_with),
             paste("cells", ncol(counts), "genes", nrow(counts))),
           file.path(out, "step1_environment.txt"))
say("done")
