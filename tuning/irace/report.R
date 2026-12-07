#!/usr/bin/env Rscript
# Export an irace log to CSV files for the supplementary material.
#   Rscript report.R results-alns-reaction/irace.Rdata [output-dir]
suppressPackageStartupMessages(library(irace))

args <- commandArgs(trailingOnly = TRUE)
logfile <- if (length(args) >= 1) args[[1]] else "results-alns-reaction/irace.Rdata"
outdir <- if (length(args) >= 2) args[[2]] else dirname(logfile)
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

results <- if (exists("read_logfile")) {
  read_logfile(logfile)
} else {
  load(logfile)
  iraceResults
}

configurations <- results$allConfigurations
configurations$.PARENT. <- NULL

# allElites[[last]] lists the final elites best-first; getFinalElites() returns
# them sorted by ID in some irace versions, which would lose the ranking.
elite_ids <- tryCatch(results$allElites[[length(results$allElites)]], error = function(e) NULL)
if (is.null(elite_ids)) {
  elites <- getFinalElites(results, n = 0)
  elites$.PARENT. <- NULL
} else {
  elites <- configurations[match(elite_ids, configurations$.ID.), , drop = FALSE]
}
elites$rank <- seq_len(nrow(elites))
write.csv(elites, file.path(outdir, "elites.csv"), row.names = FALSE)
write.csv(configurations, file.path(outdir, "all_configurations.csv"), row.names = FALSE)

# Rows = (instance, seed) evaluations in irace order, columns = configuration IDs.
experiments <- as.data.frame(results$experiments)
write.csv(experiments, file.path(outdir, "experiments_matrix.csv"), row.names = TRUE)

instances <- tryCatch(results$scenario$instances, error = function(e) NULL)
if (!is.null(instances)) {
  write.csv(data.frame(instance = instances), file.path(outdir, "tuning_instances.csv"), row.names = FALSE)
}

cat("irace version:", as.character(packageVersion("irace")), "\n")
cat("Configurations evaluated:", nrow(configurations), "\n")
cat("Elite configurations (best first):\n")
print(elites, row.names = FALSE)
cat("Wrote CSV files to", normalizePath(outdir), "\n")
