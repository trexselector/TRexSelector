#!/usr/bin/env Rscript
# Writes names_r.json, the R data of MIGRATION.md, from the old-name tables of the R package.
#
#   Rscript tools/migration/export_names_r.R --lib <library>            # writes names_r.json
#   Rscript tools/migration/export_names_r.R --lib <library> --check    # exit 1 when names_r.json is out of date
#
# The library holds the TRexSelector of this tree. The builder is
# R/TRexSelector/tests/testthat/helper-migration.R, which the test test-migration.R of the package reads as
# well, so a name is corrected in R/deprecated.R and the file is written again.
args <- commandArgs(trailingOnly = TRUE)
at <- match("--lib", args)
if (!is.na(at)) {
  .libPaths(c(args[at + 1L], .libPaths()))
}
suppressMessages(library(TRexSelector))
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(script))
source(file.path(here, "..", "..", "R", "TRexSelector", "tests", "testthat", "helper-migration.R"))
out <- file.path(here, "names_r.json")
lines <- strsplit(.migration_json(), "\n", fixed = TRUE)[[1]]
if ("--check" %in% args) {
  current <- if (file.exists(out)) readLines(out, encoding = "UTF-8") else character()
  if (!identical(current, lines)) {
    cat("names_r.json is out of date: run tools/migration/export_names_r.R\n")
    quit(status = 1)
  }
  cat("names_r.json is up to date\n")
} else {
  writeLines(lines, out, useBytes = TRUE)
  cat("wrote tools/migration/names_r.json:", length(lines), "lines\n")
}
