# Run code as a user does, without the option of setup.R: an old name warns.
with_old_names <- function(code) {
  previous <- options(TRexSelector.old_names = "warn")
  on.exit(options(previous), add = TRUE)
  force(code)
}

# The texts of the warnings that code gives, muffled, in their order.
warning_texts <- function(code) {
  texts <- character()
  withCallingHandlers(force(code), warning = function(w) {
    texts <<- c(texts, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  texts
}

# select() of a selector that calibrates lambda2: the one warning it may give is the boundary pick,
# and it comes exactly when the diagnostics of the run record one.
select_with_pick_check <- function(sel) {
  texts <- warning_texts(sel$select())
  testthat::expect_true(all(grepl("as a BOUNDARY pick", texts, fixed = TRUE)),
                        info = paste(texts, collapse = "\n"))
  testthat::expect_identical(length(texts) > 0L, isTRUE(sel$lambda2_cv_diagnostics$boundary_pick))
  invisible(sel)
}
