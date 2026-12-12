# =======================================================================================
# Metrics - Unit tests of the functions that evaluate a selection
# =======================================================================================


test_that("metric_fdp returns correct values for known inputs", {
  # 1 false discovery out of 3 selected: FDP = 1/3
  expect_equal(metric_fdp(c(1L, 2L, 3L), c(1L, 3L)), 1 / 3)

  # All selected are true positives: FDP = 0
  expect_equal(metric_fdp(c(1L, 3L), c(1L, 3L)), 0.0)

  # All selected are false discoveries: FDP = 1
  expect_equal(metric_fdp(c(2L, 4L), c(1L, 3L)), 1.0)
})


test_that("metric_fdp returns 0 for an empty selection", {
  expect_equal(metric_fdp(integer(0), c(1L, 2L)), 0.0)
  expect_equal(metric_fdp(integer(0), integer(0)), 0.0)
})


test_that("metric_fdp returns 1 for a selection under an empty true support", {
  # Null model: every selected variable is a false positive
  expect_equal(metric_fdp(c(1L, 2L), integer(0)), 1.0)
  expect_equal(metric_fdp(7L, integer(0)), 1.0)

  # The dense metric gives the same value for the null model
  expect_equal(metric_fdp_dense(c(1.0, 2.0, 0.0), c(0.0, 0.0, 0.0)), 1.0)
})


test_that("metric_fdp is the share of false positives among the selected, also for empty sets", {
  cases <- list(
    list(selected = integer(0), support = integer(0)),
    list(selected = integer(0), support = 1:3),
    list(selected = 1:3, support = integer(0)),
    list(selected = c(1L, 4L), support = 1:3),
    list(selected = 1:3, support = 1:3)
  )
  for (case in cases) {
    expected <- length(setdiff(case$selected, case$support)) / max(length(case$selected), 1)
    expect_equal(metric_fdp(case$selected, case$support), expected)

    # FDP and precision of a non-empty selection sum to one
    if (length(case$selected) > 0) {
      expect_equal(metric_fdp(case$selected, case$support) +
                     metric_precision(case$selected, case$support), 1.0)
    }
  }
})


test_that("metric_tpp returns correct values for known inputs", {
  # Both true support found: TPP = 1
  expect_equal(metric_tpp(c(1L, 2L, 3L), c(1L, 3L)), 1.0)

  # Only 1 of 2 true positives found: TPP = 0.5
  expect_equal(metric_tpp(c(1L, 4L), c(1L, 3L)), 0.5)

  # None of the true support selected: TPP = 0
  expect_equal(metric_tpp(c(2L, 4L), c(1L, 3L)), 0.0)
})


test_that("metric_tpp returns 0 for empty inputs", {
  expect_equal(metric_tpp(integer(0), c(1L, 2L)), 0.0)
  expect_equal(metric_tpp(c(1L, 2L), integer(0)), 0.0)
})


test_that("metric_precision returns correct values for known inputs", {
  # 2 of 3 selected are true positives: precision = 2/3
  expect_equal(metric_precision(c(1L, 2L, 3L), c(1L, 3L)), 2 / 3)

  # All selected are true positives: precision = 1
  expect_equal(metric_precision(c(1L, 3L), c(1L, 3L)), 1.0)

  # No selected are true positives: precision = 0
  expect_equal(metric_precision(c(2L, 4L), c(1L, 3L)), 0.0)
})


test_that("metric_precision returns 0 for empty inputs", {
  expect_equal(metric_precision(integer(0), c(1L, 2L)), 0.0)
  expect_equal(metric_precision(c(1L, 2L), integer(0)), 0.0)
})


test_that("metric_recall returns correct values for known inputs", {
  # Both true support found: recall = 1
  expect_equal(metric_recall(c(1L, 2L, 3L), c(1L, 3L)), 1.0)

  # Only 1 of 2 found: recall = 0.5
  expect_equal(metric_recall(c(1L, 4L), c(1L, 3L)), 0.5)

  # None found: recall = 0
  expect_equal(metric_recall(c(2L, 4L), c(1L, 3L)), 0.0)
})


test_that("metric_recall returns 0 for empty inputs", {
  expect_equal(metric_recall(integer(0), c(1L, 2L)), 0.0)
  expect_equal(metric_recall(c(1L, 2L), integer(0)), 0.0)
})


test_that("metric_fdp_dense returns correct values for known inputs", {
  beta_hat <- c(1.0, 0.0, 1.0, 1.0)   # positions 1, 3, 4 non-zero
  beta     <- c(1.0, 0.0, 0.0, 1.0)   # true support: positions 1, 4

  # 1 false discovery (position 3) out of 3 selected: FDP = 1/3
  expect_equal(metric_fdp_dense(beta_hat, beta), 1 / 3)

  # All estimates match support: FDP = 0
  expect_equal(metric_fdp_dense(c(1.0, 0.0, 1.0), c(1.0, 0.0, 1.0)), 0.0)

  # All selected are false discoveries: FDP = 1
  expect_equal(metric_fdp_dense(c(0.0, 1.0, 0.0), c(1.0, 0.0, 1.0)), 1.0)
})


test_that("metric_fdp_dense returns 0 when nothing is selected", {
  expect_equal(metric_fdp_dense(c(0.0, 0.0), c(1.0, 0.0)), 0.0)
})


test_that("the numerical zero of the dense metrics is machine epsilon by default", {
  beta <- c(1.0, 0.0, 0.0)
  # 5e-16 lies between machine epsilon and 1e-15, the default of the versions before 2.1.0
  beta_hat <- c(1.0, 5e-16, 0.0)
  expect_equal(metric_fdp_dense(beta_hat, beta), 0.5)
  expect_equal(metric_fdp_dense(beta_hat, beta, eps = 1e-15), 0.0)
  expect_equal(metric_tpp_dense(c(5e-16, 0.0), c(1.0, 0.0)), 1.0)
  expect_equal(metric_tpp_dense(c(5e-16, 0.0), c(1.0, 0.0), eps = 1e-15), 0.0)

  # A coefficient at machine epsilon counts as zero
  expect_equal(metric_fdp_dense(c(1.0, .Machine$double.eps, 0.0), beta), 0.0)

  # The default stands in the R functions
  expect_identical(formals(metric_fdp_dense)$eps, quote(.Machine$double.eps))
  expect_identical(formals(metric_tpp_dense)$eps, quote(.Machine$double.eps))
})


test_that("metric_tpp_dense returns correct values for known inputs", {
  beta_hat <- c(1.0, 0.0, 1.0, 1.0)
  beta     <- c(1.0, 0.0, 0.0, 1.0)

  # Both true positives (positions 1 and 4) recovered: TPP = 1
  expect_equal(metric_tpp_dense(beta_hat, beta), 1.0)

  # Only position 1 of 2 true positives found: TPP = 0.5
  expect_equal(metric_tpp_dense(c(1.0, 0.0, 0.0), c(1.0, 0.0, 1.0)), 0.5)

  # No true positive found: TPP = 0
  expect_equal(metric_tpp_dense(c(0.0, 1.0, 0.0), c(1.0, 0.0, 1.0)), 0.0)
})


test_that("metric functions return values in [0, 1]", {
  set.seed(1)
  selected <- sample(1:50, 10)
  support  <- sample(1:50, 10)

  expect_gte(metric_fdp(selected, support), 0.0)
  expect_lte(metric_fdp(selected, support), 1.0)

  expect_gte(metric_tpp(selected, support), 0.0)
  expect_lte(metric_tpp(selected, support), 1.0)

  expect_gte(metric_precision(selected, support), 0.0)
  expect_lte(metric_precision(selected, support), 1.0)

  expect_gte(metric_recall(selected, support), 0.0)
  expect_lte(metric_recall(selected, support), 1.0)
})


# =======================================================================================
# The counts, the F1 score and the summary
# =======================================================================================

test_that("the three counts of a selection are integers with the known values", {
  selected <- c(1L, 3L, 5L)
  support <- c(1L, 2L, 3L)

  expect_identical(metric_true_positives(selected, support), 2L)
  expect_identical(metric_false_positives(selected, support), 1L)
  expect_identical(metric_false_negatives(selected, support), 1L)
})


test_that("metric_f1_score is the harmonic mean, and 0 for two zeros", {
  expect_equal(metric_f1_score(0.8, 0.5), 2 * 0.8 * 0.5 / 1.3)
  expect_equal(metric_f1_score(1, 1), 1)
  expect_equal(metric_f1_score(0, 0), 0)
})


test_that("metric_f1_score takes two single numbers", {
  expect_error(metric_f1_score(c(0.5, 0.6), 0.5), "single number")
  expect_error(metric_f1_score(0.5, "a"), "single number")
  expect_error(metric_f1_score(0.5, numeric(0)), "single number")
})


test_that("metric_f1 is the F1 score of the precision and the recall of the selection", {
  selected <- c(1L, 3L, 5L, 7L)
  support <- c(1L, 2L, 3L)

  expect_equal(metric_f1(selected, support),
               metric_f1_score(metric_precision(selected, support), metric_recall(selected, support)))

  # No selected variable is active: F1 = 0
  expect_equal(metric_f1(c(4L, 5L), support), 0)
})


test_that("every metric has the value of its plain formula, also for empty sets", {
  cases <- list(
    list(selected = integer(0), support = integer(0)),
    list(selected = integer(0), support = 1:3),
    list(selected = 1:3, support = integer(0)),
    list(selected = c(1L, 4L), support = 1:3),
    list(selected = 1:3, support = 1:3),
    list(selected = c(2L, 9L, 4L), support = c(4L, 8L))
  )
  for (case in cases) {
    selected <- case$selected
    support <- case$support
    tp <- length(intersect(selected, support))
    fp <- length(setdiff(selected, support))
    fn <- length(setdiff(support, selected))
    precision <- tp / max(length(selected), 1)
    recall <- tp / max(length(support), 1)
    f1 <- if (precision + recall == 0) 0 else 2 * precision * recall / (precision + recall)

    expect_identical(metric_true_positives(selected, support), tp)
    expect_identical(metric_false_positives(selected, support), fp)
    expect_identical(metric_false_negatives(selected, support), fn)
    expect_equal(metric_fdp(selected, support), fp / max(length(selected), 1))
    expect_equal(metric_tpp(selected, support), recall)
    expect_equal(metric_precision(selected, support), precision)
    expect_equal(metric_recall(selected, support), recall)
    expect_equal(metric_f1(selected, support), f1)
  }
})


test_that("metric_summary is a named numeric vector with the value of every single function", {
  selected <- c(1L, 3L, 5L, 7L)
  support <- c(1L, 2L, 3L)
  s <- metric_summary(selected, support)

  expect_true(is.double(s))
  expect_named(s, c("true_positives", "false_positives", "false_negatives", "fdp", "tpp", "precision", "f1"))
  expect_equal(s[["true_positives"]], metric_true_positives(selected, support))
  expect_equal(s[["false_positives"]], metric_false_positives(selected, support))
  expect_equal(s[["false_negatives"]], metric_false_negatives(selected, support))
  expect_equal(s[["fdp"]], metric_fdp(selected, support))
  expect_equal(s[["tpp"]], metric_tpp(selected, support))
  expect_equal(s[["precision"]], metric_precision(selected, support))
  expect_equal(s[["f1"]], metric_f1(selected, support))
})


test_that("a measure with 0/0 is 0", {
  none <- integer(0)
  some <- c(1L, 2L, 5L)
  # Nothing is selected
  expect_identical(metric_fdp(none, some), 0)
  expect_identical(metric_fdp(none, none), 0)
  expect_identical(metric_precision(none, some), 0)
  expect_identical(metric_precision(none, none), 0)
  # The true support is empty
  expect_identical(metric_tpp(some, none), 0)
  expect_identical(metric_tpp(none, none), 0)
  expect_identical(metric_recall(some, none), 0)
  expect_identical(metric_recall(none, none), 0)
  # Coefficient vectors without a non-zero entry
  zero <- numeric(4)
  beta <- c(1, -2, 0, 0)
  expect_identical(metric_fdp_dense(zero, beta), 0)
  expect_identical(metric_fdp_dense(zero, zero), 0)
  expect_identical(metric_tpp_dense(beta, zero), 0)
  expect_identical(metric_tpp_dense(zero, zero), 0)
  # The F1 score of two zeros, and the summary of two empty sets
  expect_identical(metric_f1_score(0, 0), 0)
  expect_identical(metric_f1(none, none), 0)
  expect_identical(unname(metric_summary(none, none)[c("fdp", "tpp", "precision", "f1")]), rep(0, 4))
  # No 0/0: under an empty true support every selected variable is a false positive
  expect_identical(metric_fdp(some, none), 1)
  expect_identical(metric_fdp_dense(beta, zero), 1)
})


test_that("metric_summary of empty sets has the values of the single functions", {
  expect_equal(unname(metric_summary(integer(0), integer(0))), rep(0, 7))
  expect_equal(unname(metric_summary(integer(0), 1:2)), c(0, 0, 2, 0, 0, 0, 0))

  # Null model: both selected variables are false positives
  expect_equal(unname(metric_summary(1:2, integer(0))), c(0, 2, 0, 1, 0, 0, 0))
})


test_that("the summaries of several runs form the matrix of a study", {
  runs <- vapply(1:4, function(i) metric_summary(seq_len(i), 1:2), numeric(7))

  expect_identical(dim(runs), c(7L, 4L))
  expect_identical(rownames(runs), names(metric_summary(1L, 1L)))
  expect_equal(unname(runs["fdp", ]), c(0, 0, 1 / 3, 0.5))
  expect_equal(unname(runs["tpp", ]), c(0.5, 1, 1, 1))
})


test_that("a metric function refuses an index that is missing or negative", {
  # The glue turned such an index into an unsigned C++ integer without a check, which C++ leaves undefined.
  # On an Apple silicon Mac a missing and a negative index were read as the index 0, without an error.
  metrics <- list(metric_true_positives, metric_false_positives, metric_false_negatives, metric_fdp, metric_tpp,
                  metric_precision, metric_recall, metric_f1, metric_summary)
  for (metric in metrics) {
    expect_error(metric(c(1, NA), c(1, 2)),
                 "selected_indices must hold indices of 0 or more. Got: NA at position 2", fixed = TRUE)
    expect_error(metric(c(-5, 1), c(1, 2)),
                 "selected_indices must hold indices of 0 or more. Got: -5 at position 1", fixed = TRUE)
    expect_error(metric(c(1, 2), c(1, NA, 3)),
                 "true_support must hold indices of 0 or more. Got: NA at position 2", fixed = TRUE)
    expect_error(metric(c(1, 2), -1),
                 "true_support must hold indices of 0 or more. Got: -1 at position 1", fixed = TRUE)
    # two wrong arguments stop at the first one, on every compiler
    expect_error(metric(NA, -1), "selected_indices must hold indices", fixed = TRUE)
  }
  # an index of 0 and an empty vector are taken as before
  expect_identical(metric_true_positives(c(0, 2), c(0, 3)), 1L)
  expect_identical(metric_true_positives(integer(0), integer(0)), 0L)
})


test_that("an old name is an error in the tests, and the new names raise no warning", {
  # setup.R sets the option, and the file of the old names gives it back
  expect_identical(getOption("TRexSelector.old_names"), "error")
  expect_error(trex_fdp(1L, 1L), class = "deprecatedError")
  expect_no_warning(metric_fdp(1L, 1L))
  expect_no_warning(metric_summary(1L, 1L))
})
