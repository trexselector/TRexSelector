# =============================================================================
# The selectors check at construction: a refusal of a derived selector leaves X
# untouched, T-Rex+SPCA and the biobank screening refuse what their inner
# selectors would refuse inside select(), the grid of T-Rex+DA has its bound,
# and the two composite selectors run once. The refusal of a solver of another
# selector is in test-trex_selector.R.
# =============================================================================

library(TRexSelector)

.checks_data <- function() {
  set.seed(11)
  n <- 100L
  p <- 20L
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1:4] %*% c(4, -3, 3, 2) + rnorm(n))
  list(X = X, y = y, n = n, p = p)
}

# A control with few random experiments, a seed and no output
.quiet <- function(control, ...) control(K = 4, seed = 7, verbose = FALSE, ...)

.once <- "this selector has run already and can no longer run. Construct a new one."


# =============================================================================
# The derived selectors
# =============================================================================

test_that("a derived selector refuses its options before X is touched", {
  # Before, the base constructor had standardized X in place, and X came back equal up to rounding
  d <- .checks_data()
  X0 <- d$X + 0
  da <- modifyList(.quiet(trex_da_control), list(rho_thresh_da = 2))
  expect_error(trex_da_selector(d$X, d$y, da), "rho_thresh_da must be in [0, 1]", fixed = TRUE)
  expect_error(trex_gvs_selector(d$X, d$y, .quiet(trex_gvs_control, lambda2 = 1, corr_max = 2)),
               "TRexGVSSelector: corr_max must be in [0, 1]", fixed = TRUE)
  screening <- modifyList(.quiet(trex_screening_control), list(lloop_strategy = "HCONCAT"))
  expect_error(trex_screening_selector(d$X, d$y, screening),
               paste0("TRexScreeningSelector: lloop_strategy must be STANDARD, SEEDED, PERMUTATION or ",
                      "PERMUTATION_SEEDED."), fixed = TRUE)
  tikhonov <- modifyList(.quiet(trex_tikhonov_control, penalty_structure = "GROUP_CENTERING",
                                prior_groups = rep(1:10, each = 2), lambda2 = 1),
                         list(cv_dfmax_ratio = Inf))
  expect_error(trex_tikhonov_selector(d$X, d$y, tikhonov),
               "TRexTikhonovSelector: cv_dfmax_ratio must be finite", fixed = TRUE)
  expect_identical(d$X, X0)

  # No selector holds X, so the next one takes it. It standardizes X and gives it back up to rounding.
  expect_no_error(trex_selector(d$X, d$y, .quiet(trex_control))$restore())
  expect_equal(d$X, X0, tolerance = 1e-12)
})

test_that("the claim on X names the selector that was built", {
  d <- .checks_data()
  gvs <- .quiet(trex_gvs_control, lambda2 = 1)
  first <- trex_gvs_selector(d$X, d$y, gvs)
  expect_error(trex_gvs_selector(d$X, d$y, gvs),
               "TRexGVSSelector: the input matrix X is already held by another live", fixed = TRUE)
  first$restore()
  expect_no_error(trex_gvs_selector(d$X, d$y, gvs)$restore())
})

test_that("the check of the base comes before the check of the derived selector", {
  d <- .checks_data()
  da <- modifyList(.quiet(trex_da_control), list(K = 1, rho_thresh_da = 2))
  expect_error(trex_da_selector(d$X, d$y, da), "TRexDASelector: K must be >= 2. Got: 1", fixed = TRUE)
})


# =============================================================================
# The grid of T-Rex+DA
# =============================================================================

test_that("hc_grid_length is between 1 and p for BT, NN and prior groups, and 0 takes min(20, p)", {
  # The library had no upper bound, and a grid longer than p repeats thresholds
  d <- .checks_data()
  X0 <- d$X + 0
  bound <- function(length) {
    sprintf("TRexDASelector: hc_grid_length must be in [1, p], or 0 for min(20, p). Got: hc_grid_length = %.0f, p = 20",
            length)
  }
  for (method in c("BT", "NN")) {
    for (length in c(d$p + 1, 1e6)) {
      expect_error(trex_da_selector(d$X, d$y, .quiet(trex_da_control, da_method = method, hc_grid_length = length)),
                   bound(length), fixed = TRUE)
    }
    for (length in c(0, 1, d$p)) {
      expect_no_error(trex_da_selector(d$X + 0, d$y,
                                       .quiet(trex_da_control, da_method = method, hc_grid_length = length)))
    }
  }
  groups <- list(rep(0:9, each = 2))
  expect_error(trex_da_selector(d$X, d$y, .quiet(trex_da_control, prior_groups = groups, hc_grid_length = d$p + 1)),
               bound(d$p + 1), fixed = TRUE)
  expect_identical(d$X, X0)

  # AR1 and EQUI do not read the grid, so its length is not checked for them
  for (method in c("AR1", "EQUI")) {
    expect_no_error(trex_da_selector(d$X + 0, d$y,
                                     .quiet(trex_da_control, da_method = method, hc_grid_length = 1e6)))
  }
})


# =============================================================================
# T-Rex+GVS as T-Rex+Tikhonov
# =============================================================================

test_that("T-Rex+GVS checks lambda2 and the sizes of its cross-validation at construction", {
  # Before, NaN counted as "not supplied", infinity ran as a fixed value, and a wrong size was refused by
  # the tuner inside select()
  d <- .checks_data()
  X0 <- d$X + 0
  build <- function(...) trex_gvs_selector(d$X, d$y, .quiet(trex_gvs_control, ...))
  for (bad in c(NaN, Inf, -Inf)) {
    expect_error(build(lambda2 = bad), "TRexGVSSelector: lambda2 must be finite", fixed = TRUE)
  }
  expect_error(build(cv_n_folds = 1), "TRexGVSSelector: cv_n_folds must be in [2, n]. Got: cv_n_folds = 1, n = 100",
               fixed = TRUE)
  expect_error(build(cv_n_folds = d$n + 1),
               "TRexGVSSelector: cv_n_folds must be in [2, n]. Got: cv_n_folds = 101, n = 100", fixed = TRUE)
  expect_error(build(cv_n_lambda = 0),
               "TRexGVSSelector: cv_n_lambda must be >= 1 for the rule of lambda2_method. Got: 0", fixed = TRUE)
  expect_error(build(gvs_type = "IEN", cv_n_lambda2 = 0),
               "TRexGVSSelector: cv_n_lambda2 and cv_n_lambda1 must be >= 1", fixed = TRUE)
  expect_identical(d$X, X0)

  # A fixed lambda2 runs no cross-validation, so its sizes are not read
  expect_no_error(trex_gvs_selector(d$X + 0, d$y, .quiet(trex_gvs_control, lambda2 = 1, cv_n_folds = 1)))
})


# =============================================================================
# The two composite selectors
# =============================================================================

test_that("T-Rex+SPCA checks its control and the design at construction", {
  # What the T-Rex+GVS runs refused inside select(), after X was centered and the PCA had run
  d <- .checks_data()
  X0 <- d$X + 0
  build <- function(...) trex_spca_selector(d$X, trex_spca_control(seed = 7, ...))
  expect_error(build(K = 1, lambda2 = 1), "TRexSPCASelector: K must be >= 2. Got: 1", fixed = TRUE)
  expect_error(build(K = 0, lambda2 = 1), "TRexSPCASelector: K must be >= 2. Got: 0", fixed = TRUE)
  expect_error(build(K = 4, lambda2 = 1, corr_max = NaN), "TRexSPCASelector: corr_max must be in [0, 1]",
               fixed = TRUE)
  expect_error(build(K = 4, lambda2 = NaN), "TRexSPCASelector: lambda2 must be finite", fixed = TRUE)
  expect_error(build(K = 4, cv_n_folds = 1),
               "TRexSPCASelector: cv_n_folds must be in [2, n]. Got: cv_n_folds = 1, n = 100", fixed = TRUE)
  expect_identical(d$X, X0)

  # The design, with the positions of R
  for (mode in c("L2", "ZSCORE", "NONE")) {
    control <- trex_spca_control(K = 4, lambda2 = 1, scaling_mode = mode, seed = 7)
    X_nan <- d$X + 0
    X_nan[4, 6] <- NaN
    expect_error(trex_spca_selector(X_nan, control), "TRexSPCASelector: X[4, 6] is not finite", fixed = TRUE)
    X_const <- d$X + 0
    X_const[, 5] <- 2.5
    # The selector centers X in every mode, so the text never points to the scaling mode NONE
    text <- conditionMessage(tryCatch(trex_spca_selector(X_const, control), error = identity))
    expect_match(text, "TRexSPCASelector: column 5 of X is constant", fixed = TRUE, info = mode)
    expect_match(text, "remove it from X (T-Rex+SPCA centers X in every scaling mode).", fixed = TRUE, info = mode)
    expect_no_match(text, "NONE", fixed = TRUE, info = mode)
  }

  # The construction reads X and writes nothing, and the run gives it back
  sel <- trex_spca_selector(d$X, trex_spca_control(K = 4, lambda2 = 1, seed = 7))
  expect_identical(d$X, X0)
  sel$select()
  expect_equal(d$X, X0, tolerance = 1e-12)
})

test_that("the biobank screening checks its control and the data at construction", {
  # What the T-Rex+Screening runs refused at the first phenotype, and the fallback run for a phenotype
  # outside the bounds. The two FDR bounds, which no code checked, must satisfy 0 <= lower <= upper <= 1.
  d <- .checks_data()
  X0 <- d$X + 0
  build <- function(..., Y = d$y) {
    trex_biobank_screening_selector(d$X, Y, trex_biobank_screening_control(seed = 7, ...))
  }
  expect_error(build(K = 4, tFDR = 1.5), "TRexBiobankScreeningSelector: tFDR must be in [0, 1]. Got: 1.5",
               fixed = TRUE)   # the fallback reads it
  bounds <- "TRexBiobankScreeningSelector: the FDR bounds must satisfy 0 <= lower_bound_FDR <= upper_bound_FDR <= 1"
  expect_error(build(K = 4, lower_bound_FDR = 0.2, upper_bound_FDR = 0.1), bounds, fixed = TRUE)
  expect_error(build(K = 4, lower_bound_FDR = -0.1), bounds, fixed = TRUE)
  expect_error(build(K = 4, upper_bound_FDR = 1.5), bounds, fixed = TRUE)
  expect_error(build(K = 4, lower_bound_FDR = NaN), bounds, fixed = TRUE)
  expect_error(build(K = 4, upper_bound_FDR = NaN), bounds, fixed = TRUE)
  expect_error(build(K = 1), "TRexBiobankScreeningSelector: K must be >= 2. Got: 1", fixed = TRUE)

  y_nan <- d$y
  y_nan[3] <- NaN
  expect_error(build(K = 4, Y = y_nan), "TRexBiobankScreeningSelector: y[3] is not finite (NaN or Inf).",
               fixed = TRUE)
  Y <- cbind(d$y, d$y)
  Y[8, 2] <- Inf
  expect_error(build(K = 4, Y = Y), "TRexBiobankScreeningSelector: Y[8, 2] is not finite (NaN or Inf).",
               fixed = TRUE)
  expect_identical(d$X, X0)

  X_nan <- d$X + 0
  X_nan[4, 6] <- NaN
  expect_error(trex_biobank_screening_selector(X_nan, d$y, trex_biobank_screening_control(K = 4)),
               "TRexBiobankScreeningSelector: X[4, 6] is not finite", fixed = TRUE)
  X_const <- d$X + 0
  X_const[, 5] <- 2.5
  expect_error(trex_biobank_screening_selector(X_const, d$y, trex_biobank_screening_control(K = 4)),
               "TRexBiobankScreeningSelector: column 5 of X is constant", fixed = TRUE)

  # Bounds that are in range, the two ends included
  for (pair in list(c(0, 1), c(0.1, 0.1))) {
    expect_no_error(trex_biobank_screening_selector(
      d$X + 0, d$y, trex_biobank_screening_control(K = 4, lower_bound_FDR = pair[1], upper_bound_FDR = pair[2])
    ))
  }
})


# =============================================================================
# One run
# =============================================================================

test_that("T-Rex+SPCA runs once and keeps its result", {
  # Before, a second select() ran again, with another result under a negative seed
  d <- .checks_data()
  sel <- trex_spca_selector(d$X, trex_spca_control(K = 4, lambda2 = 1, seed = 7))
  sel$select()
  V <- sel$V
  for (i in 1:2) {
    expect_error(sel$select(), paste0("TRexSPCASelector: ", .once), fixed = TRUE)
  }
  expect_identical(sel$V, V)
  expect_identical(sel$get_result()$V, V)
})

test_that("the biobank screening runs once, for a response vector and for a response matrix", {
  d <- .checks_data()
  control <- trex_biobank_screening_control(K = 4, seed = 7)
  sel <- trex_biobank_screening_selector(d$X, d$y, control)
  expect_s3_class(sel$select(), "TRexBiobankScreeningResult")
  expect_error(sel$select(), paste0("TRexBiobankScreeningSelector: ", .once), fixed = TRUE)

  multi <- trex_biobank_screening_selector(d$X + 0, cbind(d$y, -d$y), control)
  expect_length(multi$select(), 2L)
  expect_error(multi$select(), paste0("TRexBiobankScreeningSelector: ", .once), fixed = TRUE)
})
