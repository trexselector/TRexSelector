# =============================================================================
# Unit tests for ml_methods (ml_methods.R)
#
# Test groups:
#   1.  MLZScoreScaler — basic fit, transform, inverse_transform, getters
#   2.  MLZScoreScaler — no centering (center = FALSE)
#   3.  MLZScoreScaler — constant column (dropped_indices is 1-based)
#   4.  MLZScoreScaler — save/load round-trip
#   5.  MLLpNormScaler — L2 norm fit, transform, inverse_transform, getters
#   6.  MLLpNormScaler — L1 norm fit, transform, getters
#   7.  MLLpNormScaler — no centering (center = FALSE)
#   8.  MLLpNormScaler — constant column (dropped_indices is 1-based)
#   9.  MLLpNormScaler — save/load round-trip
#   13. MLRidgeCV  — cross-validation rules (index ordering, 1SE threshold)
#   14. MLRidgeCV  — edge cases (dimension mismatch, invalid folds)
#
# Index convention (R convention throughout):
#   get_dropped_indices() returns 1-based column indices.
#   index_min() and index_1se() in MLRidgeCV are 1-based.
#   solve_path()$best_index in RidgeGCV is 1-based.
# =============================================================================

library(TRexSelector)

# =============================================================================
# Group 1: MLZScoreScaler — basic fit, transform, inverse_transform
# Mirrors C++ test ZScoreScalerBasic
# Data: 3x2 matrix, col1 = {1,2,3}, col2 = {4,6,8}
#   means:  {2, 6};  scales (sample std): {1, 2}
# =============================================================================

test_that("a design without columns is refused by the fits that build a lambda grid", {
  y <- rnorm(40)
  X <- matrix(0, 40, 0)
  expect_error(ml_ridge_cv()$fit(X, y, n_folds = 4),
               "RidgeCV: fit(): the number of columns of X must be >= 1. Got: 0", fixed = TRUE)
  expect_error(ml_elastic_net()$fit(X, y), "ElasticNet: the number of columns of X must be >= 1. Got: 0",
               fixed = TRUE)
  expect_error(ml_elastic_net_cv()$fit(X, y, n_folds = 4),
               "ElasticNetCV: fit(): the number of columns of X must be >= 1. Got: 0", fixed = TRUE)
})

test_that("MLZScoreScaler basic fit: correct means and scales", {
  data <- matrix(c(1, 2, 3, 4, 6, 8), nrow = 3, ncol = 2)
  scaler <- ml_zscore_scaler(center = TRUE, scale = TRUE)
  scaler$fit(data)

  expect_true(scaler$is_fitted())
  expect_true(scaler$get_center())
  expect_true(scaler$get_scale())
  expect_equal(scaler$get_centers()[1], 2.0)
  expect_equal(scaler$get_centers()[2], 6.0)
  expect_equal(scaler$get_scales()[1], 1.0)
  expect_equal(scaler$get_scales()[2], 2.0)
})

test_that("MLZScoreScaler basic transform produces standardized columns", {
  data <- matrix(c(1, 2, 3, 4, 6, 8), nrow = 3, ncol = 2)
  scaler <- ml_zscore_scaler()
  scaler$fit(data)
  scaler$transform_inplace(data)
  result <- data

  # col 1: (x - 2) / 1 = -1, 0, 1
  expect_equal(result[1, 1], -1.0)
  expect_equal(result[2, 1],  0.0)
  expect_equal(result[3, 1],  1.0)
  # col 2: (x - 6) / 2 = -1, 0, 1
  expect_equal(result[1, 2], -1.0)
  expect_equal(result[2, 2],  0.0)
  expect_equal(result[3, 2],  1.0)
})

test_that("the in-place scaler methods write into their argument and return as the library does", {
  X <- matrix(c(1, 2, 3, 4, 6, 8), nrow = 3, ncol = 2)
  for (make in list(ml_zscore_scaler, ml_lp_norm_scaler)) {
    data <- X + 0
    scaler <- make()
    fitted <- withVisible(scaler$fit_transform_inplace(data))
    expect_false(fitted$visible)
    expect_identical(fitted$value, scaler)               # the scaler, so a call chains
    expect_equal(data, make()$fit_transform(X), tolerance = 0)
    back <- withVisible(scaler$inverse_transform_inplace(data))
    expect_false(back$visible)
    expect_null(back$value)
    expect_equal(data, X, tolerance = 1e-12)
    again <- withVisible(scaler$transform_inplace(data))
    expect_false(again$visible)
    expect_null(again$value)
    expect_equal(data, make()$fit_transform(X), tolerance = 1e-12)
  }
})

test_that("an in-place scaler method stops for an input that it cannot write in place", {
  X <- matrix(c(1, 2, 3, 4, 6, 8), nrow = 3, ncol = 2)
  whole <- matrix(1:6, nrow = 3, ncol = 2)
  frame <- as.data.frame(X)
  cases <- list(list(make = ml_zscore_scaler, class = "MLZScoreScaler"),
                list(make = ml_lp_norm_scaler, class = "MLLpNormScaler"))
  for (case in cases) {
    scaler <- case$make()$fit(X)
    text <- function(method, arg, got, copying) {
      paste0(sub("^ML", "", case$class), ": ", method, "(): ", arg,
             " must be a matrix in double storage or a memory-mapped matrix, because ",
             "it is scaled in place. Got: ", got, ". Call ", copying, "() for a scaled copy, or convert ", arg,
             " first.")
    }
    expect_error(scaler$transform_inplace(whole),
                 text("transform_inplace", "X", "a matrix in integer storage", "transform"), fixed = TRUE)
    expect_error(scaler$fit_transform_inplace(frame),
                 text("fit_transform_inplace", "X", "a data.frame", "fit_transform"), fixed = TRUE)
    expect_error(scaler$inverse_transform_inplace(c(1, 2, 3)),
                 text("inverse_transform_inplace", "X_scaled", "a numeric", "inverse_transform"), fixed = TRUE)
    # The object of the caller is as it was, and the copying methods take such an input
    expect_identical(whole, matrix(1:6, nrow = 3, ncol = 2))
    expect_equal(scaler$transform(whole), scaler$transform(whole + 0))
    expect_equal(unname(scaler$transform(frame)), scaler$transform(X))
  }
})

test_that("the getters of a scaler stop before fit() with the error of the library", {
  cases <- list(list(make = ml_zscore_scaler, name = "ZScoreScaler"),
                list(make = ml_lp_norm_scaler, name = "LpNormScaler"))
  for (case in cases) {
    scaler <- case$make()
    for (getter in c("get_centers", "get_scales", "get_dropped_indices")) {
      error <- tryCatch(scaler[[getter]](), error = identity)
      expect_s3_class(error, "std::logic_error")
      expect_identical(conditionMessage(error), paste0(case$name, ": ", getter, "() called before fit()."))
    }
    scaler$fit(matrix(c(1, 2, 3, 5, 5, 5), nrow = 3, ncol = 2))
    expect_length(scaler$get_centers(), 2L)
    expect_length(scaler$get_scales(), 2L)
    expect_identical(scaler$get_dropped_indices(), 2L)   # the constant column, an integer counted from 1
  }
})

test_that("MLZScoreScaler inverse_transform restores original values", {
  data <- matrix(c(1, 2, 3, 4, 6, 8), nrow = 3, ncol = 2)
  scaler <- ml_zscore_scaler()
  scaler$fit(data)
  scaler$transform_inplace(data)
  transformed <- data
  scaler$inverse_transform_inplace(transformed)
  restored    <- transformed

  expect_equal(restored[1, 1], 1.0, tolerance = 1e-10)
  expect_equal(restored[3, 2], 8.0, tolerance = 1e-10)
})

# =============================================================================
# Group 2: MLZScoreScaler — no centering
# Mirrors C++ test ZScoreScalerNoCentering
# Data: {1, 3, 5};  center=FALSE → RMS around 0 (R's scale() behavior)
#   var = (1^2 + 3^2 + 5^2) / (n-1) = 35 / 2 = 17.5
#   std = sqrt(17.5)
# =============================================================================

test_that("MLZScoreScaler no centering: center stored as 0, scale uses RMS around 0", {
  data   <- matrix(c(1, 3, 5), nrow = 3, ncol = 1)
  scaler <- ml_zscore_scaler(center = FALSE, scale = TRUE)
  scaler$fit(data)

  expect_equal(scaler$get_centers()[1], 0.0)
  expect_equal(scaler$get_scales()[1], sqrt(17.5), tolerance = 1e-12)
})

test_that("MLZScoreScaler no centering: transform divides by RMS around 0", {
  data   <- matrix(c(1, 3, 5), nrow = 3, ncol = 1)
  scaler <- ml_zscore_scaler(center = FALSE, scale = TRUE)
  scaler$fit(data)
  scaler$transform_inplace(data)
  result <- data

  expect_equal(result[1, 1], 1.0 / sqrt(17.5), tolerance = 1e-12)
  expect_equal(result[2, 1], 3.0 / sqrt(17.5), tolerance = 1e-12)
  expect_equal(result[3, 1], 5.0 / sqrt(17.5), tolerance = 1e-12)
})

# =============================================================================
# Group 3: MLZScoreScaler — constant column
# Mirrors C++ test ZScoreScalerConstantColumn
# Constant column → std = 0 → scale set to 1.0, column index added to
# dropped_indices (1-based in R).  sklearn semantics: the column is still
# centered (constant becomes 0); only the division is suppressed.
# =============================================================================

test_that("MLZScoreScaler constant column: scale is 1, dropped_indices is 1-based", {
  data   <- matrix(rep(42.0, 3), nrow = 3, ncol = 1)
  scaler <- ml_zscore_scaler()
  scaler$fit(data)

  expect_equal(scaler$get_scales()[1], 1.0)
  dropped <- scaler$get_dropped_indices()
  expect_length(dropped, 1L)
  expect_equal(dropped[1], 1L)   # 1-based: column 1 (C++ column 0)
})

test_that("MLZScoreScaler constant column: still centered to 0, inverse restores", {
  data   <- matrix(rep(42.0, 3), nrow = 3, ncol = 1)
  scaler <- ml_zscore_scaler()
  scaler$fit(data)
  scaler$transform_inplace(data)
  result <- data

  expect_equal(result[1, 1], 0.0)
  expect_equal(result[2, 1], 0.0)
  expect_equal(result[3, 1], 0.0)

  scaler$inverse_transform_inplace(result)
  restored <- result
  expect_equal(restored[1, 1], 42.0)
  expect_equal(restored[3, 1], 42.0)
})

# =============================================================================
# Group 4: MLZScoreScaler — save/load round-trip
# Mirrors C++ test ZScoreScalerSerialization
# =============================================================================

test_that("MLZScoreScaler save/load preserves means, scales, dropped_indices", {
  data     <- matrix(c(1, 2, 3, 4, 6, 8), nrow = 3, ncol = 2)
  original <- ml_zscore_scaler()
  original$fit(data)

  tf <- tempfile()
  on.exit(unlink(tf))
  original$save(tf)

  restored <- ml_zscore_scaler()
  restored$load(tf)

  expect_true(restored$is_fitted())
  expect_equal(restored$get_centers(),           original$get_centers())
  expect_equal(restored$get_scales(),          original$get_scales())
  expect_equal(restored$get_dropped_indices(), original$get_dropped_indices())
})

# =============================================================================
# Group 5: MLLpNormScaler — L2 norm
# Mirrors C++ test LpNormScalerL2
# Data: {1, 2, 3};  center=TRUE → centered: {-1, 0, 1}, L2 norm = sqrt(2)
# =============================================================================

test_that("get_norm_type() of the Lp-norm scaler returns the norm that norm_type took", {
  # the enumerator as a string: the getter once returned the positions 0 and 1 of the C++ enumerators
  expect_identical(ml_lp_norm_scaler(norm_type = "L1")$get_norm_type(), "L1")
  expect_identical(ml_lp_norm_scaler(norm_type = "L2")$get_norm_type(), "L2")
  expect_identical(ml_lp_norm_scaler(norm_type = "l1")$get_norm_type(), "L1")
  expect_identical(ml_lp_norm_scaler()$get_norm_type(), "L2")
  expect_error(ml_lp_norm_scaler(norm_type = "L3"), "norm_type must be one of \"L1\", \"L2\", in any case.",
               fixed = TRUE)
})

test_that("the result of the SVD is a record of the class SVDResult", {
  res <- ml_svd()$compute(matrix(rnorm(40), 8, 5), M = 2L)
  expect_s3_class(res, c("SVDResult", "trex_record"), exact = TRUE)
  expect_named(res, c("U", "S", "V"))
})

test_that("MLLpNormScaler L2: correct means and scales", {
  data   <- matrix(c(1, 2, 3), nrow = 3, ncol = 1)
  scaler <- ml_lp_norm_scaler(norm_type = "L2", center = TRUE)
  scaler$fit(data)

  expect_equal(scaler$get_centers()[1],  2.0)
  expect_equal(scaler$get_scales()[1], sqrt(2.0))
})

test_that("MLLpNormScaler L2: transform normalises to unit L2 norm of centered data", {
  data   <- matrix(c(1, 2, 3), nrow = 3, ncol = 1)
  scaler <- ml_lp_norm_scaler(norm_type = "L2", center = TRUE)
  scaler$fit(data)
  scaler$transform_inplace(data)
  result <- data

  expect_equal(result[1, 1], -1.0 / sqrt(2.0))
  expect_equal(result[2, 1],  0.0)
  expect_equal(result[3, 1],  1.0 / sqrt(2.0))
})

test_that("MLLpNormScaler L2: inverse_transform restores original values", {
  data   <- matrix(c(1, 2, 3), nrow = 3, ncol = 1)
  scaler <- ml_lp_norm_scaler(norm_type = "L2", center = TRUE)
  scaler$fit(data)
  scaler$transform_inplace(data)
  transformed <- data
  scaler$inverse_transform_inplace(transformed)
  restored    <- transformed

  expect_equal(restored[1, 1], 1.0, tolerance = 1e-10)
  expect_equal(restored[3, 1], 3.0, tolerance = 1e-10)
})

# =============================================================================
# Group 6: MLLpNormScaler — L1 norm
# Mirrors C++ test LpNormScalerL1
# Data: {1, 2, 3};  center=TRUE → centered: {-1, 0, 1}, L1 norm = 2.0
# =============================================================================

test_that("MLLpNormScaler L1: correct scale (L1 norm of centered data)", {
  data   <- matrix(c(1, 2, 3), nrow = 3, ncol = 1)
  scaler <- ml_lp_norm_scaler(norm_type = "L1", center = TRUE)
  scaler$fit(data)

  expect_equal(scaler$get_scales()[1], 2.0)
})

test_that("MLLpNormScaler L1: transform normalises to unit L1 norm", {
  data   <- matrix(c(1, 2, 3), nrow = 3, ncol = 1)
  scaler <- ml_lp_norm_scaler(norm_type = "L1", center = TRUE)
  scaler$fit(data)
  scaler$transform_inplace(data)
  result <- data

  expect_equal(result[1, 1], -0.5)
  expect_equal(result[2, 1],  0.0)
  expect_equal(result[3, 1],  0.5)
})

# =============================================================================
# Group 7: MLLpNormScaler — no centering, L2
# Mirrors C++ test LpNormScalerNoCenteringL2
# Data: {3, 4, 0};  center=FALSE → L2 norm of raw data = sqrt(9+16+0) = 5
# =============================================================================

test_that("MLLpNormScaler no centering L2: mean is 0, scale is L2 norm of raw data", {
  data   <- matrix(c(3, 4, 0), nrow = 3, ncol = 1)
  scaler <- ml_lp_norm_scaler(norm_type = "L2", center = FALSE)
  scaler$fit(data)

  expect_equal(scaler$get_centers()[1],  0.0)
  expect_equal(scaler$get_scales()[1], 5.0)
})

test_that("MLLpNormScaler no centering L2: transform divides by L2 norm", {
  data   <- matrix(c(3, 4, 0), nrow = 3, ncol = 1)
  scaler <- ml_lp_norm_scaler(norm_type = "L2", center = FALSE)
  scaler$fit(data)
  scaler$transform_inplace(data)
  result <- data

  expect_equal(result[1, 1], 0.6)
  expect_equal(result[2, 1], 0.8)
  expect_equal(result[3, 1], 0.0)
})

# =============================================================================
# Group 8: MLLpNormScaler — constant column
# Mirrors C++ test LpNormScalerConstantColumn
# Constant column → centered values all 0 → norm = 0 → scale set to 1.0,
# column added to dropped_indices (1-based).  sklearn semantics: still
# centered (constant becomes 0); only the division is suppressed.
# =============================================================================

test_that("MLLpNormScaler constant column: scale is 1, dropped_indices is 1-based", {
  data   <- matrix(rep(5.0, 3), nrow = 3, ncol = 1)
  scaler <- ml_lp_norm_scaler(norm_type = "L2", center = TRUE)
  scaler$fit(data)

  expect_equal(scaler$get_scales()[1], 1.0)
  dropped <- scaler$get_dropped_indices()
  expect_length(dropped, 1L)
  expect_equal(dropped[1], 1L)   # 1-based: column 1 (C++ column 0)
})

test_that("MLLpNormScaler constant column: still centered to 0, inverse restores", {
  data   <- matrix(rep(5.0, 3), nrow = 3, ncol = 1)
  scaler <- ml_lp_norm_scaler(norm_type = "L2", center = TRUE)
  scaler$fit(data)
  scaler$transform_inplace(data)
  result <- data

  expect_equal(result[1, 1], 0.0)
  expect_equal(result[2, 1], 0.0)
  expect_equal(result[3, 1], 0.0)

  scaler$inverse_transform_inplace(result)
  restored <- result
  expect_equal(restored[1, 1], 5.0)
  expect_equal(restored[3, 1], 5.0)
})

# =============================================================================
# Group 9: MLLpNormScaler — save/load round-trip
# Mirrors C++ test LpNormScalerSerialization
# =============================================================================

test_that("MLLpNormScaler save/load preserves means, scales, dropped_indices", {
  data     <- matrix(c(1, 2, 3), nrow = 3, ncol = 1)
  original <- ml_lp_norm_scaler(norm_type = "L2", center = TRUE)
  original$fit(data)

  tf <- tempfile()
  on.exit(unlink(tf))
  original$save(tf)

  restored <- ml_lp_norm_scaler(norm_type = "L2", center = TRUE)
  restored$load(tf)

  expect_true(restored$is_fitted())
  expect_equal(restored$get_centers(),           original$get_centers())
  expect_equal(restored$get_scales(),          original$get_scales())
  expect_equal(restored$get_dropped_indices(), original$get_dropped_indices())
})


# =============================================================================
# Group 10: fit_transform_inplace — R's scale() in one call
# =============================================================================

test_that("MLZScoreScaler fit_transform_inplace matches base::scale()", {
  set.seed(7)
  data     <- matrix(rnorm(30 * 4), 30, 4)
  expected <- scale(data, center = TRUE, scale = TRUE)

  scaler <- ml_zscore_scaler()
  scaler$fit_transform_inplace(data)
  result <- data

  expected_mat <- expected
  attr(expected_mat, "scaled:center") <- NULL
  attr(expected_mat, "scaled:scale") <- NULL

  expect_true(scaler$is_fitted())
  expect_equal(result, unclass(expected_mat), tolerance = 1e-12)
  expect_equal(scaler$get_centers(), as.numeric(attr(expected, "scaled:center")),
               tolerance = 1e-12)
  expect_equal(scaler$get_scales(), as.numeric(attr(expected, "scaled:scale")),
               tolerance = 1e-12)
})

test_that("MLZScoreScaler center=FALSE matches base::scale(center = FALSE)", {
  set.seed(8)
  data     <- matrix(rnorm(20 * 3) + 5.0, 20, 3)
  expected <- scale(data, center = FALSE, scale = TRUE)

  scaler <- ml_zscore_scaler(center = FALSE, scale = TRUE)
  scaler$fit_transform_inplace(data)
  result <- data

  expected_mat <- expected
  attr(expected_mat, "scaled:scale") <- NULL

  expect_equal(result, unclass(expected_mat), tolerance = 1e-12)
})

test_that("MLLpNormScaler fit_transform_inplace equals fit + transform", {
  set.seed(9)
  data  <- matrix(rnorm(25 * 3), 25, 3)
  X_one <- data + 0.0
  X_two <- data + 0.0

  one_call <- ml_lp_norm_scaler(norm_type = "L2")
  one_call$fit_transform_inplace(X_one)
  r1 <- X_one

  two_calls <- ml_lp_norm_scaler(norm_type = "L2")
  two_calls$fit(X_two)
  two_calls$transform_inplace(X_two)
  r2 <- X_two

  expect_equal(r1, r2, tolerance = 0)
})


# =============================================================================
# Group 13: MLRidgeCV — cross-validation rules
# Mirrors C++ test RidgeCVTest::CrossValidationRules
# All indices (index_min, index_1se) are 1-based (R convention).
# =============================================================================

test_that("MLRidgeCV CV: cv_errors and cv_std have length n_lambda", {
  set.seed(42)
  n <- 150L
  p <- 20L
  X <- matrix(rnorm(n * p), n, p)
  y <- X %*% rnorm(p) + rnorm(n) * 2.0

  m <- ml_ridge_cv()
  m$fit(X, y, n_folds = 5L, n_lambda = 100L, lambda_ratio = 1000.0, seed = 42L)

  expect_equal(length(m$get_cv_mse()), 100L)
  expect_equal(length(m$get_cv_sem()),    100L)
})

test_that("MLRidgeCV CV: index_1se >= index_min and cv_1se >= cv_min", {
  set.seed(42)
  n <- 150L
  p <- 20L
  X <- matrix(rnorm(n * p), n, p)
  y <- X %*% rnorm(p) + rnorm(n) * 2.0

  m <- ml_ridge_cv()
  m$fit(X, y, n_folds = 5L, n_lambda = 100L, lambda_ratio = 1000.0, seed = 42L)

  idx_min <- m$get_index_min()   # 1-based
  idx_1se <- m$get_index_1se()   # 1-based

  # Lambda grid is increasing; 1SE rule picks a more regularised (larger)
  # lambda → higher index; its CV error must be >= the minimum CV error
  expect_gte(idx_1se, idx_min)
  expect_gte(m$get_cv_1se(), m$get_cv_min())

  # Indices must fall inside [1, n_lambda]
  expect_gte(idx_min, 1L)
  expect_lte(idx_1se, 100L)
})

test_that("MLRidgeCV CV: mse at index_1se <= mse_min + sem_min (1SE rule)", {
  set.seed(42)
  n <- 150L
  p <- 20L
  X <- matrix(rnorm(n * p), n, p)
  y <- X %*% rnorm(p) + rnorm(n) * 2.0

  m <- ml_ridge_cv()
  m$fit(X, y, n_folds = 5L, n_lambda = 100L, lambda_ratio = 1000.0, seed = 42L)

  mse     <- m$get_cv_mse()
  sem     <- m$get_cv_sem()
  idx_min <- m$get_index_min()   # 1-based
  idx_1se <- m$get_index_1se()   # 1-based

  threshold <- mse[idx_min] + sem[idx_min]
  expect_lte(mse[idx_1se], threshold)
})

# =============================================================================
# Group 14: MLRidgeCV — edge cases
# Mirrors C++ test RidgeCVTest::EdgeCases
# =============================================================================

test_that("MLRidgeCV rejects dimension mismatch between X and y", {
  X     <- matrix(rnorm(100), 20, 5)
  y_bad <- rnorm(21)
  m     <- ml_ridge_cv()
  expect_error(m$fit(X, y_bad))
})

test_that("MLRidgeCV rejects n_folds < 2", {
  X <- matrix(rnorm(100), 20, 5)
  y <- rnorm(20)
  m <- ml_ridge_cv()
  expect_error(m$fit(X, y, n_folds = 1L))
})

test_that("MLRidgeCV rejects n_folds > n", {
  X <- matrix(rnorm(100), 20, 5)
  y <- rnorm(20)
  m <- ml_ridge_cv()
  expect_error(m$fit(X, y, n_folds = 25L))
})

test_that("MLRidgeCV reports the interpolation regime and grid-edge picks", {
  set.seed(7)
  # p < n_train in every fold: no interpolation, default grid of 100 points
  X <- matrix(rnorm(150 * 20), 150, 20)
  y <- X %*% rnorm(20) + rnorm(150)
  m <- ml_ridge_cv()
  m$fit(X, y, n_folds = 5L, seed = 1L)
  expect_length(m$get_lambdas(), 100L)
  expect_false(m$is_interpolating())
  expect_type(m$is_selection_at_grid_edge(), "logical")
  # p >= n_train in every fold: the lambda -> 0 end interpolates
  Xw <- matrix(rnorm(30 * 60), 30, 60)
  yw <- Xw[, 1:3] %*% c(2, -1, 1) + rnorm(30)
  mw <- ml_ridge_cv()
  mw$fit(Xw, yw, n_folds = 5L, seed = 1L)
  expect_true(mw$is_interpolating())
  # a two-point grid puts every pick on an edge
  me <- ml_ridge_cv()
  me$fit(X, y, n_folds = 5L, n_lambda = 2L, seed = 1L)
  expect_true(me$is_selection_at_grid_edge())
})


# =============================================================================
# Group 15: MLSVD — compute top-M SVD
# =============================================================================

test_that("MLSVD compute returns correct dimensions (tall matrix)", {
  set.seed(42)
  X <- matrix(rnorm(40 * 8), 40, 8)
  M <- 3L
  res <- ml_svd()$compute(X, M)

  expect_named(res, c("U", "S", "V"))
  expect_equal(dim(res$U), c(40L, M))
  expect_equal(length(res$S), M)
  expect_equal(dim(res$V), c(8L, M))
})

test_that("MLSVD compute returns correct dimensions (wide matrix)", {
  set.seed(42)
  X <- matrix(rnorm(10 * 30), 10, 30)
  M <- 4L
  res <- ml_svd()$compute(X, M)

  expect_equal(dim(res$U), c(10L, M))
  expect_equal(length(res$S), M)
  expect_equal(dim(res$V), c(30L, M))
})

test_that("MLSVD singular values are non-negative and non-increasing", {
  set.seed(7)
  X <- matrix(rnorm(30 * 10), 30, 10)
  res <- ml_svd()$compute(X, M = 5L)

  expect_true(all(res$S >= 0))
  expect_true(all(diff(res$S) <= 0))
})

test_that("MLSVD U columns are orthonormal", {
  set.seed(3)
  X  <- matrix(rnorm(40 * 8), 40, 8)
  U  <- ml_svd()$compute(X, M = 4L)$U
  UtU <- t(U) %*% U
  expect_equal(UtU, diag(4L), tolerance = 1e-10)
})

test_that("MLSVD V columns are orthonormal", {
  set.seed(5)
  X  <- matrix(rnorm(40 * 8), 40, 8)
  V  <- ml_svd()$compute(X, M = 4L)$V
  VtV <- t(V) %*% V
  expect_equal(VtV, diag(4L), tolerance = 1e-10)
})

test_that("MLSVD low-rank reconstruction is accurate (full rank)", {
  # For full-rank M, X = U diag(S) t(V) should be exact.
  set.seed(9)
  n <- 8; p <- 6; M <- 6L
  X   <- matrix(rnorm(n * p), n, p)
  res <- ml_svd()$compute(X, M)
  X_rec <- res$U %*% diag(res$S) %*% t(res$V)
  expect_equal(X_rec, X, tolerance = 1e-8)
})

test_that("MLSVD rejects M = 0", {
  expect_error(ml_svd()$compute(matrix(rnorm(20), 5, 4), M = 0L))
})

test_that("MLSVD rejects M > min(n, p)", {
  expect_error(ml_svd()$compute(matrix(rnorm(20), 5, 4), M = 5L))
})


# =============================================================================
# Group 16: PCA — fit, transform, getters, RAII restore
# =============================================================================

test_that("PCA fit returns correct score and loading dimensions", {
  set.seed(42)
  X <- matrix(rnorm(30 * 8), 30, 8)
  M <- 3L
  pca <- ml_pca(center = TRUE)
  pca$fit(X, M)

  expect_equal(dim(pca$get_scores()),   c(30L, M))
  expect_equal(dim(pca$get_loadings()), c(8L, M))
  expect_equal(length(pca$get_explained_variance()), M)
})

test_that("PCA loadings are orthonormal", {
  set.seed(1)
  X <- matrix(rnorm(40 * 6), 40, 6)
  pca <- ml_pca()
  pca$fit(X, M = 4L)
  V   <- pca$get_loadings()
  VtV <- t(V) %*% V
  expect_equal(VtV, diag(4L), tolerance = 1e-10)
})

test_that("PCA explained variance is non-negative and non-increasing", {
  set.seed(2)
  X <- matrix(rnorm(50 * 10), 50, 10)
  pca <- ml_pca()
  pca$fit(X, M = 6L)
  ev <- pca$get_explained_variance()

  expect_true(all(ev >= 0))
  expect_true(all(diff(ev) <= 1e-10))
})

test_that("PCA get_means stores column means when center = TRUE", {
  set.seed(3)
  X <- matrix(rnorm(20 * 4), 20, 4)
  # Capture column means before fit() preprocesses X in-place.
  col_means <- colMeans(X)
  pca <- ml_pca(center = TRUE, normalize = FALSE)
  pca$fit(X, M = 2L)
  expect_equal(pca$get_means(), col_means, tolerance = 1e-12)
})

test_that("PCA get_means is zero when center = FALSE", {
  set.seed(4)
  X <- matrix(rnorm(20 * 4), 20, 4)
  pca <- ml_pca(center = FALSE, normalize = FALSE)
  pca$fit(X, M = 2L)
  expect_equal(pca$get_means(), rep(0.0, 4L), tolerance = 1e-12)
})

test_that("PCA get_norms is one when normalize = FALSE", {
  set.seed(8)
  X <- matrix(rnorm(20 * 4), 20, 4)
  pca <- ml_pca(normalize = FALSE)
  pca$fit(X, M = 2L)
  expect_equal(pca$get_norms(), rep(1.0, 4L), tolerance = 1e-12)
})

test_that("PCA transform scores match fit scores for training data", {
  set.seed(5)
  n <- 30; p <- 6; M <- 3L
  X <- matrix(rnorm(n * p), n, p)
  pca <- ml_pca(center = TRUE)
  pca$fit(X, M)
  # X was preprocessed in-place by fit(); restore brings it back to
  # the original values. transform() on the restored original X must
  # reproduce the fit scores.
  pca$restore()
  Z_transform <- pca$transform(X)
  expect_equal(Z_transform, pca$get_scores(), tolerance = 1e-10)
})

test_that("PCA transform held-out data has correct shape", {
  set.seed(6)
  X     <- matrix(rnorm(30 * 6), 30, 6)
  X_new <- matrix(rnorm(10 * 6), 10, 6)
  pca <- ml_pca()
  pca$fit(X, M = 3L)
  Z_new <- pca$transform(X_new)
  expect_equal(dim(Z_new), c(10L, 3L))
})

test_that("PCA restore un-centers and un-scales X", {
  set.seed(7)
  X <- matrix(rnorm(20 * 4), 20, 4)
  # `X * 1.0` forces a deep copy; R's COW does not protect against direct
  # Rcpp/Eigen writes to the underlying SEXP memory.
  X_orig <- X * 1.0
  pca <- ml_pca(center = TRUE, normalize = TRUE)
  pca$fit(X, M = 2L)
  # X was preprocessed in-place by fit(); restore should undo that
  pca$restore()
  expect_equal(X, X_orig, tolerance = 1e-12)
})

test_that("PCA rejects M > min(n, p)", {
  X <- matrix(rnorm(20), 5, 4)
  X_orig <- X + 0
  expect_error(ml_pca()$fit(X, M = 5L))
  expect_identical(X, X_orig)
})

test_that("PCA fit returns the result as a record, and the getters read it", {
  set.seed(9)
  X <- matrix(rnorm(30 * 6), 30, 6)
  pca <- ml_pca()
  res <- pca$fit(X, M = 3)
  expect_identical(class(res), c("PCAResult", "trex_record"))
  expect_identical(names(res), c("Z", "V", "explained_variance"))
  expect_identical(pca$get_scores(), res$Z)
  expect_identical(pca$get_loadings(), res$V)
  expect_identical(pca$get_explained_variance(), res$explained_variance)
  pca$restore()
})

test_that("PCA takes its settings by name and in their order", {
  expect_identical(ml_pca(n_threads = 2)$get_num_threads(), 2L)
  expect_identical(ml_pca(TRUE, FALSE, 2)$get_num_threads(), 2L)
  set.seed(10)
  X <- matrix(rnorm(20 * 4), 20, 4)
  expect_identical(ml_pca(FALSE, FALSE)$fit(X, 2)$V, ml_pca(center = FALSE, normalize = FALSE)$fit(X, 2)$V)
  expect_equal(ml_pca(norm = FALSE)$fit(X + 0, 2)$V, ml_pca(normalize = FALSE)$fit(X + 0, 2)$V)
  expect_error(ml_pca(scale = TRUE), "ml_pca() got an unused argument: scale", fixed = TRUE)
  expect_error(ml_pca(TRUE, TRUE, 1, 2), "ml_pca() got an unused argument.", fixed = TRUE)
  expect_error(ml_pca(TRUE, center = FALSE, normalize = TRUE, n_threads = 1),
               "ml_pca() got an unused argument.", fixed = TRUE)
})

test_that("PCA before fit: restore does nothing, and every getter stops as C++ and Python do", {
  pca <- ml_pca()
  expect_identical(pca$restore(), pca)
  for (getter in c("get_scores", "get_loadings", "get_explained_variance", "get_means", "get_norms")) {
    expect_error(pca[[getter]](), paste0("PCA: ", getter, "() called before fit()."), fixed = TRUE, info = getter)
  }
  expect_error(pca$transform(matrix(0, 2, 4)), "PCA: transform() called before fit().", fixed = TRUE)
  expect_error(pca$fit(), "PCA: fit() has no data. Use fit(X, M).", fixed = TRUE)
})

test_that("a second PCA fit gives the first matrix back and fits the new data", {
  set.seed(11)
  X <- matrix(rnorm(20 * 6), 20, 6)
  Y <- matrix(rnorm(25 * 4), 25, 4)
  X_orig <- X + 0
  Y_orig <- Y + 0
  pca <- ml_pca()
  pca$fit(X, 3)
  expect_false(isTRUE(all.equal(X, X_orig)))
  second <- pca$fit(Y, 2)
  expect_equal(X, X_orig, tolerance = 1e-12)
  expect_false(isTRUE(all.equal(Y, Y_orig)))
  expect_identical(dim(pca$get_loadings()), c(4L, 2L))

  # The values of a fresh object on the same data
  expected <- ml_pca()$fit(Y_orig + 0, 2)
  expect_identical(second$V, expected$V)
  expect_identical(second$Z, expected$Z)

  # A fit that is refused leaves the matrix and the results of the earlier one
  expect_error(pca$fit(matrix(rnorm(4), 1, 4), 1))
  expect_identical(pca$get_loadings(), second$V)
  pca$restore()
  expect_equal(Y, Y_orig, tolerance = 1e-12)
})


# =============================================================================
# Group 17: MLRidge — primal/dual dispatch and coefficient recovery
# =============================================================================

test_that("MLRidge solve returns correct length (tall: n > p)", {
  set.seed(10)
  X <- matrix(rnorm(40 * 5), 40, 5)
  y <- rnorm(40)
  beta <- ml_ridge()$solve(X, y, lambda = 0.1)
  expect_equal(length(beta), 5L)
})

test_that("MLRidge solve returns correct length (wide: n < p)", {
  set.seed(11)
  X <- matrix(rnorm(10 * 20), 10, 20)
  y <- rnorm(10)
  beta <- ml_ridge()$solve(X, y, lambda = 1.0)
  expect_equal(length(beta), 20L)
})

test_that("MLRidge satisfies KKT condition (normal equations)", {
  # KKT: (X'X + lambda I) beta == X' y
  set.seed(12)
  n <- 20; p <- 5
  X <- matrix(sin(outer(seq_len(n), seq_len(p))), n, p)
  y <- X %*% c(1, -2, 0, 0.5, -1) + rnorm(n, sd = 0.01)
  lam <- 0.5
  beta <- ml_ridge()$solve(X, y, lambda = lam)
  lhs <- t(X) %*% X %*% beta + lam * beta
  rhs <- t(X) %*% y
  expect_equal(as.numeric(lhs), as.numeric(rhs), tolerance = 1e-8)
})

test_that("MLRidge dual path satisfies KKT (n < p)", {
  set.seed(13)
  n <- 8; p <- 15
  X   <- matrix(cos(outer(seq_len(n), seq_len(p))), n, p)
  y   <- rnorm(n)
  lam <- 1.0
  beta <- ml_ridge()$solve(X, y, lambda = lam)
  lhs  <- t(X) %*% X %*% beta + lam * beta
  rhs  <- t(X) %*% y
  expect_equal(as.numeric(lhs), as.numeric(rhs), tolerance = 1e-8)
})

test_that("MLRidge shrinks coefficients toward zero as lambda increases", {
  set.seed(14)
  X <- matrix(rnorm(30 * 5), 30, 5)
  y <- X %*% rep(1, 5) + rnorm(30, sd = 0.1)
  beta_small <- ml_ridge()$solve(X, y, lambda = 1e-4)
  beta_large <- ml_ridge()$solve(X, y, lambda = 1e4)
  expect_gt(sqrt(sum(beta_small^2)), sqrt(sum(beta_large^2)))
})

test_that("MLRidge is deterministic", {
  set.seed(99)
  X <- matrix(rnorm(20 * 4), 20, 4)
  y <- rnorm(20)
  b1 <- ml_ridge()$solve(X, y, lambda = 0.1)
  b2 <- ml_ridge()$solve(X, y, lambda = 0.1)
  expect_equal(b1, b2)
})

test_that("MLRidge rejects negative lambda", {
  expect_error(ml_ridge()$solve(matrix(rnorm(20), 5, 4), rnorm(5),
                                        lambda = -1))
})


# =============================================================================
# Group 15: MLElasticNet — coordinate-descent path (enet_gaussian)
# Index convention: lambda grid is DESCENDING (index 1 = largest lambda).
# =============================================================================

test_that("MLElasticNet path: coef is p x n_lambda, converges, dev_ratio rises", {
  set.seed(1)
  n <- 60; p <- 10
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1] * 2 + X[, 3] - X[, 6] + rnorm(n))
  en <- ml_elastic_net()
  en$fit(X, y, alpha = 1.0, n_lambda = 60)
  cf <- en$get_coef()
  lam <- en$get_lambdas()
  expect_equal(nrow(cf), p)
  expect_equal(ncol(cf), length(lam))
  expect_true(all(diff(lam) <= 0), label = "lambda grid descending")
  expect_true(en$get_converged())
  dev <- en$get_dev_ratio()
  expect_true(all(diff(dev) >= -1e-8), label = "dev_ratio non-decreasing")
  # true signal active at the least-regularised end (last column)
  expect_true(any(abs(cf[c(1, 3, 6), ncol(cf)]) > 1e-3))
})

test_that("MLElasticNet predict has shape nrow(X_new) x n_lambda", {
  set.seed(2)
  n <- 40; p <- 6
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1] - X[, 2] + rnorm(n))
  en <- ml_elastic_net()$fit(X, y, alpha = 0.5, n_lambda = 30)
  pr <- en$predict(X[1:5, ])
  expect_equal(nrow(pr), 5L)
  expect_equal(ncol(pr), length(en$get_lambdas()))
})

test_that("MLElasticNet fit_grid matches auto path at the same lambdas", {
  set.seed(3)
  n <- 50; p <- 8
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1] * 1.5 + rnorm(n))
  auto <- ml_elastic_net()$fit(X, y, alpha = 0.5, n_lambda = 40)
  grid <- ml_elastic_net()$fit_grid(X, y, auto$get_lambdas(), alpha = 0.5)
  expect_equal(grid$get_coef(), auto$get_coef(), tolerance = 1e-9)
})

test_that("MLElasticNet ridge limit (alpha=0) leaves all coefficients non-zero", {
  set.seed(4)
  n <- 40; p <- 6
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X %*% rep(1, p) + rnorm(n))
  en <- ml_elastic_net()$fit(X, y, alpha = 0.0, n_lambda = 30)
  last <- en$get_coef()[, ncol(en$get_coef())]
  expect_true(all(abs(last) > 0))
})


# =============================================================================
# Group 16: MLElasticNetCV — K-fold CV lambda selection (enet_cv_ccd)
# Index convention: grid DESCENDING, indices 1-based; index_1se <= index_min.
# =============================================================================

test_that("MLElasticNetCV: cv_1se >= cv_min and index_1se <= index_min (1-based)", {
  set.seed(5)
  n <- 80; p <- 12
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1] * 2 - X[, 4] + rnorm(n))
  cv <- ml_elastic_net_cv()
  cv$fit(X, y, alpha = 0.5, n_folds = 5, n_lambda = 100, seed = 0)
  lam <- cv$get_lambdas()
  expect_true(all(diff(lam) <= 0), label = "lambda grid descending")
  expect_gte(cv$get_cv_1se(), cv$get_cv_min())
  idx_min <- cv$get_index_min()
  idx_1se <- cv$get_index_1se()
  expect_true(idx_min >= 1L && idx_min <= length(lam))
  expect_true(idx_1se >= 1L && idx_1se <= idx_min)
  expect_length(cv$get_cv_mse(), length(lam))
  expect_length(cv$get_cv_sem(), length(lam))
})

test_that("MLElasticNetCV is deterministic under a fixed seed", {
  set.seed(6)
  n <- 60; p <- 8
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1] - X[, 3] + rnorm(n))
  a <- ml_elastic_net_cv()$fit(X, y, alpha = 0.5, n_folds = 5, n_lambda = 50, seed = 9)
  b <- ml_elastic_net_cv()$fit(X, y, alpha = 0.5, n_folds = 5, n_lambda = 50, seed = 9)
  expect_equal(a$get_cv_min(), b$get_cv_min())
  expect_equal(a$get_cv_mse(), b$get_cv_mse())
})

test_that("MLElasticNetCV rejects dimension mismatch and invalid folds", {
  X <- matrix(rnorm(50 * 5), 50, 5)
  expect_error(ml_elastic_net_cv()$fit(X, rnorm(49)))
  expect_error(ml_elastic_net_cv()$fit(X, rnorm(50), n_folds = 1))
})


# =============================================================================
# Memory-mapped inputs (zero-copy dispatch on mmap_matrix handles)
# =============================================================================

test_that("MLZScoreScaler operates zero-copy on an mmap_matrix handle", {
  set.seed(31)
  n <- 40; p <- 6
  X <- matrix(rnorm(n * p, mean = 3, sd = 2), n, p)
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mm <- mem_matrix_from(X, f)

  sc <- ml_zscore_scaler()
  sc$fit(mm)
  sc$transform_inplace(mm)

  # Must match the in-memory path bit-for-bit (same Eigen code path).
  X_mem <- X + 0
  sc_mem <- ml_zscore_scaler()
  sc_mem$fit(X_mem)
  sc_mem$transform_inplace(X_mem)
  expect_identical(as.matrix(mm), X_mem)

  # Inverse round-trip restores the file contents.
  sc$inverse_transform_inplace(mm)
  expect_equal(as.matrix(mm), X, tolerance = 1e-12)
})

test_that("MLLpNormScaler fit_transform_inplace works on an mmap_matrix handle", {
  set.seed(32)
  n <- 40; p <- 6
  X <- matrix(rnorm(n * p), n, p)
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mm <- mem_matrix_from(X, f)

  l2 <- ml_lp_norm_scaler(norm_type = "L2", center = TRUE)
  l2$fit_transform_inplace(mm)
  expect_equal(max(abs(sqrt(colSums(as.matrix(mm)^2)) - 1)), 0, tolerance = 1e-12)

  l2$inverse_transform_inplace(mm)
  expect_equal(as.matrix(mm), X, tolerance = 1e-12)
})

test_that("scaler fit() reads a read-only mmap_matrix; the in-place transforms need read-write", {
  set.seed(33)
  X <- matrix(rnorm(20 * 4), 20, 4)
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mem_matrix_from(X, f)
  ro <- mem_matrix(f, rows = 20, cols = 4, mode = "READ_ONLY")

  # fit() only reads: it binds a const map, so a "READ_ONLY"
  # handle is accepted and the statistics equal the in-memory fit exactly.
  sc <- ml_zscore_scaler()
  expect_no_error(sc$fit(ro))
  sc_mem <- ml_zscore_scaler(); sc_mem$fit(X)
  expect_identical(sc$get_centers(), sc_mem$get_centers())
  expect_identical(sc$get_scales(), sc_mem$get_scales())
  # The in-place transforms write the file and still need a "READ_WRITE" handle.
  expect_error(sc$transform_inplace(ro), "READ_ONLY")
})

test_that("MLRidgeCV fits zero-copy from a read-only mmap_matrix handle", {
  set.seed(34)
  n <- 60; p <- 10
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1] * 2 + rnorm(n))
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mem_matrix_from(X, f)
  ro <- mem_matrix(f, rows = n, cols = p, mode = "READ_ONLY")

  cv_mm <- ml_ridge_cv()
  cv_mm$fit(ro, y, n_folds = 5, n_lambda = 20, seed = 7)
  cv_mem <- ml_ridge_cv()
  cv_mem$fit(X, y, n_folds = 5, n_lambda = 20, seed = 7)

  expect_equal(cv_mm$get_cv_min(), cv_mem$get_cv_min())
  expect_equal(cv_mm$get_cv_mse(), cv_mem$get_cv_mse())
  expect_error(ml_ridge_cv()$fit(ro, rnorm(n - 1)))  # dimension mismatch
})


# =============================================================================
# Memory-mapped inputs of the regression / SVD / PCA classes: the mmap path
# calls the same core through an equivalent view, so it must match the
# in-memory path bit-for-bit; the read-only methods accept a "READ_ONLY"
# mapping.
# =============================================================================

local({
  set.seed(33)
  n <- 50; p <- 12
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 2 - X[, 4] + rnorm(n)
  f <- tempfile(fileext = ".bin")
  invisible(mem_matrix_from(X, f))                 # the file, written once
  ro <- mem_matrix(f, n, p, mode = "READ_ONLY")     # read-only handle
  on.exit(unlink(f), add = TRUE)

  test_that("MLRidgeCV on a read-only mmap_matrix equals the in-memory fit", {
    a <- ml_ridge_cv(); a$fit(X, y, n_folds = 5, n_lambda = 30, seed = 1)
    b <- ml_ridge_cv(); b$fit(ro, y, n_folds = 5, n_lambda = 30, seed = 1)
    expect_identical(b$get_cv_mse(), a$get_cv_mse())
    expect_identical(b$get_cv_1se(), a$get_cv_1se())
  })

  test_that("MLElasticNet fit / fit_grid / predict on a read-only mmap_matrix equal the in-memory path", {
    a <- ml_elastic_net(); a$fit(X, y, alpha = 0.6, n_lambda = 25)
    b <- ml_elastic_net(); b$fit(ro, y, alpha = 0.6, n_lambda = 25)
    expect_identical(b$get_coef(), a$get_coef())
    expect_identical(b$predict(ro), a$predict(X))
    g <- a$get_lambdas()[3:8]
    a2 <- ml_elastic_net(); a2$fit_grid(X, y, g, alpha = 0.6)
    b2 <- ml_elastic_net(); b2$fit_grid(ro, y, g, alpha = 0.6)
    expect_identical(b2$get_coef(), a2$get_coef())
  })

  test_that("MLElasticNetCV on a read-only mmap_matrix equals the in-memory fit", {
    a <- ml_elastic_net_cv(); a$fit(X, y, alpha = 0.5, n_folds = 5, n_lambda = 25, seed = 2)
    b <- ml_elastic_net_cv(); b$fit(ro, y, alpha = 0.5, n_folds = 5, n_lambda = 25, seed = 2)
    expect_identical(b$get_cv_mse(), a$get_cv_mse())
    expect_identical(b$get_index_min(), a$get_index_min())
  })

  test_that("MLSVD and MLRidge on a read-only mmap_matrix equal the in-memory path", {
    expect_identical(ml_svd()$compute(ro, M = 3), ml_svd()$compute(X, M = 3))
    expect_identical(ml_ridge()$solve(ro, y, lambda = 0.5),
                     ml_ridge()$solve(X, y, lambda = 0.5))
  })

  test_that("MLPCA on a read-write mmap_matrix centers the file in place and restores it", {
    rw <- mem_matrix(f, n, p, mode = "READ_WRITE")
    X0 <- as.matrix(rw)
    Xm <- X0 + 0
    a <- ml_pca(); a$fit(Xm, M = 3)
    b <- ml_pca()
    b$fit(rw, M = 3)
    expect_identical(as.matrix(rw), Xm)              # the same in-place preprocessing
    expect_identical(b$get_loadings(), a$get_loadings())
    expect_identical(b$get_explained_variance(), a$get_explained_variance())
    expect_identical(b$transform(ro), a$transform(ro))
    a$restore(); b$restore()
    expect_equal(as.matrix(rw), X0, tolerance = 1e-12)
    expect_equal(Xm, X0, tolerance = 1e-12)
  })

  test_that("MLPCA fits a read-only mmap_matrix without a write, with center and normalize off", {
    before <- readBin(f, "raw", file.size(f))
    X0 <- as.matrix(ro)
    pca <- ml_pca(center = FALSE, normalize = FALSE)
    res <- pca$fit(ro, M = 3)
    expected <- ml_pca(center = FALSE, normalize = FALSE)$fit(X0 + 0, M = 3)
    expect_identical(res$V, expected$V)
    expect_identical(res$explained_variance, expected$explained_variance)
    expect_identical(pca$get_means(), rep(0, p))
    expect_identical(pca$get_norms(), rep(1, p))
    expect_identical(pca$restore(), pca)             # nothing to undo
    # The preprocessing would write the file, so both settings have to be off
    for (settings in list(list(), list(normalize = FALSE), list(center = FALSE))) {
      expect_error(do.call(ml_pca, settings)$fit(ro, M = 3),
                   "a read-only X requires center and normalize off", fixed = TRUE)
    }
    rm(pca)
    invisible(gc())
    expect_identical(readBin(f, "raw", file.size(f)), before)
  })

  test_that("an integer matrix is coerced once and the R matrix is not read twice", {
    Xi <- matrix(1:(n * p), n, p)
    expect_no_error(ml_ridge()$solve(Xi, y, lambda = 1))
    expect_no_error(ml_svd()$compute(Xi, M = 2))
  })
})


# =============================================================================
# low_memory engine: the raw-X coordinate descent agrees with the copying
# engine to rounding and reads a read-only mmap_matrix in place.
# =============================================================================

test_that("MLElasticNet(low_memory = TRUE) agrees with the copying engine", {
  set.seed(81)
  n <- 80; p <- 30
  X <- matrix(rnorm(n * p), n, p); X[, 4] <- X[, 4] + 500   # a large-mean column
  y <- X[, 1] * 2 - X[, 4] * 0.01 + rnorm(n)
  a <- ml_elastic_net(); a$fit(X, y, alpha = 0.7, n_lambda = 30, tol = 1e-9)
  b <- ml_elastic_net(low_memory = TRUE); b$fit(X, y, alpha = 0.7, n_lambda = 30, tol = 1e-9)
  expect_equal(b$get_lambdas(), a$get_lambdas(), tolerance = 1e-12)
  expect_equal(b$get_coef(), a$get_coef(), tolerance = 1e-7)
  expect_equal(b$get_intercepts(), a$get_intercepts(), tolerance = 1e-7)
  expect_equal(b$predict(X[1:5, ]), a$predict(X[1:5, ]), tolerance = 1e-7)

  f <- tempfile(fileext = ".bin"); on.exit(unlink(f), add = TRUE)
  invisible(mem_matrix_from(X, f))
  ro <- mem_matrix(f, n, p, mode = "READ_ONLY")
  c <- ml_elastic_net(low_memory = TRUE); c$fit(ro, y, alpha = 0.7, n_lambda = 30, tol = 1e-9)
  expect_identical(c$get_coef(), b$get_coef())   # the same engine on the same numbers
})

test_that("MLElasticNetCV(low_memory = TRUE) agrees with the copying engine", {
  set.seed(82)
  n <- 80; p <- 30
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 2] * 2 + rnorm(n)
  a <- ml_elastic_net_cv(); a$fit(X, y, alpha = 0.5, n_folds = 5, n_lambda = 30, seed = 3, tol = 1e-9)
  b <- ml_elastic_net_cv(low_memory = TRUE); b$fit(X, y, alpha = 0.5, n_folds = 5, n_lambda = 30, seed = 3, tol = 1e-9)
  expect_equal(b$get_cv_mse(), a$get_cv_mse(), tolerance = 1e-7)
  expect_identical(b$get_index_min(), a$get_index_min())
  expect_identical(b$get_index_1se(), a$get_index_1se())
})

test_that("MLRidgeCV(low_memory = TRUE) agrees with the SVD route and reads a read-only mmap", {
  set.seed(84)
  n <- 60; p <- 300
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 2 + rnorm(n)
  a <- ml_ridge_cv(); a$fit(X, y, n_folds = 5, n_lambda = 40, seed = 4)
  b <- ml_ridge_cv(low_memory = TRUE); b$fit(X, y, n_folds = 5, n_lambda = 40, seed = 4)
  expect_equal(b$get_lambdas(), a$get_lambdas(), tolerance = 1e-14)
  expect_equal(b$get_cv_mse(), a$get_cv_mse(), tolerance = 1e-7)
  expect_identical(b$get_index_min(), a$get_index_min())
  f <- tempfile(fileext = ".bin"); on.exit(unlink(f), add = TRUE)
  invisible(mem_matrix_from(X, f))
  ro <- mem_matrix(f, n, p, mode = "READ_ONLY")
  c <- ml_ridge_cv(low_memory = TRUE); c$fit(ro, y, n_folds = 5, n_lambda = 40, seed = 4)
  expect_identical(c$get_cv_mse(), b$get_cv_mse())
})

test_that("MLSVD thresholds select the randomized (no-copy) path and give a valid decomposition", {
  set.seed(85)
  n <- 120; p <- 80
  # A decaying spectrum (rank-4 signal above noise): the regime the randomized
  # route is built for. On a flat Gaussian spectrum it is only approximate.
  X <- matrix(rnorm(n * 4), n, 4) %*% diag(c(40, 30, 20, 10)) %*% matrix(rnorm(4 * p), 4, p) +
       0.1 * matrix(rnorm(n * p), n, p)
  direct <- ml_svd()$compute(X, M = 4)
  rnd    <- ml_svd(min_dim_thresh = 16, block_size = 32)$compute(X, M = 4)
  expect_equal(dim(rnd$U), c(n, 4)); expect_equal(dim(rnd$V), c(p, 4))
  expect_equal(crossprod(rnd$U), diag(4), tolerance = 1e-10)
  expect_equal(crossprod(rnd$V), diag(4), tolerance = 1e-10)
  expect_equal(rnd$S, direct$S, tolerance = 1e-4)   # the randomized route's accuracy
})

test_that("MLElasticNet$get_num_nonconverged() and the thread controls are exposed", {
  set.seed(86)
  X <- matrix(rnorm(60 * 8), 60, 8); y <- X[, 1] + rnorm(60)
  en <- ml_elastic_net(); en$fit(X, y, n_lambda = 10)
  expect_identical(en$get_num_nonconverged(), 0L)
  expect_true(en$get_converged())
  # The library's default budget starts at 1; the setter returns the previous budget
  expect_true(trex_get_max_threads() >= 1)
  expect_identical(trex_get_num_threads(), 1L)
  expect_identical(trex_set_num_threads(2), 1L)
  expect_identical(trex_get_num_threads(), 2L)
  expect_identical(trex_set_num_threads(1), 2L)
  expect_identical(trex_get_num_threads(), 1L)
  expect_error(trex_set_num_threads(0))
  # n_threads of the kernels: NULL is the default budget, a budget changes no result
  expect_error(ml_zscore_scaler(n_threads = 0))
  sc1 <- ml_zscore_scaler(); sc1$fit(X)
  sc2 <- ml_zscore_scaler(n_threads = 2); sc2$fit(X)
  expect_equal(sc2$get_scales(), sc1$get_scales())
  expect_error(ml_agglomerative_cluster(X, method = "AVERAGE", n_threads = 0),
               "agglomerative_cluster: n_threads must be >= 1. Got: 0", fixed = TRUE)
  l1 <- ml_agglomerative_cluster(X, method = "AVERAGE")
  l2 <- ml_agglomerative_cluster(X, method = "AVERAGE", n_threads = 2)
  expect_equal(l2, l1)
  d1 <- trex_normalize_design(X, y)
  d2 <- trex_normalize_design(X, y, n_threads = 2)
  expect_equal(d2$X, d1$X)
  expect_equal(ml_ridge()$solve(X, y, lambda = 0.5, n_threads = 2),
               ml_ridge()$solve(X, y, lambda = 0.5))
  # mem_matrix_from coerces an integer matrix explicitly
  f <- tempfile(fileext = ".bin"); on.exit(unlink(f), add = TRUE)
  mm <- mem_matrix_from(matrix(1:12, 3, 4), f)
  expect_equal(as.matrix(mm), matrix(as.double(1:12), 3, 4))
})


# =======================================================================================
# The methods of C++ and Python that R gained: thread budgets, memory modes, CV flags and
# the scaled copies of the scalers
# =======================================================================================

test_that("every ML class with a thread budget reads and sets it", {
  set.seed(41)
  X <- matrix(rnorm(30 * 4), 30, 4)
  objects <- list(ml_zscore_scaler(n_threads = 2), ml_lp_norm_scaler(n_threads = 2), ml_ridge_cv(n_threads = 2),
                  ml_elastic_net(n_threads = 2), ml_elastic_net_cv(n_threads = 2), ml_svd(n_threads = 2),
                  ml_pca(n_threads = 2))
  for (object in objects) {
    cls <- class(object)[1]
    expect_identical(object$get_num_threads(), 2L, info = cls)
    expect_identical(object$set_num_threads(1), object, info = cls)
    expect_identical(object$get_num_threads(), 1L, info = cls)
    expect_error(object$set_num_threads(0), "n_threads must be >= 1", fixed = TRUE, info = cls)
    expect_error(object$set_num_threads(NULL), "n_threads must be >= 1. Got: NULL", fixed = TRUE, info = cls)
    expect_identical(object$get_num_threads(), 1L, info = cls)
  }
})


test_that("the default thread budget of an ML object is the budget of the library", {
  expect_identical(ml_zscore_scaler()$get_num_threads(), trex_get_num_threads())
  expect_identical(ml_svd()$get_num_threads(), trex_get_num_threads())
})


test_that("a thread budget set on an object changes no result", {
  set.seed(42)
  X <- matrix(rnorm(60 * 6), 60, 6)
  y <- as.numeric(X[, 1] - X[, 3] + rnorm(60))
  one <- ml_ridge_cv()$fit(X, y, n_folds = 5)
  two <- ml_ridge_cv()$set_num_threads(2)$fit(X, y, n_folds = 5)
  expect_equal(two$get_cv_mse(), one$get_cv_mse(), tolerance = 1e-12)

  pca_one <- ml_pca()
  pca_two <- ml_pca()$set_num_threads(2)
  expect_equal(abs(pca_two$fit(X + 0, M = 2)$V), abs(pca_one$fit(X + 0, M = 2)$V), tolerance = 1e-12)
})


test_that("the low-memory mode of the three regressions reads and sets", {
  set.seed(43)
  X <- matrix(rnorm(60 * 6), 60, 6)
  y <- as.numeric(X[, 2] + rnorm(60))
  for (make in list(ml_ridge_cv, ml_elastic_net, ml_elastic_net_cv)) {
    object <- make()
    expect_false(object$is_low_memory())
    expect_identical(object$set_low_memory(TRUE), object)
    expect_true(object$is_low_memory())
    expect_true(make(low_memory = TRUE)$is_low_memory())
    expect_error(object$set_low_memory(NA))
    expect_error(object$set_low_memory("yes"))
  }

  # A mode set after the construction gives the fit of that mode
  set_later <- ml_ridge_cv()$set_low_memory(TRUE)$fit(X, y, n_folds = 5)
  constructed <- ml_ridge_cv(low_memory = TRUE)$fit(X, y, n_folds = 5)
  expect_identical(set_later$get_cv_mse(), constructed$get_cv_mse())
})


test_that("the elastic-net CV tells a truncated grid and a pick at its edge", {
  set.seed(44)
  X <- matrix(rnorm(80 * 6), 80, 6)
  y <- as.numeric(X[, 1] * 3 + rnorm(80, sd = 0.1))
  cv <- ml_elastic_net_cv()$fit(X, y, alpha = 1, n_folds = 5)
  expect_type(cv$is_grid_truncated(), "logical")
  expect_type(cv$is_selection_at_grid_edge(), "logical")
  expect_identical(cv$is_grid_truncated(), length(cv$get_lambdas()) < 100L)
  edge <- cv$get_index_min() %in% c(1L, length(cv$get_lambdas())) ||
    cv$get_index_1se() %in% c(1L, length(cv$get_lambdas()))
  expect_identical(cv$is_selection_at_grid_edge(), edge)
})


test_that("the scalers return scaled copies and leave their input unchanged", {
  set.seed(45)
  X <- matrix(rnorm(40 * 5, mean = 3, sd = 2), 40, 5)
  X0 <- X + 0
  for (make in list(ml_zscore_scaler, function() ml_lp_norm_scaler(norm_type = "L1"))) {
    fitted <- make()
    scaled <- fitted$fit_transform(X)
    expect_identical(X, X0)

    reference <- X + 0
    make()$fit_transform_inplace(reference)
    expect_identical(scaled, reference)

    expect_equal(fitted$transform(X), scaled, tolerance = 1e-14)
    expect_identical(X, X0)
    back <- fitted$inverse_transform(scaled)
    expect_equal(back, X0, tolerance = 1e-12)
    expect_identical(fitted$transform(X), fitted$transform(X0))
  }
})


test_that("the scaled copy of a memory-mapped matrix is in memory, and the file stays", {
  set.seed(46)
  X <- matrix(rnorm(30 * 4), 30, 4)
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mm <- mem_matrix_from(X, f)
  scaler <- ml_zscore_scaler()
  scaled <- scaler$fit_transform(mm)
  expect_true(is.matrix(scaled))
  expect_false(is_mem_matrix(scaled))
  expect_identical(scaled, ml_zscore_scaler()$fit_transform(X))
  expect_identical(as.matrix(mm), X)
  rm(scaler)
  mem_close(mm)
})


test_that("an integer matrix is scaled as doubles, and the input stays an integer matrix", {
  X <- matrix(1:20, 5, 4)
  scaled <- ml_zscore_scaler()$fit_transform(X)
  expect_type(scaled, "double")
  expect_identical(X, matrix(1:20, 5, 4))
  expect_identical(scaled, ml_zscore_scaler()$fit_transform(X + 0))
})


test_that("the seed of a cross-validation is a whole number from 0 to 4294967295", {
  set.seed(42)
  X <- matrix(rnorm(60 * 8), 60, 8)
  y <- as.numeric(X %*% rnorm(8) + rnorm(60))
  text <- "fit(): seed must be a whole number from 0 to 4294967295. Got: "
  expect_error(ml_ridge_cv()$fit(X, y, n_folds = 5L, seed = -1), paste0(text, "-1"), fixed = TRUE)
  expect_error(ml_ridge_cv()$fit(X, y, n_folds = 5L, seed = NA), paste0(text, "NA"), fixed = TRUE)
  expect_error(ml_elastic_net_cv()$fit(X, y, alpha = 0.5, n_folds = 5, n_lambda = 20, seed = -1),
               paste0(text, "-1"), fixed = TRUE)
  expect_error(ml_elastic_net_cv()$fit(X, y, alpha = 0.5, n_folds = 5, n_lambda = 20, seed = 2^32),
               paste0(text, "4294967296"), fixed = TRUE)
  # A seed above the integers of R is a seed of the library
  a <- ml_ridge_cv()$fit(X, y, n_folds = 5L, seed = 3e9)
  b <- ml_ridge_cv()$fit(X, y, n_folds = 5L, seed = 3e9)
  expect_identical(a$get_cv_mse(), b$get_cv_mse())
})


test_that("a getter of a fitted quantity stops before fit() and names itself", {
  cv <- ml_ridge_cv()
  for (getter in c("get_lambdas", "get_cv_mse", "get_cv_sem", "get_cv_min", "get_cv_1se", "get_index_min",
                   "get_index_1se", "is_selection_at_grid_edge")) {
    expect_error(cv[[getter]](), paste0("RidgeCV: ", getter, "() called before fit()."), fixed = TRUE)
  }
  cv <- ml_elastic_net_cv()
  for (getter in c("get_lambdas", "get_cv_mse", "get_cv_sem", "get_cv_min", "get_cv_1se", "get_index_min",
                   "get_index_1se", "is_selection_at_grid_edge", "is_grid_truncated")) {
    expect_error(cv[[getter]](), paste0("ElasticNetCV: ", getter, "() called before fit()."), fixed = TRUE)
  }
  expect_error(ml_elastic_net()$get_coef(), "ElasticNet: get_coef() called before fit().", fixed = TRUE)
  # An object that is not fitted still prints
  expect_no_error(capture.output(print(ml_ridge_cv())))
})

test_that("mem_matrix() and mem_create() refuse a negative size with a text of the package", {
  expect_error(mem_matrix(tempfile(fileext = ".bin"), -1, 2),
               "mem_matrix: rows and cols must be >= 0. Got: rows = -1, cols = 2",
               fixed = TRUE)
})


test_that("trex_normalize_design() stops for a design without rows, before the mean of an empty y", {
  expect_error(trex_normalize_design(matrix(numeric(0), 0, 5), numeric(0)),
               "X must have at least one row and one column. Got: 0 x 5", fixed = TRUE)
  expect_error(trex_normalize_design(matrix(numeric(0), 0, 5), numeric(0), scaling_mode = "ZSCORE"),
               "X must have at least one row and one column", fixed = TRUE)
})
