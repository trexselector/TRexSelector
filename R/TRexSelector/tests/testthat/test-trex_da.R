# =======================================================================================
# TRexDASelector - Unit tests
# =======================================================================================


test_that("TRexDASelector instantiation and dimensional validation work", {

  set.seed(42)
  n <- 50
  p <- 20
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  # Valid instantiation
  expect_silent(trex_da_selector(X, y, trex_da_control(verbose = FALSE)))

  # Dimension mismatch
  y_bad <- rnorm(n + 10)
  expect_error(trex_da_selector(X, y_bad, trex_da_control(verbose = FALSE)),
               sprintf("TRexDASelector: y must have one entry per row of X. Got: %d entries and %d rows.", n + 10L, n),
               fixed = TRUE)
})



test_that("TRexDASelector executes correctly with valid data", {

  set.seed(42)
  n <- 50
  p <- 20
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  # Inject some strong signals in the first 3 variables
  y <- X[, 1] * 5 + X[, 2] * -4 + X[, 3] * 3 + rnorm(n)

  # Instantiate TRex selector
  selector <- trex_da_selector(X, y, da_control = trex_da_control(K = 5, verbose = FALSE))

  # Execute variable selection
  selector$select()

  # Assert result structure and logic
  res_indices <- selector$selected_indices
  res_T_stop <- selector$T_stop
  res_num_dummies <- selector$dummy_multiplier_L * ncol(selector$.ptr_X)

  expect_type(res_indices, "integer")

  expect_type(res_T_stop, "integer")
  expect_type(res_num_dummies, "integer")

  # Bounds check on output selected indices (1 <= index <= p)
  expect_true(all(res_indices >= 1 & res_indices <= p))
})



test_that("TRexDASelector supports da_method = 'NN' (nearest-neighbor sweep)", {
  set.seed(42)
  n <- 50
  p <- 20
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 5 + X[, 2] * -4 + X[, 3] * 3 + rnorm(n)

  # NN must be accepted (previously the R glue threw "Unknown DAMethod").
  # hc_grid_length = 0 lets the core auto-select min(20, p).
  selector <- trex_da_selector(
    X, y,
    da_control = trex_da_control(tFDR = 0.2, da_method = "NN", K = 5, verbose = FALSE)
  )
  expect_no_error(selector$select())
  expect_identical(selector$da_method_used, "NN")
  expect_type(selector$selected_indices, "integer")
  expect_true(all(selector$selected_indices >= 1 &
                  selector$selected_indices <= p))
  # NN runs a BT-style rho grid
  expect_gt(length(selector$rho_grid), 0L)
})


test_that("TRexDASelector supports the prior-groups DA path", {
  set.seed(42)
  n <- 60
  p <- 8
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 5 + X[, 2] * -4 + X[, 3] * 3 + rnorm(n)

  # Two-level prior constraints over p = 8 variables. When prior_groups is
  # supplied, da_method is ignored and the core routes through
  # setupDA_PriorGroups(): hierarchical sub-clustering runs within the finest
  # common refinement of the levels (here the size-2 fine groups) and the rho
  # grid is built from the pooled within-group dendrogram heights.
  fine   <- c(1, 1, 2, 2, 3, 3, 4, 4)
  coarse <- c(1, 1, 1, 1, 2, 2, 2, 2)

  selector <- trex_da_selector(
    X, y,
    da_control = trex_da_control(tFDR = 0.2, prior_groups = list(fine, coarse), K = 5, verbose = FALSE)
  )
  expect_no_error(selector$select())
  # The field names the method of the run, not the default of the control
  expect_identical(selector$da_method_used, "PRIOR_GROUPS")
  expect_type(selector$selected_indices, "integer")
  expect_true(all(selector$selected_indices >= 1 &
                  selector$selected_indices <= p))
  # Data-driven rho grid: hc_grid_length points (default min(20, p) = 8),
  # ascending and terminated by the conservative rho = 1 singleton anchor.
  expect_equal(length(selector$rho_grid), p)
  expect_equal(selector$rho_grid, sort(selector$rho_grid))
  expect_equal(selector$rho_grid[length(selector$rho_grid)], 1.0)
})


test_that("trex_da_control() takes the method PRIOR_GROUPS, which needs prior_groups", {
  expect_identical(trex_da_control(da_method = "prior_groups")$da_method, "PRIOR_GROUPS")
  set.seed(11)
  n <- 60
  p <- 8
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1] * 3 + rnorm(n))
  fine <- c(1, 1, 2, 2, 3, 3, 4, 4)
  run <- function(control) {
    selector <- trex_da_selector(X + 0, y + 0,
                                 da_control = modifyList(control, list(tFDR = 0.2, seed = 3, verbose = FALSE)))
    selector$select()
    selector
  }
  # the name and the default method give the same run, because the selector sets the method itself
  named <- run(trex_da_control(da_method = "PRIOR_GROUPS", prior_groups = list(fine), K = 5))
  default <- run(trex_da_control(prior_groups = list(fine), K = 5))
  expect_identical(named$da_method_used, "PRIOR_GROUPS")
  expect_identical(named$selected_indices, default$selected_indices)
  expect_identical(named$rho_grid, default$rho_grid)
  # without the groups the library refuses the name, as in C++ and Python
  expect_error(run(trex_da_control(da_method = "PRIOR_GROUPS", K = 5)),
               "TRexDASelector: da_method = PRIOR_GROUPS needs prior_groups", fixed = TRUE)
})

test_that("prior_groups rejects negative labels", {
  set.seed(7)
  n <- 60
  p <- 6
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 4 + X[, 2] * -3 + rnorm(n)

  expect_error(
    trex_da_selector(
      X, y,
      da_control = trex_da_control(tFDR = 0.2, prior_groups = list(c(1, 1, 2, 2, -3, 3)), K = 5, verbose = FALSE)
    ),
    "TRexDASelector: the labels of prior_groups must be >= 0. Got: ", fixed = TRUE
  )
})


test_that("prior_groups rejects a level whose length != p", {
  set.seed(42)
  n <- 40
  p <- 6
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  expect_error(
    trex_da_selector(
      X, y,
      da_control = trex_da_control(prior_groups = list(c(1, 1, 2)), verbose = FALSE)  # length 3 != p
    ),
    "TRexDASelector: every level of prior_groups must have one entry per predictor. Got: 3 entries and 6 predictors.",
    fixed = TRUE
  )
})


test_that("TRexDASelector behaves memory safe with memory mapping enabled", {

  set.seed(42)
  n <- 50
  p <- 20
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  # Use use_memory_mapping = TRUE to confirm the sandboxed tempdir() doesn't crash
  selector <- trex_da_selector(X, y, da_control = trex_da_control(K = 3, use_memory_mapping = TRUE, verbose = FALSE))
  selector$select()

  res_indices <- selector$selected_indices
  res_T_stop <- selector$T_stop
  res_num_dummies <- selector$dummy_multiplier_L * ncol(selector$.ptr_X)

  expect_type(res_indices, "integer")


})



test_that("TRexDASelector correctly guards against invalid DA parameters", {

  set.seed(42)
  n <- 50
  p <- 10
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  # Invalid DA threshold parameter bounds (rho_thresh_da must be [0, 1])
  expect_error(
    trex_da_selector(X, y, da_control = trex_da_control(da_method = "EQUI", rho_thresh_da = -0.5, verbose = FALSE)),
    "rho_thresh_da"
  )
  expect_error(
    trex_da_selector(X, y, da_control = trex_da_control(da_method = "EQUI", rho_thresh_da = 1.5, verbose = FALSE)),
    "rho_thresh_da"
  )
  # AR1 takes thresholds in [0, 1): at 1 the window holds no neighbor. EQUI accepts 1
  # (X + 0 is a copy, so the selector that stays alive does not hold X).
  expect_error(
    trex_da_selector(X, y, da_control = trex_da_control(da_method = "AR1", rho_thresh_da = 1, verbose = FALSE)),
    "rho_thresh_da"
  )
  expect_no_error(
    trex_da_selector(X + 0, y, da_control = trex_da_control(da_method = "EQUI", rho_thresh_da = 1, verbose = FALSE))
  )

  # An unknown DA method
  expect_error(
    trex_da_selector(X, y, da_control = trex_da_control(da_method = "UNKNOWN_DA", verbose = FALSE)),
    "da_method must be one of"
  )

  # An unknown linkage
  expect_error(
    trex_da_selector(X, y, da_control = trex_da_control(da_method = "BT", hc_linkage = "UNKNOWN", verbose = FALSE)),
    "hc_linkage must be one of"
  )

  # Ward is not offered: its update needs squared Euclidean distances, and the
  # correlation distance is not Euclidean. The message gives the reason.
  expect_error(
    trex_da_selector(X, y, da_control = trex_da_control(da_method = "BT", hc_linkage = "ward", verbose = FALSE)),
    "TRexDASelector: hc_linkage must be SINGLE, COMPLETE, AVERAGE or WPGMA.", fixed = TRUE
  )

})



test_that("TRexDASelector AR1 uses the magnitude of a supplied cor_coef", {

  set.seed(42)
  n <- 60
  p <- 30
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 5 + X[, 2] * -4 + X[, 3] * 3 + rnorm(n)

  # X + 0 hands every run its own copy of the design
  run <- function(cor_coef) {
    selector <- trex_da_selector(X + 0, y,
                                 da_control = trex_da_control(da_method = "AR1", corr_coef = cor_coef, K = 5, seed = 7,
                                                              verbose = FALSE))
    selector$select()
    selector
  }
  neg <- run(-0.5)
  pos <- run(0.5)

  # The window follows abs(cor_coef), so both runs give the same result
  expect_identical(neg$selected_var, pos$selected_var)
  expect_equal(neg$Phi_prime, pos$Phi_prime)
  expect_equal(neg$Phi_mat, pos$Phi_mat)

  # The field reports the coefficient as supplied
  expect_equal(neg$corr_coef_used, -0.5)
})



test_that("trex_da_control carries bt_selection_mode", {

  set.seed(42)
  n <- 60
  p <- 30
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 5 + X[, 2] * -4 + X[, 3] * 3 + rnorm(n)

  # The default is the feasible-only policy of the core
  expect_identical(trex_da_control()$bt_selection_mode, "FeasibleOnly")
  expect_identical(trex_da_control(bt_selection_mode = "RFaithful")$bt_selection_mode, "RFaithful")
  expect_error(trex_da_control(bt_selection_mode = "Other"), "should be one of")

  # X + 0 hands every run its own copy of the design
  run <- function(da_control) {
    selector <- trex_da_selector(X + 0, y, da_control = modifyList(da_control, list(seed = 7, verbose = FALSE)))
    selector$select()
    selector
  }
  expect_no_warning(default <- run(trex_da_control(K = 5)))
  expect_no_warning(feasible <- run(trex_da_control(K = 5, bt_selection_mode = "FeasibleOnly")))
  expect_identical(default$selected_var, feasible$selected_var)

  # The deprecated mode still runs, and it warns when it reaches the selector
  expect_no_warning(deprecated <- trex_da_control(K = 5, bt_selection_mode = "RFaithful"))
  w <- tryCatch(with_old_names(run(deprecated)), warning = function(w) w)
  expect_s3_class(w, "deprecatedWarning")
  expect_identical(conditionMessage(w),
                   "bt_selection_mode = \"RFaithful\" is deprecated. Use the default \"FeasibleOnly\".")
  expect_warning(faithful <- with_old_names(run(deprecated)), class = "deprecatedWarning")
  expect_length(faithful$selected_var, p)

  # A control built by hand reaches the parser, which names the supported values
  by_hand <- trex_da_control()
  by_hand$bt_selection_mode <- "Other"
  expect_error(trex_da_selector(X + 0, y, da_control = modifyList(by_hand, list(verbose = FALSE))),
               "bt_selection_mode must be one of \"FeasibleOnly\", \"RFaithful\". Got: \"Other\"", fixed = TRUE)
})



test_that("TRexDASelector AR1 deflates every step with the penalty of the last step", {

  # The deflated history is then non-decreasing, so the calibrated occurrences
  # phi_prime never exceed the deflated occurrences of the last step. A penalty
  # per step breaks this in about every second run of this design. The design
  # is tall (p < n / 2 - 1), so no experiment exhausts its path in the T-loop.
  n <- 150
  p <- 60
  rho <- 0.7
  for (seed in 1:6) {
    set.seed(seed)
    X <- matrix(0, n, p)
    X[, 1] <- rnorm(n)
    for (j in 2:p) X[, j] <- rho * X[, j - 1] + sqrt(1 - rho^2) * rnorm(n)
    y <- as.numeric(2 * (X[, 10] + X[, 30] + X[, 50]) + rnorm(n))

    selector <- trex_da_selector(X, y,
                                 da_control = trex_da_control(tFDR = 0.2, da_method = "AR1", K = 10, seed = seed,
                                                              verbose = FALSE))
    selector$select()

    phi_mat <- selector$Phi_mat
    phi_da <- phi_mat[nrow(phi_mat), ]
    expect_true(all(selector$Phi_prime <= phi_da + 1e-12), info = paste("seed", seed))
  }
})



test_that("TRexDASelector replaces a cor_coef outside [-1, 1] by the estimate with a warning", {

  set.seed(42)
  n <- 60
  p <- 30
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 5 + X[, 2] * -4 + X[, 3] * 3 + rnorm(n)

  # X + 0 hands every run its own copy of the design
  run <- function(da_method, cor_coef) {
    selector <- trex_da_selector(X + 0, y,
                                 da_control = trex_da_control(da_method = da_method, corr_coef = cor_coef, K = 5,
                                                              seed = 7, verbose = FALSE))
    warning_text <- warning_texts(selector$select())
    list(cor_coef = selector$corr_coef_used, warning_text = paste(warning_text, collapse = " "))
  }

  for (da_method in c("AR1", "EQUI")) {
    estimated <- run(da_method, -2)
    expect_false(grepl("corr_coef", estimated$warning_text), label = paste(da_method, "sentinel is silent"))

    for (unusable in c(-1.5, 1.5, -2.5)) {
      replaced <- run(da_method, unusable)
      expect_equal(replaced$cor_coef, estimated$cor_coef, label = paste(da_method, unusable, "estimate"))
      expect_match(replaced$warning_text, "corr_coef", label = paste(da_method, unusable, "warning"))
    }

    supplied <- run(da_method, -0.5)
    expect_equal(supplied$cor_coef, -0.5)
    expect_false(grepl("corr_coef", supplied$warning_text))
  }
})



test_that("TRexDASelector handles concurrent execution properly (OpenMP with DA)", {

  set.seed(42)
  n <- 50
  p <- 10
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  # DA creates nested 3D calibrations; multithreaded runs ensure no race conditions
  selector_openmp <- expect_no_error(
    trex_da_selector(X, y,
                     da_control = trex_da_control(da_method = "BT", hc_linkage = "average", K = 5,
                                                  parallel_rnd_experiments = TRUE, max_inner_threads = 2,
                                                  max_outer_threads = 2, verbose = FALSE))
  )

  # Let it resolve the OpenMP execution through evaluateStep overrides
  selector_openmp$select()




  expect_type(selector_openmp$selected_indices, "integer")

  expect_type(selector_openmp$T_stop, "integer")

})


# =======================================================================================
# Unit tests for the R6 class TRexDASelector, focusing on active bindings and getters.
# =======================================================================================

test_that("TRexDASelector active bindings enforce read-only protection", {
  n <- 50
  p <- 10
  set.seed(42)
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  selector <- trex_da_selector(X, y, trex_da_control(verbose = FALSE))

  # Try to assign to DA-specific active bindings (which should fail)
  expect_error(
    selector$rho_thresh <- 0.5,
    "TRexDASelector: rho_thresh is read-only."
  )
  expect_error(
    selector$rho_grid <- c(0.1, 0.2),
    "TRexDASelector: rho_grid is read-only."
  )
  expect_error(
    selector$da_method_used <- 1L,
    "TRexDASelector: da_method_used is read-only."
  )
  expect_error(
    selector$FDP_hat_array_bt <- array(0, dim = c(1, 1, 1)),
    "TRexDASelector: FDP_hat_array_bt is read-only."
  )
  expect_error(
    selector$Phi_array_bt <- array(0, dim = c(1, 1, 1)),
    "TRexDASelector: Phi_array_bt is read-only."
  )
  expect_error(
    selector$R_array_bt <- array(0, dim = c(1, 1, 1)),
    "TRexDASelector: R_array_bt is read-only."
  )
})

test_that("TRexDASelector active bindings return expected data types post-selection", {
  n <- 50
  p <- 10
  set.seed(42)
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  # Using BT with a valid K for multidimensional matrices
  selector <- trex_da_selector(X, y,
                               da_control = trex_da_control(hc_grid_length = 3, K = 3, verbose = FALSE))

  # Execute so matrices get allocated
  selector$select()

  # Check standard primitive types
  expect_type(selector$rho_thresh, "double")
  expect_type(selector$rho_grid, "double")
  expect_type(selector$da_method_used, "character")

  # When da_method="BT", arrays should either be full 3D structures or valid fallback numeric structs
  expect_true(is.array(selector$FDP_hat_array_bt) || is.numeric(selector$FDP_hat_array_bt))
  expect_true(is.array(selector$Phi_array_bt) || is.numeric(selector$Phi_array_bt))
  expect_true(is.array(selector$R_array_bt) || is.numeric(selector$R_array_bt))

  if (is.array(selector$FDP_hat_array_bt)) {
    expect_equal(length(dim(selector$FDP_hat_array_bt)), 3)
  }

  # Ensure the get_matrices() legacy generator matches the active binding state
})


test_that("TRexDASelector selected_var and selected_indices are consistent (1-based)", {
  n <- 50
  p <- 10
  set.seed(42)
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  selector <- trex_da_selector(X, y, da_control = trex_da_control(K = 3, verbose = FALSE))
  selector$select()

  idx <- selector$selected_indices
  sv  <- selector$selected_var

  expect_type(idx, "integer")
  expect_length(sv, p)
  expect_true(all(idx >= 1L & idx <= p))
  expect_equal(sort(idx), which(sv))
})


test_that("TRexDASelector phi_prime is at most 1 with length p", {
  n <- 50
  p <- 10
  set.seed(42)
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  selector <- trex_da_selector(X, y, da_control = trex_da_control(K = 3, verbose = FALSE))
  selector$select()

  phi_p <- selector$Phi_prime
  expect_length(phi_p, p)
  expect_true(all(phi_p <= 1.0))  # capped at 1, may be negative
})


test_that("TRexDASelector phi_mat has T_stop rows and p columns", {
  n <- 50
  p <- 10
  set.seed(42)
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  selector <- trex_da_selector(X, y, da_control = trex_da_control(K = 3, verbose = FALSE))
  selector$select()

  ts <- selector$T_stop
  pm <- selector$Phi_mat
  if (ts > 0L) {
    expect_gte(nrow(pm), 1L)
    expect_equal(ncol(pm), p)
  }
})


test_that("TRexDASelector DA-specific fields have valid bounds after selection", {
  n <- 50
  p <- 10
  set.seed(42)
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  selector <- trex_da_selector(X, y,
                               da_control = trex_da_control(da_method = "BT", K = 3, verbose = FALSE))
  selector$select()

  expect_gte(selector$rho_thresh, 0.0)
  expect_lte(selector$rho_thresh, 1.0)
  expect_gt(length(selector$rho_grid), 0L)
  expect_true(all(selector$rho_grid >= 0.0 & selector$rho_grid <= 1.0))
  expect_identical(selector$da_method_used, "BT")
})


test_that("the result of TRexDASelector holds the two matrices for AR1 and EQUI alone, as in C++", {
  set.seed(42)
  n <- 100
  p <- 40
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 5 + X[, 2] * -4 + X[, 3] * 3 + rnorm(n)
  controls <- list(BT = trex_da_control(da_method = "BT", K = 5), NN = trex_da_control(da_method = "NN", K = 5),
                   PRIOR_GROUPS = trex_da_control(da_method = "PRIOR_GROUPS", K = 5,
                                                  prior_groups = list(rep(seq_len(10L), each = 4L))),
                   AR1 = trex_da_control(da_method = "AR1", K = 5), EQUI = trex_da_control(da_method = "EQUI", K = 5))

  for (method in names(controls)) {
    selector <- trex_da_selector(X + 0, y,
                                 da_control = modifyList(controls[[method]],
                                                         list(tFDR = 0.2, seed = 42, verbose = FALSE)))
    selector$select()
    result <- selector$get_result()
    expect_identical(result$da_method_used, method)
    # the fields of the selector hold the two matrices for every method
    expect_identical(nrow(selector$FDP_hat_mat), selector$T_stop, info = method)
    expect_identical(dim(selector$Phi_mat), c(selector$T_stop, as.integer(p)), info = method)

    if (method %in% c("AR1", "EQUI")) {
      expect_identical(result$FDP_hat_mat, selector$FDP_hat_mat, info = method)
      expect_identical(result$Phi_mat, selector$Phi_mat, info = method)
      next
    }
    # a method with a grid of thresholds: the values are in the arrays, the two matrices are empty
    for (name in c("FDP_hat_mat", "Phi_mat")) {
      expect_type(result[[name]], "double")
      expect_identical(dim(result[[name]]), c(0L, 0L), info = paste(method, name))
    }
    expect_identical(result$FDP_hat_array_bt, selector$FDP_hat_array_bt, info = method)
    expect_identical(result$Phi_array_bt, selector$Phi_array_bt, info = method)
    expect_identical(dim(result$FDP_hat_array_bt)[1:2], dim(selector$FDP_hat_mat), info = method)
    expect_identical(dim(result$Phi_array_bt)[1:2], dim(selector$Phi_mat), info = method)
  }
})


test_that("TRexDASelector reports the reference threshold in the inherited matrices", {
  set.seed(42)
  n <- 100
  p <- 40
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 5 + X[, 2] * -4 + X[, 3] * 3 + rnorm(n)

  for (method in c("BT", "NN")) {
    selector <- trex_da_selector(X, y,
                                 da_control = trex_da_control(tFDR = 0.2, da_method = method, K = 5, seed = 42,
                                                              verbose = FALSE))
    selector$select()

    # Grid of 20 thresholds, reference element 15
    expect_equal(length(selector$rho_grid), 20L)
    expect_identical(selector$FDP_hat_mat, selector$FDP_hat_array_bt[, , 15])
    expect_identical(selector$Phi_mat, selector$Phi_array_bt[, , 15])

    # One row per stopping time, one less for the selection counts
    expect_equal(dim(selector$FDP_hat_array_bt)[1], selector$T_stop)
    expect_equal(dim(selector$R_array_bt)[1], max(selector$T_stop - 1, 1))

    # The selection counts belong to the selected threshold
    if (selector$rho_thresh >= 0) {
      at <- which(selector$rho_grid == selector$rho_thresh)
      same <- vapply(at, function(r) {
        identical(selector$R_mat, matrix(selector$R_array_bt[, , r], nrow = nrow(selector$R_mat)))
      }, logical(1))
      expect_true(any(same))
    }
  }
})


test_that("TRexDASelector AR1 and EQUI report -2 as rho_thresh and no grid", {
  set.seed(42)
  n <- 50
  p <- 20
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 5 + X[, 2] * -4 + X[, 3] * 3 + rnorm(n)

  for (method in c("AR1", "EQUI")) {
    selector <- trex_da_selector(X, y,
                                 da_control = trex_da_control(tFDR = 0.2, da_method = method, K = 5, verbose = FALSE))
    selector$select()
    expect_identical(selector$da_method_used, method)
    expect_identical(selector$rho_thresh, -2)
    expect_length(selector$rho_grid, 0L)
    expect_length(selector$FDP_hat_array_bt, 0L)
  }
})


# =============================================================================
# The exchangeable-tie band: the default leaves the choice to the selector
# =============================================================================

test_that("TRexDASelector runs a greedy solver with the band unless the control sets it", {
  # Ten clusters of four nearly equal columns, the signal in the first three
  set.seed(11)
  n <- 120L
  bases <- matrix(rnorm(n * 10), n, 10)
  X <- bases[, rep(1:10, each = 4)] + 0.1 * matrix(rnorm(n * 40), n, 40)
  y <- drop(3 * rowSums(bases[, 1:3]) + rnorm(n))

  run <- function(da, ...) {
    sel <- if (da) {
      trex_da_selector(X + 0, y,
                       da_control = trex_da_control(tFDR = 0.2, da_method = "BT", K = 50, solver_type = "TOMP",
                                                    max_dummy_multiplier = 2, ..., seed = 5, verbose = FALSE))
    } else {
      trex_selector(X + 0, y,
                    trex_control = trex_control(tFDR = 0.2, K = 50, solver_type = "TOMP", max_dummy_multiplier = 2, ...,
                                                seed = 5, verbose = FALSE))
    }
    sel$select()
    list(selected = sel$selected_indices, phi = sel$Phi_mat)
  }
  # Two runs differ when the T-loops ended at different steps or an occurrence differs
  differ <- function(a, b) !identical(dim(a$phi), dim(b$phi)) || any(a$phi != b$phi)

  expect_equal(trex_control()$exch_tie_alpha, -1)

  # T-Rex+DA: the default is the run with 0.25, and 0 gives another run
  da_default <- run(TRUE)
  da_width <- run(TRUE, exch_tie_alpha = 0.25)
  da_off <- run(TRUE, exch_tie_alpha = 0)
  expect_identical(da_default$selected, da_width$selected)
  expect_false(differ(da_default, da_width))
  expect_true(differ(da_default, da_off))

  # The plain selector: the default is the run without the band
  plain_default <- run(FALSE)
  plain_off <- run(FALSE, exch_tie_alpha = 0)
  plain_width <- run(FALSE, exch_tie_alpha = 0.25)
  expect_identical(plain_default$selected, plain_off$selected)
  expect_false(differ(plain_default, plain_off))
  expect_true(differ(plain_default, plain_width))
})
