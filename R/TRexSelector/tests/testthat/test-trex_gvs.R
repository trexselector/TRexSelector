# =======================================================================================
# TRexGVSSelector - Unit tests
# =======================================================================================

test_that("TRexGVSSelector instantiation and dimensional validation work", {

  set.seed(42)
  n <- 50
  p <- 20
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  # 1. Valid instantiation
  expect_silent(trex_gvs_selector(X, y, gvs_control = trex_gvs_control(gvs_type = "EN", verbose = FALSE)))

  # 2. Dimension mismatch (y length != X rows)
  y_bad <- rnorm(n + 10)
  expect_error(
    trex_gvs_selector(X, y_bad, gvs_control = trex_gvs_control(gvs_type = "EN", verbose = FALSE)),
    sprintf("TRexGVSSelector: y must have one entry per row of X. Got: %d entries and %d rows.", n + 10L, n),
    fixed = TRUE
  )

  # 3. Degenerate feature matrix dimensions (n=0 or p=0)
  X_empty <- matrix(numeric(0), nrow = 0, ncol = p)
  y_empty <- numeric(0)
  expect_error(
    trex_gvs_selector(X_empty, y_empty, gvs_control = trex_gvs_control(gvs_type = "EN", verbose = FALSE)),
    sprintf("TRexGVSSelector: X must have at least one row and one column. Got: 0 x %d", p), fixed = TRUE
  )

  # 4. Non-finite values in the response vector (NaN or Inf)
  y_na <- y
  y_na[1] <- NA
  expect_error(
    trex_gvs_selector(X, y_na, gvs_control = trex_gvs_control(gvs_type = "EN", verbose = FALSE)),
    "TRexGVSSelector: y[1] is not finite (NaN or Inf).", fixed = TRUE
  )

})



test_that("TRexGVSSelector executes correctly with valid data", {
  set.seed(42)
  n <- 50
  p <- 20
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  # Inject some strong signals in the first 3 variables
  y <- X[, 1] * 5 + X[, 2] * -4 + X[, 3] * 3 + rnorm(n)

  # Instantiate TRex selector
  selector <- trex_gvs_selector(X, y,
                                gvs_control = trex_gvs_control(gvs_type = "IEN", solver_type = "TIENET", K = 5,
                                                               verbose = FALSE))

  # Execute variable selection
  selector$select()

  # Assert result structure and logic
  res_indices <- selector$selected_indices
  res_T_stop <- selector$T_stop

  expect_type(res_indices, "integer")

  expect_type(res_T_stop, "integer")

  # Bounds check on output selected indices (1 <= index <= p)
  expect_true(all(res_indices >= 1 & res_indices <= p))
})



test_that("TRexGVSSelector handles concurrent execution properly (OpenMP)", {

  set.seed(42)
  n <- 50
  p <- 10
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  # Ensure the object can be created and bound appropriately with concurrency settings
  selector_openmp <- expect_no_error(
    trex_gvs_selector(X, y,
                      gvs_control = trex_gvs_control(gvs_type = "IEN", solver_type = "TIENET", K = 5,
                                                     parallel_rnd_experiments = TRUE, max_inner_threads = 2,
                                                     max_outer_threads = 2, verbose = FALSE))
  )

  # Run the algorithm targeting out threaded branches; fall back if openMP is disabled
  select_with_pick_check(selector_openmp)

  res_openmp_indices <- selector_openmp$selected_indices
  res_openmp_T_stop <- selector_openmp$T_stop


  expect_type(res_openmp_indices, "integer")

  expect_type(res_openmp_T_stop, "integer")
})



test_that("TRexGVSSelector correctly guards against invalid parameters", {
  set.seed(42)
  n <- 50
  p <- 10
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  # Unsupported L-Loop Strategy
  expect_error(
    trex_gvs_selector(X, y, gvs_control = trex_gvs_control(gvs_type = "EN",
                                                           lloop_strategy = "PERMUTATION", verbose = FALSE)),
    "TRexGVSSelector: lloop_strategy must be STANDARD, HCONCAT, SKIPL or SEEDED.", fixed = TRUE
  )

  # Invalid Hierarchical Control Parameters
  expect_error(
    trex_gvs_selector(X, y, gvs_control = trex_gvs_control(gvs_type = "EN", corr_max = -0.1, verbose = FALSE)),
    "corr_max"
  )
  expect_error(
    trex_gvs_selector(X, y, gvs_control = trex_gvs_control(gvs_type = "EN", corr_max = 1.1, verbose = FALSE)),
    "corr_max"
  )

  # An unknown linkage
  expect_error(
    trex_gvs_selector(X, y,
                      gvs_control = trex_gvs_control(gvs_type = "EN", hc_linkage = "UNKNOWN_LINKAGE", verbose = FALSE)),
    "hc_linkage must be one of"
  )

  # Negative lambda2 is the auto-determination sentinel (not an error)
  expect_no_error(
    trex_gvs_selector(X, y, gvs_control = trex_gvs_control(gvs_type = "EN", lambda2 = -1.0, verbose = FALSE))
  )
})


test_that("TRexGVSSelector refuses a solver that does not fit the track", {
  set.seed(42)
  n <- 50
  p <- 10
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)
  X0 <- X + 0
  new_gvs <- function(...) {
    trex_gvs_selector(X, y, gvs_control = trex_gvs_control(..., verbose = FALSE))
  }
  # solver_type names the solver of both tracks, and its default follows the track
  expect_identical(trex_gvs_control()$solver_type, "TENET")
  expect_identical(trex_gvs_control(gvs_type = "IEN")$solver_type, "TIENET")
  expect_identical(trex_gvs_control(gvs_type = "IEN", solver_type = "TENET")$solver_type, "TIENET")

  # EN: TENET or TENET_AUG. Every other solver is an error
  for (solver in c("TLARS", "TLASSO", "TOMP", "TIENET", "TIENET_AUG")) {
    expect_error(new_gvs(gvs_type = "EN", solver_type = solver),
                 "solver_type must be \"TENET\" or \"TENET_AUG\" for gvs_type = \"EN\". Got: \"",
                 fixed = TRUE, info = solver)
    expect_error(new_gvs(gvs_type = "EN", solver_type = solver), solver, fixed = TRUE, info = solver)
  }

  # IEN: TIENET or TIENET_AUG. An explicit EN solver other than the default is an error
  for (solver in c("TLARS", "TOMP", "TENET_AUG")) {
    expect_error(new_gvs(gvs_type = "IEN", solver_type = solver),
                 "solver_type must be \"TIENET\" or \"TIENET_AUG\" for gvs_type = \"IEN\"", fixed = TRUE, info = solver)
  }

  # The power rule checks its control the same way
  expect_error(trex_gvs_lambda2_power_rule(X, y,
                                           gvs_control = trex_gvs_control(solver_type = "TLARS", seed = 0,
                                                                          verbose = FALSE),
                                           trex_lambda2_power_rule_control(grid = c(0, 1))),
               "solver_type must be \"TENET\" or \"TENET_AUG\" for gvs_type = \"EN\"", fixed = TRUE)
  expect_error(trex_gvs_lambda2_power_rule(X, y,
                                           gvs_control = trex_gvs_control(gvs_type = "IEN", solver_type = "TENET_AUG",
                                                                          seed = 0, verbose = FALSE),
                                           trex_lambda2_power_rule_control(grid = c(0, 1))),
               "solver_type must be \"TIENET\" or \"TIENET_AUG\" for gvs_type = \"IEN\"", fixed = TRUE)

  # No selector was built, so the design is untouched
  expect_identical(X, X0)

  # What fits the track is taken without a warning
  fits <- list(list(gvs_type = "EN"), list(gvs_type = "EN", solver_type = "TENET"),
               list(gvs_type = "EN", solver_type = "TENET_AUG"), list(gvs_type = "IEN"),
               list(gvs_type = "IEN", solver_type = "TIENET"), list(gvs_type = "IEN", solver_type = "TIENET_AUG"))
  for (case in fits) {
    expect_no_warning(do.call(new_gvs, case)$restore())
  }
  expect_equal(X, X0, tolerance = 1e-12)
})


test_that("a warning of the library obeys options(warn = 2), and the design comes back intact", {
  set.seed(43)
  X <- matrix(rnorm(50 * 10), 50, 10)
  X0 <- X + 0
  y <- rnorm(50)
  old <- options(warn = 2)
  on.exit(options(old), add = TRUE)
  expect_error(trex_gvs_selector(X, y, gvs_control = trex_gvs_control(gvs_type = "EN", lambda2 = 0, verbose = FALSE)),
               "lambda2 = 0 is the degenerate no-ridge case", fixed = TRUE)
  options(old)
  # The selector that the error left gave X back at once, not at the next garbage collection, and released it
  expect_equal(X, X0, tolerance = 1e-12)
  expect_no_error(trex_gvs_selector(X, y, gvs_control = trex_gvs_control(gvs_type = "EN", lambda2 = 1,
                                                                        verbose = FALSE)))
})


test_that("TRexGVSSelector warns when lambda2 == 0 (degenerate no-ridge)", {
  set.seed(42)
  n <- 50
  p <- 10
  y <- rnorm(n)
  # Each live selector needs its own X buffer (shared-buffer claim guard).
  fresh <- function() matrix(rnorm(n * p), n, p)

  printed <- capture.output(
    texts <- warning_texts(trex_gvs_selector(fresh(), y,
                                             gvs_control = trex_gvs_control(gvs_type = "EN", lambda2 = 0,
                                                                            verbose = FALSE))),
    type = "message")
  # one R warning, the text of the library, and no line on stderr
  expect_length(texts, 1L)
  expect_match(texts, "TRexGVSSelector: lambda2 = 0 is the degenerate no-ridge case", fixed = TRUE)
  expect_length(printed, 0L)
  # Auto (-1) and fixed positive must not warn
  expect_no_warning(
    trex_gvs_selector(fresh(), y,
                      gvs_control = trex_gvs_control(gvs_type = "EN", lambda2 = -1, verbose = FALSE))
  )
  expect_no_warning(
    trex_gvs_selector(fresh(), y,
                      gvs_control = trex_gvs_control(gvs_type = "EN", lambda2 = 0.05, verbose = FALSE))
  )
})



test_that("TRexGVSSelector handles manual grouping vectors correctly", {
  set.seed(42)
  n <- 50
  p <- 10
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  # Wrong length for groups
  expect_error(
    trex_gvs_selector(X, y, gvs_control = trex_gvs_control(gvs_type = "EN", prior_groups = c(1, 2), verbose = FALSE)),
    "prior_groups must have one entry per predictor. Got: 2 entries and 10 predictors.", fixed = TRUE
  )

  # The control checks the numbering with the words of the R argument:
  # a gap (1 and 3, no 2), a start at 0, a fraction and a missing value
  numbering <- "groups must number the groups 1 to M without gaps"
  expect_error(trex_gvs_control(prior_groups = rep(c(1, 3), length.out = p)), numbering, fixed = TRUE)
  expect_error(trex_gvs_control(prior_groups = rep(c(0, 1), length.out = p)), numbering, fixed = TRUE)
  expect_error(trex_gvs_control(prior_groups = rep(c(1, 1.5), length.out = p)), numbering, fixed = TRUE)
  expect_error(trex_gvs_control(prior_groups = c(1, NA, 2)), numbering, fixed = TRUE)
  expect_error(trex_gvs_control(prior_groups = "a"), numbering, fixed = TRUE)

  # A list changed by hand behind the control function is checked by the selector and by the power rule,
  # in the same words. Its numbers would reach the library minus 1, whose text counts from 0.
  by_hand <- "prior_groups must number the groups 1 to M without gaps"
  for (bad in list(rep(c(1, 3), length.out = p), rep(c(0, 1), length.out = p))) {
    changed <- trex_gvs_control(K = 4, lambda2 = 1, verbose = FALSE)
    changed$prior_groups <- bad
    expect_error(trex_gvs_selector(X + 0, y, changed), by_hand, fixed = TRUE)
    expect_error(trex_gvs_lambda2_power_rule(X + 0, y, modifyList(changed, list(seed = 0)),
                                             trex_lambda2_power_rule_control(grid = c(0, 1))),
                 by_hand, fixed = TRUE)
  }

  # Valid numberings pass, in any order
  expect_no_error(trex_gvs_control(prior_groups = rep(c(2, 1, 3), length.out = p)))
  expect_no_error(trex_gvs_control(prior_groups = rep(1L, p)))
})



test_that("TRexGVSSelector behaves memory safe with memory mapping enabled", {
  set.seed(42)
  n <- 50
  p <- 20
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  # Use use_memory_mapping = TRUE to confirm tempdir() doesn't crash
  selector <- trex_gvs_selector(X, y,
                                gvs_control = trex_gvs_control(gvs_type = "IEN", solver_type = "TIENET", K = 3,
                                                               use_memory_mapping = TRUE, verbose = FALSE))
  select_with_pick_check(selector)

  res_indices <- selector$selected_indices
  res_T_stop <- selector$T_stop

  expect_type(res_indices, "integer")

})


test_that("TRexGVSSelector selected_var and selected_indices are consistent (1-based)", {
  set.seed(42)
  n <- 50
  p <- 20
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 5 + X[, 2] * -4 + X[, 3] * 3 + rnorm(n)

  for (gvs in c("EN", "IEN")) {
    sel <- trex_gvs_selector(X, y,
                             gvs_control = trex_gvs_control(gvs_type = gvs,
                                                            solver_type = if (gvs == "IEN") "TIENET" else "TENET",
                                                            K = 3, verbose = FALSE))
    sel$select()

    idx <- sel$selected_indices
    sv  <- sel$selected_var

    expect_type(idx, "integer")
    expect_length(sv, p)

    expect_true(all(idx >= 1L & idx <= p), label = paste(gvs, "1-based in [1,p]"))
    expect_equal(sort(idx), which(sv), label = paste(gvs, "consistency"))
  }
})


test_that("TRexGVSSelector phi_prime is at most 1 and phi_mat has correct dimensions", {
  set.seed(42)
  n <- 50
  p <- 20
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 5 + X[, 2] * -4 + rnorm(n)

  selector <- trex_gvs_selector(X, y,
                                gvs_control = trex_gvs_control(gvs_type = "IEN", solver_type = "TIENET", K = 3,
                                                               verbose = FALSE))
  selector$select()

  phi_p <- selector$Phi_prime
  expect_length(phi_p, p)
  expect_true(all(phi_p <= 1.0))  # capped at 1, may be negative

  ts <- selector$T_stop
  pm <- selector$Phi_mat
  if (ts > 0L) {
    expect_gte(nrow(pm), 1L)
    expect_equal(ncol(pm), p)
  }
})


test_that("TRexGVSSelector GVS-specific fields have valid values", {
  set.seed(42)
  n <- 50
  p <- 20
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 5 + X[, 2] * -4 + rnorm(n)

  for (gvs in c("EN", "IEN")) {
    sel <- trex_gvs_selector(X, y,
                             gvs_control = trex_gvs_control(gvs_type = gvs,
                                                            solver_type = if (gvs == "IEN") "TIENET" else "TENET",
                                                            K = 3, verbose = FALSE))
    sel$select()

    expect_equal(sel$gvs_type, gvs, label = paste(gvs, "gvs_type roundtrip"))

    mc <- sel$num_groups
    expect_type(mc, "integer")
    expect_true(mc >= 1L & mc <= p, label = paste(gvs, "num_groups in [1,p]"))

    expect_true(sel$lambda2_used >= 0.0, label = paste(gvs, "lambda2_used >= 0"))
  }
})


test_that("TRexScreeningSelector correctly executes confidence-based bootstrapping", {
  set.seed(42)
  n <- 50
  p <- 10
  X <- matrix(rnorm(n * p), n, p)

  y <- X[, 1] * 5 + X[, 2] * -4 + rnorm(n)

  # Instantiate with CI Bootstrapping active
  selector_boot <- expect_no_error(
    trex_screening_selector(X, y,
                            screening_control = trex_screening_control(use_bootstrap_ci = TRUE, R_boot = 100,
                                                                       ci_grid_step = 0.01, verbose = FALSE))
  )

  selector_boot$select()

  # Assert result structure includes Bootstrap diagnostics
  res_boot_used <- selector_boot$bootstrap_used
  res_boot_conf <- selector_boot$confidence_level
  res_boot_fdr <- selector_boot$estimated_FDR
  expect_true(res_boot_used)
  expect_type(res_boot_conf, "double")

  # Ensure FDR is bounded properly
  expect_true(res_boot_fdr >= 0.0 && res_boot_fdr <= 1.0)
})


test_that("TRexGVSSelector honors tenet_aug_use_lars (LARS vs LASSO inner path)", {
  set.seed(42)
  n <- 60; p <- 15
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1] * 3 + X[, 2] * -2 + X[, 5] * 2 + rnorm(n))

  # tenet_aug_use_lars is the LARS-vs-LASSO inner-path switch for TENET_AUG.
  # (solver_type TENET vs TENET_AUG is an equivalence knob, NOT this distinction.)
  ctrl_lasso <- trex_gvs_control(gvs_type = "EN", solver_type = "TENET_AUG",
                                 tenet_aug_use_lars = FALSE)
  ctrl_lars  <- trex_gvs_control(gvs_type = "EN", solver_type = "TENET_AUG",
                                 tenet_aug_use_lars = TRUE)
  expect_false(ctrl_lasso$tenet_aug_use_lars)
  expect_true(ctrl_lars$tenet_aug_use_lars)

  # Each selector normalizes its X buffer in place, so run them one at a time
  # (a helper that constructs, selects, and returns the result) rather than
  # holding two live selectors on the same matrix (shared-buffer claim guard).
  run <- function(ctrl) {
    s <- trex_gvs_selector(X, y,
                           gvs_control = modifyList(ctrl, list(tFDR = 0.2, seed = 1, verbose = FALSE)))
    s$select()
    sort(s$selected_indices)
  }
  sel_lasso <- run(ctrl_lasso)
  sel_lars  <- run(ctrl_lars)
  expect_type(sel_lasso, "integer")
  expect_type(sel_lars, "integer")
})


test_that("trex_gvs_control exposes and coerces the CV fold controls", {
  ctrl <- trex_gvs_control(cv_n_folds = 5, cv_n_lambda = 200, cv_seed = 123)
  expect_identical(ctrl$cv_n_folds, 5L)
  expect_identical(ctrl$cv_n_lambda, 200L)
  expect_identical(ctrl$cv_seed, 123L)

  # Defaults mirror the C++ core (cv.glmnet-style 10 folds, 100-point grid,
  # -1 = derive fold seed from the T-Rex seed).
  d <- trex_gvs_control()
  expect_identical(d$cv_n_folds, 10L)
  expect_identical(d$cv_n_lambda, 100L)
  expect_identical(trex_spca_control()$cv_n_lambda, 1000L)   # a response without noise, see its help
  expect_identical(d$cv_seed, -1L)
})


test_that("cv_seed makes EN-CV lambda2 selection reproducible per trial", {
  set.seed(42)
  n <- 60; p <- 15
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1] * 3 + X[, 2] * -2 + X[, 5] * 2 + rnorm(n))

  # An explicit cv_seed pins the CV fold permutation, so two independent runs
  # with the same cv_seed must select the same variables. Each selector needs
  # its own X copy (shared-buffer claim guard).
  run <- function(cv_seed) {
    s <- trex_gvs_selector(
      matrix(X, n, p), y,
      gvs_control = trex_gvs_control(tFDR = 0.2, gvs_type = "EN", lambda2 = -1.0,
                                   cv_seed = cv_seed, seed = 1, verbose = FALSE)
    )
    s$select()
    sort(s$selected_indices)
  }
  expect_identical(run(777), run(777))
})


test_that("TRexGVSSelector exposes per-variable cluster labels (groups)", {
  set.seed(42)
  n <- 60; p <- 12
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1] * 3 + X[, 2] * -2 + X[, 5] * 2 + rnorm(n))

  # Route 1 (prior groups): the exposed labels must round-trip exactly, so the
  # R side can compute real cluster diagnostics (purity) instead of a stand-in.
  prior <- rep(1:4, each = 3)  # 4 clusters of 3, 1-based
  s <- trex_gvs_selector(X, y,
                         gvs_control = trex_gvs_control(tFDR = 0.2, gvs_type = "EN",
                                                        prior_groups = prior, seed = 1, verbose = FALSE))
  s$select()

  g <- s$assigned_groups
  expect_type(g, "integer")
  expect_length(g, p)
  expect_true(all(g >= 1L))                       # 1-based on the R side
  expect_identical(g, as.integer(prior))          # prior labels preserved
  expect_identical(length(unique(g)), s$num_groups)

  # Real HAC-style purity is now computable from groups (no fabricated number).
  purity <- max(table(g)) / p
  expect_gte(purity, 0); expect_lte(purity, 1)
})


test_that("TRexGVSSelector names the origin of its groups and the supplied lambda2", {
  set.seed(42)
  n <- 60
  p <- 12
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 3 + X[, 5] * -2 + rnorm(n)

  s <- trex_gvs_selector(X, y,
                         gvs_control = trex_gvs_control(prior_groups = rep(1:4, each = 3), lambda2 = 1, K = 3, seed = 1,
                                                        verbose = FALSE))
  s$select()
  expect_identical(s$hc_linkage_used, "prior")
  expect_equal(s$num_groups, 4)
  expect_identical(s$lambda2_used, 1)
  expect_false(s$lambda2_cv_diagnostics$ran)

  # Without groups the field holds the linkage, spelled as the control takes it
  for (linkage in c("single", "complete", "average", "wpgma")) {
    s <- trex_gvs_selector(X, y,
                           gvs_control = trex_gvs_control(hc_linkage = linkage, lambda2 = 1, K = 3, seed = 1,
                                                          verbose = FALSE))
    s$select()
    expect_identical(s$hc_linkage_used, linkage)
    expect_length(s$group_labels, 0L)
  }
})


test_that("the controls take the linkage in any case and store the enumerator", {
  # The default and the stored spelling of the three controls
  expect_identical(trex_da_control()$hc_linkage, "SINGLE")
  expect_identical(trex_gvs_control()$hc_linkage, "SINGLE")
  expect_identical(trex_tikhonov_control(tikhonov_K = diag(4))$hc_linkage, "SINGLE")
  for (spelling in c("single", "Complete", "AVERAGE", "wpgma")) {
    expect_identical(trex_da_control(hc_linkage = spelling)$hc_linkage, toupper(spelling))
    expect_identical(trex_gvs_control(hc_linkage = spelling)$hc_linkage, toupper(spelling))
    expect_identical(trex_tikhonov_control(tikhonov_K = diag(4), hc_linkage = spelling)$hc_linkage,
                     toupper(spelling))
  }
  # Every linkage of the library is a name of the control. The selector refuses the ones it cannot use
  expect_identical(trex_tikhonov_control(tikhonov_K = diag(4), hc_linkage = "ward")$hc_linkage, "WARD")
  expect_error(trex_tikhonov_control(tikhonov_K = diag(4), hc_linkage = "wardd"), "hc_linkage must be one of",
               fixed = TRUE)

  # Both spellings give the same run, also for a control list built by hand
  set.seed(42)
  n <- 60
  p <- 12
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 3 + X[, 5] * -2 + rnorm(n)
  run_gvs <- function(gc) {
    s <- trex_gvs_selector(X, y, gvs_control = modifyList(gc, list(seed = 1, verbose = FALSE)))
    s$select()
    list(s$selected_var, s$assigned_groups, s$hc_linkage_used)
  }
  by_hand <- trex_gvs_control(lambda2 = 1, K = 3)
  by_hand$hc_linkage <- "Complete"
  expect_identical(run_gvs(trex_gvs_control(hc_linkage = "complete", lambda2 = 1, K = 3)),
                   run_gvs(trex_gvs_control(hc_linkage = "Complete", lambda2 = 1, K = 3)))
  expect_identical(run_gvs(trex_gvs_control(hc_linkage = "complete", lambda2 = 1, K = 3)), run_gvs(by_hand))

  run_da <- function(dc) {
    s <- trex_da_selector(X, y, da_control = modifyList(dc, list(seed = 1, verbose = FALSE)))
    s$select()
    list(s$selected_var, s$rho_grid)
  }
  expect_identical(run_da(trex_da_control(hc_linkage = "average", K = 3)),
                   run_da(trex_da_control(hc_linkage = "Average", K = 3)))

  tik <- function(linkage) {
    s <- trex_tikhonov_selector(X, y,
                                tikhonov_control = trex_tikhonov_control(tikhonov_K = diag(p), lambda2 = 1,
                                                                         hc_linkage = linkage, K = 3, seed = 1,
                                                                         verbose = FALSE))
    s$select()
    s$selected_var
  }
  expect_identical(tik("complete"), tik("Complete"))
})


test_that("TRexGVSSelector refuses the permutation strategies and reads SEEDED as STANDARD", {
  set.seed(42)
  n <- 60
  p <- 12
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 3 + X[, 5] * -2 + rnorm(n)
  run <- function(strategy) {
    s <- trex_gvs_selector(X, y,
                           gvs_control = trex_gvs_control(lambda2 = 1, K = 3, lloop_strategy = strategy, seed = 1,
                                                          verbose = FALSE))
    s$select()
    s$selected_var
  }
  for (strategy in c("PERMUTATION", "PERMUTATION_SEEDED")) {
    expect_error(run(strategy), "TRexGVSSelector: lloop_strategy must be STANDARD, HCONCAT, SKIPL or SEEDED.",
                 fixed = TRUE)
    expect_error(run(strategy), paste0("cluster dummies. Got: ", strategy), fixed = TRUE)
  }
  expect_identical(run("SEEDED"), run("STANDARD"))
})


test_that("trex_gvs_control carries the names of the groups (group_labels)", {
  set.seed(42)
  n <- 60
  p <- 12
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1] * 3 + X[, 2] * -2 + X[, 5] * 2 + rnorm(n))
  prior <- rep(1:4, each = 3)
  labels <- c("north", "east", "south", "west")

  expect_null(trex_gvs_control()$group_labels)

  s <- trex_gvs_selector(X, y,
                         gvs_control = trex_gvs_control(tFDR = 0.2, gvs_type = "EN", prior_groups = prior,
                                                        group_labels = labels, seed = 1, verbose = FALSE))
  s$select()
  expect_identical(s$group_labels, labels)

  # One name per group
  expect_error(
    trex_gvs_selector(X, y,
                      gvs_control = trex_gvs_control(gvs_type = "EN", prior_groups = prior,
                                                     group_labels = labels[1:3], verbose = FALSE)),
    "group_labels"
  )
})



test_that("TRexGVSSelector groups reflects HAC assignment for Route 2", {
  set.seed(7)
  n <- 60; p <- 10
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1] * 3 + X[, 2] * -2 + rnorm(n))

  # Route 2 (auto-cluster): no prior groups supplied, labels come from HAC.
  s <- trex_gvs_selector(X, y,
                         gvs_control = trex_gvs_control(tFDR = 0.2, gvs_type = "EN", seed = 1, verbose = FALSE))
  s$select()
  g <- s$assigned_groups
  expect_length(g, p)
  expect_identical(length(unique(g)), s$num_groups)
})


test_that("lambda2_method resolves by track and gates the IEN-geometry tuners", {

  # NULL default resolves by track (1SE; MIN pins to the grid floor).
  expect_identical(trex_gvs_control(gvs_type = "EN")$lambda2_method,
                   "CV_1SE_CCD")
  expect_identical(trex_gvs_control(gvs_type = "IEN")$lambda2_method,
                   "CV_1SE_IEN_CCD")

  # Explicit IEN-geometry choices parse for the IEN track.
  for (m in c("CV_1SE_IEN_CCD", "CV_MIN_IEN_CCD",
              "CV_1SE_TIK_SVD", "CV_MIN_TIK_SVD")) {
    expect_identical(
      trex_gvs_control(gvs_type = "IEN", lambda2_method = m)$lambda2_method, m)
  }

  # EN-shaped methods stay allowed on both tracks (legacy behaviour is an
  # explicit opt-in for IEN).
  expect_identical(
    trex_gvs_control(gvs_type = "IEN",
                     lambda2_method = "CV_1SE_CCD")$lambda2_method,
    "CV_1SE_CCD")

  # IEN-geometry tuners consume the group structure: EN track rejects them.
  expect_error(
    trex_gvs_control(gvs_type = "EN", lambda2_method = "CV_1SE_IEN_CCD"),
    "need gvs_type = \"IEN\". Got: \"CV_1SE_IEN_CCD\"", fixed = TRUE
  )
})


test_that("GVS-IEN auto-calibrates lambda2 with the IEN-geometry default", {
  set.seed(42)
  n <- 80
  p <- 20
  z <- matrix(rnorm(n * 4), n, 4)
  X <- matrix(0, n, p)
  for (g in 1:4) {
    for (j in 1:5) {
      X[, (g - 1) * 5 + j] <- 0.85 * z[, g] + sqrt(1 - 0.85^2) * rnorm(n)
    }
  }
  y <- as.vector(rowSums(X[, 1:3]) * 3 + rnorm(n))

  # lambda2 < 0 triggers the auto path; the IEN default is now the
  # IEN-geometry tuner (CV_1SE_IEN_CCD).
  sel <- trex_gvs_selector(X, y,
                           gvs_control = trex_gvs_control(tFDR = 0.2, gvs_type = "IEN", lambda2 = -1,
                                                          solver_type = "TIENET", K = 5, seed = 42, verbose = FALSE))
  select_with_pick_check(sel)
  expect_length(sel$selected_var, p)
  expect_gt(sel$lambda2_used, 0)
})


test_that("the IEN tuner grids pass through and the tuner diagnostics are exposed", {
  set.seed(42)
  n <- 80
  p <- 20
  z <- matrix(rnorm(n * 4), n, 4)
  X <- matrix(0, n, p)
  for (g in 1:4) {
    for (j in 1:5) {
      X[, (g - 1) * 5 + j] <- 0.85 * z[, g] + sqrt(1 - 0.85^2) * rnorm(n)
    }
  }
  y <- as.vector(rowSums(X[, 1:3]) * 3 + rnorm(n))
  groups <- rep(1:4, each = 5)

  # Fixed lambda2: no tuner ran.
  sel_fixed <- trex_gvs_selector(X + 0, y,
                                 gvs_control = trex_gvs_control(tFDR = 0.2, gvs_type = "IEN", lambda2 = 1.0,
                                                                prior_groups = groups, solver_type = "TIENET", K = 5,
                                                                seed = 42, verbose = FALSE))
  sel_fixed$select()
  expect_false(sel_fixed$lambda2_cv_diagnostics$ran)

  # Support cap of the IEN tuner: default 0.8, a double, finite only.
  expect_identical(trex_gvs_control()$cv_dfmax_ratio, 0.8)
  expect_error(trex_gvs_control(cv_dfmax_ratio = NA), "cv_dfmax_ratio")
  expect_error(trex_gvs_control(cv_dfmax_ratio = Inf), "cv_dfmax_ratio")

  # IEN-geometry CV with reduced grids: the tuner ran and is reported.
  ctrl <- trex_gvs_control(gvs_type = "IEN", lambda2 = -1, prior_groups = groups,
                           cv_n_lambda1 = 20, cv_n_lambda2 = 10,
                           cv_dfmax_ratio = 0.9, solver_type = "TIENET", K = 5)
  expect_identical(ctrl$cv_n_lambda1, 20L)
  expect_identical(ctrl$cv_n_lambda2, 10L)
  expect_identical(ctrl$cv_dfmax_ratio, 0.9)
  sel_cv <- trex_gvs_selector(
    X + 0, y,
    gvs_control = modifyList(ctrl, list(tFDR = 0.2, seed = 42, verbose = FALSE)))
  select_with_pick_check(sel_cv)
  diag <- sel_cv$lambda2_cv_diagnostics
  expect_true(diag$ran)
  expect_gte(diag$seconds, 0)
  expect_true(is.numeric(diag$num_profile_at_edge))
  expect_gt(sel_cv$lambda2_used, 0)
  # The ratio reached the tuner and is recorded as passed.
  expect_identical(diag$dfmax_ratio, 0.9)
  expect_type(diag$profile_at_support_cap, "logical")
  expect_true(diag$profile_at_edge || !diag$profile_at_support_cap)

  # Boundary-pick guard fields: the chosen pick on its grid.
  expect_identical(diag$grid_size, 10L)
  expect_true(diag$grid_index >= 1L && diag$grid_index <= diag$grid_size)   # counted from 1
  expect_type(diag$at_grid_edge, "logical")
  expect_type(diag$profile_at_edge, "logical")
  expect_identical(diag$boundary_pick, diag$at_grid_edge || diag$profile_at_edge)
  expect_identical(diag$at_grid_edge,
                   diag$grid_index == 1L || diag$grid_index == diag$grid_size)
  # No tuner: identity defaults.
  d0 <- sel_fixed$lambda2_cv_diagnostics
  expect_identical(d0$grid_index, NA_integer_)
  expect_identical(d0$grid_size, 0L)
  expect_false(d0$boundary_pick)
  expect_identical(d0$dfmax_ratio, 0)
})


# =============================================================================
# The lambda2 power rule on the GVS selector
# =============================================================================

test_that("the GVS power rule runs the grid and keeps the contract", {
  set.seed(77)
  n <- 120
  p <- 30
  z <- matrix(rnorm(n * 6), n, 6)
  X <- z[, rep(1:6, each = 5)] * 0.75 + matrix(rnorm(n * p), n, p) * sqrt(1 - 0.75^2)
  y <- as.numeric(rowSums(X[, 1:3]) * 3 + rnorm(n))
  X0 <- X + 0
  gvs <- trex_gvs_control(prior_groups = rep(1:6, each = 5), K = 5, max_dummy_multiplier = 2)
  grid <- c(10, 0, 1, 10)
  rule <- function(seed = 3, knee_tolerance = 1) {
    trex_gvs_lambda2_power_rule(X, y, gvs_control = modifyList(gvs, list(tFDR = 0.2, seed = seed, verbose = FALSE)),
                                trex_lambda2_power_rule_control(grid = grid, knee_tolerance = knee_tolerance))
  }

  # lambda2 = 0 is a grid point of the rule, not a request for cross-validation: no warning on it
  expect_length(warning_texts(a <- rule()), 0L)
  expect_identical(vapply(a$probes, function(probe) probe$lambda2, 1), c(0, 1, 10))  # sorted, de-duplicated
  expect_identical(a$grid_scale, 1)
  expect_length(a$probes, 3)
  expect_identical(a$counts, vapply(a$probes, function(pr) length(pr$selected_indices), 1L))
  expect_identical(a$pick$max_num_selected, max(a$counts))
  expect_identical(a$lambda2, a$probes[[a$index]]$lambda2)
  expect_identical(a$selection, a$probes[[a$index]]$selected_indices)
  expect_identical(a$index, which(a$counts >= max(a$counts) - 1)[1])    # the knee
  expect_equal(X, X0, tolerance = 1e-12)                # every probe hands X back
  expect_identical(gvs$lambda2, -1)                    # the control of the caller is not changed

  # The same seed reproduces the profile
  b <- rule()
  expect_identical(lapply(b$probes, `[[`, "selected_indices"), lapply(a$probes, `[[`, "selected_indices"))

  # The contract: a selector at the pick with the same seed selects the same variables
  fixed <- gvs
  fixed$lambda2 <- a$lambda2
  sel <- suppressWarnings(trex_gvs_selector(X, y,
                                            gvs_control = modifyList(fixed,
                                                                     list(tFDR = 0.2, seed = 3, verbose = FALSE))))
  sel$select()
  expect_identical(sort(sel$selected_indices), a$selection)

  # Under ZSCORE the probes run at the grid times n - 1 (the equal selections are pinned in C++)
  zscore <- trex_gvs_control(prior_groups = rep(1:6, each = 5), K = 5, max_dummy_multiplier = 2,
                             scaling_mode = "ZSCORE")
  z_rule <- trex_gvs_lambda2_power_rule(X, y,
                                        gvs_control = modifyList(zscore, list(tFDR = 0.2, seed = 3, verbose = FALSE)),
                                        trex_lambda2_power_rule_control(grid = grid))
  expect_identical(z_rule$grid_scale, n - 1)
  expect_equal(vapply(z_rule$probes, function(probe) probe$lambda2, 1), c(0, 1, 10) * (n - 1))
  expect_identical(z_rule$lambda2, z_rule$probes[[z_rule$index]]$lambda2)

  # A negative seed draws one seed for every probe, and the result reports it
  drawn <- rule(seed = -1)
  expect_gte(drawn$seed, 0)
  expect_identical(lapply(rule(seed = drawn$seed)$probes, `[[`, "selected_indices"),
                   lapply(drawn$probes, `[[`, "selected_indices"))

  # The gates of the Tikhonov rule
  expect_error(rule(knee_tolerance = -1), "knee_tolerance")
  expect_error(trex_gvs_lambda2_power_rule(X, y, gvs_control = trex_gvs_control(seed = 0, verbose = FALSE),
                                           trex_lambda2_power_rule_control(grid = c(-1, 1))), "grid")
  expect_error(trex_gvs_lambda2_power_rule(X, y,
                                           gvs_control = trex_gvs_control(prior_groups = rep(1, p - 1), seed = 0,
                                                                          verbose = FALSE)),
               "prior_groups must have one entry per predictor")

  # A memory-mapped design gives the run in memory
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mem_matrix_from(X, f)
  on_file <- trex_gvs_lambda2_power_rule(mem_matrix(f, rows = n, cols = p, mode = "READ_WRITE"), y,
                                         gvs_control = modifyList(gvs, list(tFDR = 0.2, seed = 3, verbose = FALSE)),
                                         trex_lambda2_power_rule_control(grid = grid))
  expect_identical(on_file$counts, a$counts)
  expect_identical(on_file$selection, a$selection)
  expect_equal(as.matrix(mem_matrix(f, rows = n, cols = p, mode = "READ_ONLY")), X0, tolerance = 1e-12)
})
