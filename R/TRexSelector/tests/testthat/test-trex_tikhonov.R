# =======================================================================================
# TRexTikhonovSelector - Unit tests (general-Tikhonov T-Rex through R)
# =======================================================================================

# Grouped design shared by the anchor tests: blocks of 5 correlated
# columns, signal on the first three variables of block 1.
#
# The dimensions mirror the C++ FOLDED anchor (n = 150, p = 40,
# rho = 0.75) DELIBERATELY: the FOLDED sparse-K penalty and GVS's GROUP
# hooks are mathematically identical but accumulate in different
# floating-point orders (w += lambda2*delta*K.col vs sigma_m += delta,
# multiplied once), so selections can differ at ULP-level margins. On a
# knife-edge design (n = 80, rho = 0.85) the GVS anchor flipped 2
# borderline variables; keep the margins wide here.
.make_tik_data <- function(n = 150, p = 40, rho = 0.75, data_seed = 42) {
  set.seed(data_seed)
  n_groups <- p / 5
  z <- matrix(rnorm(n * n_groups), n, n_groups)
  X <- matrix(0, n, p)
  for (g in 1:n_groups) {
    for (j in 1:5) {
      X[, (g - 1) * 5 + j] <- rho * z[, g] + sqrt(1 - rho^2) * rnorm(n)
    }
  }
  y <- as.vector(rowSums(X[, 1:3]) * 3 + rnorm(n))
  groups <- rep(1:n_groups, each = 5)
  list(X = X, y = y, groups = groups, p = p)
}

# Group-mean K = sum_m 1_m 1_m^T / p_m for equally-sized groups of 5.
.group_mean_k <- function(p, group_size = 5) {
  K <- matrix(0, p, p)
  for (g in seq_len(p / group_size)) {
    idx <- ((g - 1) * group_size + 1):(g * group_size)
    K[idx, idx] <- 1 / group_size
  }
  K
}


test_that("trex_tikhonov_control validates its arguments", {
  expect_error(trex_tikhonov_control(), "tikhonov_K must not be NULL")
  expect_error(
    trex_tikhonov_control(tikhonov_K = diag(4), lambda2_method = "CV_1SE_CCD"),
    "lambda2_method must be one of"  # the EN-shaped name is refused, only IEN-geometry tuners
  )
  ctrl <- trex_tikhonov_control(tikhonov_K = diag(4))
  expect_identical(ctrl$lambda2_method, "PILOT_KNEE")
  expect_error(
    trex_tikhonov_control(tikhonov_K = diag(4), lambda2_method = "PILOT_MAX"),
    "lambda2_method must be one of"  # the argmax variant is gone, the knee with tolerance 0 reads it
  )
  expect_identical(ctrl$penalty_structure, "SPARSE_GENERAL")
  expect_true(ctrl$cluster_dummies)
  expect_identical(ctrl$cv_n_lambda1, 40L)
  expect_identical(ctrl$cv_n_lambda2, 100L)
  expect_identical(ctrl$cv_dfmax_ratio, 0.8)
  wide <- trex_tikhonov_control(tikhonov_K = diag(4), cv_dfmax_ratio = 1)
  expect_identical(wide$cv_dfmax_ratio, 1)
  expect_error(
    trex_tikhonov_control(tikhonov_K = diag(4), cv_dfmax_ratio = NaN),
    "cv_dfmax_ratio"
  )

  # GROUP_CENTERING builds K itself: no tikhonov_K needed.
  gc <- trex_tikhonov_control(penalty_structure = "GROUP_CENTERING",
                              lambda2_method = "PILOT_KNEE")
  expect_null(gc$tikhonov_K)
  expect_identical(gc$lambda2_method, "PILOT_KNEE")
  expect_identical(gc$pilot_statistic, "MAJORITY")

  # Pilot gates.
  expect_error(trex_tikhonov_control(tikhonov_K = diag(4), pilot_grid = c(1, -1)),
               "pilot_grid")
})

test_that("the pilot options are checked by the library when the pilot runs, not by the control", {
  set.seed(5)
  X <- matrix(rnorm(40 * 8), 40, 8)
  y <- as.numeric(X[, 1] * 3 + X[, 2] * 2 + rnorm(40))
  build <- function(...) {
    trex_tikhonov_selector(X + 0, y, trex_tikhonov_control(tikhonov_K = diag(8), K = 3, seed = 2,
                                                           verbose = FALSE, ...))
  }
  # The control takes the numbers
  expect_identical(trex_tikhonov_control(tikhonov_K = diag(4), pilot_K = 1)$pilot_K, 1L)
  expect_identical(trex_tikhonov_control(tikhonov_K = diag(4), pilot_group_fraction = 1.5)$pilot_group_fraction,
                   1.5)
  # With the pilot (lambda2 < 0, the default) the selector refuses them with the texts of the library
  texts <- list(
    list(pilot_K = 1, "TRexTikhonovSelector: pilot_K must be >= 2. It is capped at K. Got: 1"),
    list(pilot_T = 0, "TRexTikhonovSelector: pilot_T must be >= 1. Got: 0"),
    list(pilot_knee_tolerance = -1, "TRexTikhonovSelector: pilot_knee_tolerance must be >= 0. Got: -1"),
    list(pilot_dummy_multiplier = 0,
         paste0("TRexTikhonovSelector: pilot_dummy_multiplier must be in [1, max_dummy_multiplier]. Got: ",
                "pilot_dummy_multiplier = 0, max_dummy_multiplier = 10"))
  )
  for (case in texts) {
    error <- tryCatch(do.call(build, case[1]), error = identity)
    expect_identical(class(error)[1], "std::invalid_argument", info = names(case)[1])
    expect_identical(conditionMessage(error), case[[2]], info = names(case)[1])
  }
  # Without the pilot the options are not read, so the selector is built
  expect_true(build(pilot_K = 1, lambda2 = 1)$can_select())
  # A count stays a count: a negative one has no value in the library
  expect_error(build(pilot_K = -1), "pilot_K", fixed = TRUE)
})


test_that("construction gates translate as R errors", {
  d <- .make_tik_data()

  # Mis-dimensioned K.
  expect_error(
    trex_tikhonov_selector(
      d$X, d$y,
      tikhonov_control = trex_tikhonov_control(tikhonov_K = diag(d$p - 1), verbose = FALSE)),
    "[Kk]"
  )

  # PERMUTATION-family strategies cannot carry cluster-MVN dummies.
  expect_error(
    trex_tikhonov_selector(d$X, d$y,
                           tikhonov_control = trex_tikhonov_control(tikhonov_K = diag(d$p),
                                                                    lloop_strategy = "PERMUTATION", verbose = FALSE)),
    "PERMUTATION"
  )

  # Malformed prior_groups (length mismatch).
  expect_error(
    trex_tikhonov_selector(
      d$X, d$y,
      tikhonov_control = trex_tikhonov_control(tikhonov_K = diag(d$p),
                                             prior_groups = rep(1, d$p - 1), verbose = FALSE)),
    "prior_groups"
  )
})


test_that("the Tikhonov control has to name the solver TIKNET", {
  d <- .make_tik_data()
  X0 <- d$X + 0
  run <- function(...) {
    sel <- trex_tikhonov_selector(d$X, d$y,
                                  tikhonov_control = trex_tikhonov_control(tFDR = 0.2, tikhonov_K = diag(d$p),
                                                                           lambda2 = 0.5, ..., seed = 42,
                                                                           verbose = FALSE))
    sel$select()
    sel$selected_indices
  }
  expect_identical(trex_tikhonov_control(tikhonov_K = diag(4))$solver_type, "TIKNET")

  # Every solver outside the family is an error, in the words of R
  for (solver in c("TLARS", "TLASSO", "TENET", "TOMP", "TIENET")) {
    expect_error(run(solver_type = solver),
                 "solver_type must be \"TIKNET\". Got: \"",
                 info = solver)
    expect_error(run(solver_type = solver), solver, fixed = TRUE, info = solver)
  }
  # No selector was built, so the design is untouched
  expect_identical(d$X, X0)

  # The default is the run with TIKNET named
  expect_identical(run(), run(solver_type = "TIKNET"))
  expect_gt(length(run()), 0)

  # The power rule checks its control the same way
  tlars <- trex_tikhonov_control(tikhonov_K = diag(d$p), solver_type = "TLARS")
  expect_error(trex_tikhonov_lambda2_power_rule(d$X, d$y,
                                                tikhonov_control = modifyList(tlars, list(seed = 1, verbose = FALSE)),
                                                trex_lambda2_power_rule_control(grid = c(0, 1))),
               "solver_type must be \"TIKNET\"")
  tik <- trex_tikhonov_control(tikhonov_K = diag(d$p), lambda2 = 0.5)
  a <- trex_tikhonov_lambda2_power_rule(d$X, d$y,
                                        tikhonov_control = modifyList(tik,
                                                                      list(tFDR = 0.2, seed = 42, verbose = FALSE)),
                                        trex_lambda2_power_rule_control(grid = c(0, 1)))
  b <- trex_tikhonov_lambda2_power_rule(d$X, d$y,
                                        tikhonov_control = modifyList(tik,
                                                                      list(tFDR = 0.2, seed = 42, verbose = FALSE)),
                                        trex_lambda2_power_rule_control(grid = c(0, 1)))
  expect_identical(a$selection, b$selection)
  expect_identical(a$counts, b$counts)
  expect_equal(d$X, X0, tolerance = 1e-12)
})


test_that("GROUP_CENTERING with one group per variable is the zero-K path", {
  d <- .make_tik_data()

  # A HAC cut above the within-group correlation yields singletons: K_GC
  # vanishes and the path is the plain lasso on per-variable cluster
  # dummies. The run selects, and lambda2 has no effect on it.
  run <- function(lambda2) {
    sel <- trex_tikhonov_selector(d$X + 0, d$y,
                                  tikhonov_control = trex_tikhonov_control(tFDR = 0.2,
                                                                           penalty_structure = "GROUP_CENTERING",
                                                                           prior_groups = seq_len(d$p),
                                                                           lambda2 = lambda2, K = 5,
                                                                           max_dummy_multiplier = 2, seed = 42,
                                                                           verbose = FALSE))
    sel$select()
    sel$selected_var
  }

  expect_gt(sum(run(10)), 0)
  expect_identical(run(10), run(0))
})


test_that("the pilot rule picks lambda2 from its grid and records the profile", {
  d <- .make_tik_data()

  sel <- trex_tikhonov_selector(d$X, d$y,
                                tikhonov_control = trex_tikhonov_control(tFDR = 0.2, tikhonov_K = .group_mean_k(d$p),
                                                                         prior_groups = d$groups, lambda2 = -1,
                                                                         lambda2_method = "PILOT_KNEE",
                                                                         pilot_grid = c(10, 0, 1), pilot_K = 5,
                                                                         pilot_T = 3, K = 5, max_dummy_multiplier = 2,
                                                                         seed = 42, verbose = FALSE))
  sel$select()

  pilot <- sel$lambda2_pilot
  expect_true(pilot$ran)
  expect_identical(pilot$grid, c(0, 1, 10))        # sorted, de-duplicated
  expect_length(pilot$counts, 3)
  expect_equal(dim(pilot$curve_majority), c(3, 3))  # G x T_pilot
  expect_equal(dim(pilot$curve_soft), c(3, 3))
  expect_identical(pilot$K_pilot, 5L)
  expect_identical(pilot$T_pilot, 3L)
  expect_identical(pilot$L_0, as.integer(d$p))
  expect_true(pilot$index %in% 1:3)
  expect_identical(pilot$grid[pilot$index], pilot$lambda2)
  expect_identical(sel$lambda2_used, pilot$lambda2)
  expect_identical(pilot$counts[pilot$index], pilot$pick$max_num_selected)
  # The pilot draws its dummies under a seed tag of its own
  expect_identical(pilot$dummy_tag, as.integer(2^30))
  # The pilot is timed as the lambda2 resolution step.
  expect_true(sel$lambda2_cv_diagnostics$ran)

  # With shared dummies the pilot takes the first block of the main strategy
  shared <- trex_tikhonov_selector(d$X, d$y,
                                   tikhonov_control = trex_tikhonov_control(tFDR = 0.2, tikhonov_K = .group_mean_k(d$p),
                                                                            prior_groups = d$groups,
                                                                            pilot_grid = c(0, 1), pilot_K = 5,
                                                                            pilot_T = 3, pilot_shared_dummies = TRUE,
                                                                            K = 5, max_dummy_multiplier = 2, seed = 42,
                                                                            verbose = FALSE))
  shared$select()
  expect_identical(shared$lambda2_pilot$dummy_tag, 1L)
})


test_that("prior-groups end-to-end recovers the planted signal", {
  d <- .make_tik_data()

  sel <- trex_tikhonov_selector(d$X, d$y,
                                tikhonov_control = trex_tikhonov_control(tFDR = 0.2, tikhonov_K = .group_mean_k(d$p),
                                                                         lambda2 = 1.0, prior_groups = d$groups, K = 5,
                                                                         max_dummy_multiplier = 2, seed = 42,
                                                                         verbose = FALSE))
  sel$select()

  idx <- sel$selected_indices
  expect_true(length(intersect(idx, 1:3)) >= 2)
  expect_identical(sel$lambda2_used, 1.0)
  # A caller-supplied lambda2: neither a tuner nor a pilot ran.
  expect_false(sel$lambda2_cv_diagnostics$ran)
  expect_false(sel$lambda2_pilot$ran)
})


test_that("lambda2 auto-resolves via the IEN-geometry tuner", {
  d <- .make_tik_data()

  sel <- trex_tikhonov_selector(d$X, d$y,
                                tikhonov_control = trex_tikhonov_control(tFDR = 0.2, tikhonov_K = .group_mean_k(d$p),
                                                                         lambda2 = -1, prior_groups = d$groups,
                                                                         lambda2_method = "CV_1SE_IEN_CCD",
                                                                         cv_n_lambda1 = 20, cv_n_lambda2 = 10,
                                                                         cv_dfmax_ratio = 0.9, K = 5,
                                                                         max_dummy_multiplier = 2, seed = 42,
                                                                         verbose = FALSE))
  sel$select()

  expect_gt(sel$lambda2_used, 0)
  diag <- sel$lambda2_cv_diagnostics
  expect_true(diag$ran)
  expect_gte(diag$seconds, 0)
  expect_gte(diag$num_profile_at_edge, 0)
  expect_false(sel$lambda2_pilot$ran)
  # The support-cap ratio reached the tuner and is recorded as passed.
  expect_identical(diag$dfmax_ratio, 0.9)
  expect_true(diag$profile_at_edge || !diag$profile_at_support_cap)

  # Boundary-pick guard fields.
  expect_identical(diag$grid_size, 10L)
  expect_true(diag$grid_index >= 1L && diag$grid_index <= 10L)   # counted from 1
  expect_identical(diag$boundary_pick, diag$at_grid_edge || diag$profile_at_edge)
})


test_that("trex_gamma_to_K builds the chain Laplacian from a first-difference Gamma", {
  skip_if_not_installed("Matrix")
  p <- 5
  gamma <- diff(diag(p))
  K <- trex_gamma_to_K(gamma)
  Kd <- as.matrix(K)
  expect_equal(dim(Kd), c(p, p))
  expect_equal(Kd, t(Kd))
  expect_equal(diag(Kd), c(1, 2, 2, 2, 1))
  expect_equal(Kd[1, 2], -1)
  # A sparse dgCMatrix Gamma is accepted too.
  K2 <- trex_gamma_to_K(Matrix::Matrix(gamma, sparse = TRUE))
  expect_equal(as.matrix(K2), Kd)
})


test_that("the full-profile knee runs one selection per grid value and keeps the contract", {
  d <- .make_tik_data()
  X_before <- d$X + 0  # a private copy: the probes hand X back unchanged
  tik <- trex_tikhonov_control(tikhonov_K = .group_mean_k(d$p),
                               prior_groups = d$groups, K = 5, max_dummy_multiplier = 2)

  prof <- trex_tikhonov_lambda2_power_rule(d$X, d$y,
                                           tikhonov_control = modifyList(tik,
                                                                         list(tFDR = 0.2, seed = 42, verbose = FALSE)),
                                           trex_lambda2_power_rule_control(grid = c(10, 0, 1, 10)))
  expect_identical(vapply(prof$probes, function(probe) probe$lambda2, 1), c(0, 1, 10))  # sorted, de-duplicated
  expect_length(prof$probes, 3)
  expect_identical(prof$counts, vapply(prof$probes, function(p) length(p$selected_indices), 1L))
  expect_true(prof$index %in% 1:3)
  expect_identical(prof$lambda2, prof$probes[[prof$index]]$lambda2)
  expect_identical(prof$selection, prof$probes[[prof$index]]$selected_indices)
  expect_identical(prof$pick$max_num_selected, max(prof$counts))
  expect_true(prof$seconds > 0)
  expect_equal(d$X, X_before)

  # The knee: the smallest grid value within one selection of the largest.
  knee <- which(prof$counts >= max(prof$counts) - 1)[1]
  expect_identical(prof$index, knee)

  # Tolerance 0 reads the largest selection, ties toward the smallest lambda2.
  argmax <- trex_tikhonov_lambda2_power_rule(d$X, d$y,
                                             tikhonov_control = modifyList(tik,
                                                                           list(tFDR = 0.2, seed = 42,
                                                                                verbose = FALSE)),
                                             trex_lambda2_power_rule_control(grid = c(0, 1, 10), knee_tolerance = 0))
  expect_identical(argmax$index, which.max(prof$counts))

  # The contract: a fixed-lambda2 run at the pick with the same seed selects
  # the same variables.
  tik_fixed <- tik
  tik_fixed$lambda2 <- prof$lambda2
  sel <- trex_tikhonov_selector(d$X, d$y,
                                tikhonov_control = modifyList(tik_fixed, list(tFDR = 0.2, seed = 42, verbose = FALSE)))
  sel$select()
  expect_identical(sort(sel$selected_indices), prof$selection)

  # A negative seed draws one seed for every probe, and the result reports it
  drawn <- trex_tikhonov_lambda2_power_rule(d$X, d$y, modifyList(tik, list(tFDR = 0.2, seed = -1, verbose = FALSE)),
                                            trex_lambda2_power_rule_control(grid = c(0, 1)))
  expect_gte(drawn$seed, 0)
  again <- trex_tikhonov_lambda2_power_rule(d$X, d$y, modifyList(tik, list(tFDR = 0.2, seed = drawn$seed,
                                                                           verbose = FALSE)),
                                            trex_lambda2_power_rule_control(grid = c(0, 1)))
  expect_identical(again$seed, drawn$seed)
  expect_identical(again$counts, drawn$counts)

  # Gates.
  expect_error(trex_tikhonov_lambda2_power_rule(d$X, d$y,
                                                tikhonov_control = modifyList(tik, list(seed = 0, verbose = FALSE)),
                                                trex_lambda2_power_rule_control(grid = c(-1, 1))),
               "grid")
  expect_error(trex_tikhonov_lambda2_power_rule(d$X, d$y,
                                                tikhonov_control = modifyList(tik, list(seed = 0, verbose = FALSE)),
                                                trex_lambda2_power_rule_control(knee_tolerance = -1)),
               "knee_tolerance")
  expect_error(trex_tikhonov_lambda2_power_rule(d$X, d$y), "tikhonov_control is required")
})


test_that("the default run on a chain Laplacian selects the planted block", {
  # The default control: the homotopy solver and the pilot rule over its default grid up to
  # 3000. The pick stays below the top of the grid.
  set.seed(2718)
  n <- 120
  p <- 60
  support <- 21:30
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(rowSums(X[, support]) + rnorm(n))
  K <- crossprod(diff(diag(p)))

  sel <- trex_tikhonov_selector(X, y,
                                tikhonov_control = trex_tikhonov_control(tikhonov_K = K, K = 10, seed = 4,
                                                                         verbose = FALSE))
  sel$select()

  expect_gte(sum(support %in% sel$selected_indices), 8)
  expect_lte(length(setdiff(sel$selected_indices, support)), 4)
  expect_true(sel$lambda2_pilot$ran)
  expect_lt(sel$lambda2_used, 1000)   # not the top of the pilot grid
})


# =============================================================================
# Checks at construction
# =============================================================================

test_that("the Tikhonov selector checks K, lambda2 and the CV sizes at construction", {
  set.seed(31)
  n <- 40; p <- 10
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] + rnorm(n)
  X0 <- X + 0
  build <- function(...) {
    trex_tikhonov_selector(X, y,
                           tikhonov_control = trex_tikhonov_control(tFDR = 0.2, ..., K = 5, seed = 2, verbose = FALSE))
  }
  # The content of K, under the name of the selector
  K_asym <- diag(p); K_asym[1, 2] <- 0.5
  K_neg <- diag(p); K_neg[p, p] <- -1
  expect_error(build(tikhonov_K = K_asym, lambda2 = 1), "TRexTikhonovSelector.*not symmetric")
  expect_error(build(tikhonov_K = K_neg, lambda2 = 1), "TRexTikhonovSelector.*positive semi-definite")
  # lambda2 must be finite
  for (bad in c(NaN, Inf, -Inf)) {
    expect_error(build(tikhonov_K = diag(p), lambda2 = bad), "lambda2 must be finite")
  }
  # The folds of a cross-validation rule
  expect_error(build(tikhonov_K = diag(p), lambda2_method = "CV_1SE_IEN_CCD", cv_n_folds = 1),
               "cv_n_folds must be in \\[2, n\\]")
  expect_error(build(tikhonov_K = diag(p), lambda2_method = "CV_1SE_IEN_CCD", cv_n_folds = n + 1),
               "cv_n_folds must be in \\[2, n\\]")
  # A fixed lambda2 does not use the folds
  expect_no_error(build(tikhonov_K = diag(p), lambda2 = 1, cv_n_folds = 1)$restore())
  # A refused control leaves X alone
  expect_equal(X, X0, tolerance = 1e-12)
})

test_that("GROUP_CENTERING refuses a supplied K that is not the centering matrix", {
  set.seed(32)
  n <- 40; p <- 10
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] + rnorm(n)
  groups <- rep(1:2, each = 5)
  run <- function(K) {
    sel <- trex_tikhonov_selector(X, y,
                                  tikhonov_control = trex_tikhonov_control(tFDR = 0.3, tikhonov_K = K,
                                                                           penalty_structure = "GROUP_CENTERING",
                                                                           prior_groups = groups, lambda2 = 1, K = 5,
                                                                           seed = 2, verbose = FALSE))
    sel$select()
    sel$selected_indices
  }
  expect_error(run(diag(p)), "must be the centering matrix")
  # The right matrix and no matrix give the same run
  K_gc <- matrix(0, p, p)
  for (g in 1:2) {
    idx <- which(groups == g)
    K_gc[idx, idx] <- diag(5) - 1 / 5
  }
  expect_identical(run(K_gc), run(NULL))
})

test_that("the power rules and the pilot rule have one default grid, the one of C++", {
  grid <- trex_default_lambda2_grid()
  expect_identical(grid, c(0, 1, 3, 10, 30, 100, 300, 1000, 3000))
  expect_identical(trex_tikhonov_control(tikhonov_K = diag(2))$pilot_grid, grid)
  # R holds no copy of the numbers: the two defaults are the call of the function
  call <- "trex_default_lambda2_grid()"
  expect_identical(deparse(formals(trex_tikhonov_control)$pilot_grid), call)
  expect_identical(deparse(formals(trex_lambda2_power_rule_control)$grid), call)
  expect_identical(trex_lambda2_power_rule_control()$grid, grid)
})

test_that("a lambda2 grid means the same shrinkage under ZSCORE as under L2", {
  d <- .make_tik_data()
  n <- nrow(d$X)
  grid <- c(0, 1, 10)
  pilot <- function(mode) {
    sel <- trex_tikhonov_selector(d$X + 0, d$y,
                                  tikhonov_control = trex_tikhonov_control(tFDR = 0.2,
                                                                           penalty_structure = "GROUP_CENTERING",
                                                                           prior_groups = d$groups, pilot_grid = grid,
                                                                           pilot_K = 5, K = 10, scaling_mode = mode,
                                                                           seed = 5, verbose = FALSE))
    sel$select()
    sel
  }
  l2 <- pilot("L2")
  z <- pilot("ZSCORE")
  expect_identical(l2$lambda2_pilot$grid_scale, 1)
  expect_identical(z$lambda2_pilot$grid_scale, n - 1)
  expect_equal(l2$lambda2_pilot$grid, grid)
  expect_equal(z$lambda2_pilot$grid, grid * (n - 1))
  expect_identical(z$lambda2_pilot$counts, l2$lambda2_pilot$counts)
  expect_identical(z$lambda2_pilot$index, l2$lambda2_pilot$index)
  expect_equal(z$lambda2_used, l2$lambda2_used * (n - 1))
  expect_identical(z$selected_indices, l2$selected_indices)

  rule <- function(mode) {
    trex_tikhonov_lambda2_power_rule(d$X + 0, d$y,
                                     tikhonov_control = trex_tikhonov_control(tFDR = 0.2,
                                                                              penalty_structure = "GROUP_CENTERING",
                                                                              prior_groups = d$groups, K = 10,
                                                                              scaling_mode = mode, seed = 5,
                                                                              verbose = FALSE),
                                     trex_lambda2_power_rule_control(grid = grid))
  }
  a <- rule("L2")
  b <- rule("ZSCORE")
  expect_identical(a$grid_scale, 1)
  expect_identical(b$grid_scale, n - 1)
  expect_equal(vapply(b$probes, function(probe) probe$lambda2, 1), grid * (n - 1))
  expect_identical(b$counts, a$counts)
  expect_identical(b$selection, a$selection)
})

# =============================================================================
# What the C++ class has: the pilot alone, the clusters, the centering matrix
# =============================================================================

# The pilot rule on the grouped design with a small pilot
.pilot_selector <- function(d, X = d$X + 0, ...) {
  trex_tikhonov_selector(X, d$y,
                         tikhonov_control = trex_tikhonov_control(tFDR = 0.2, penalty_structure = "GROUP_CENTERING",
                                                                  prior_groups = d$groups, pilot_grid = c(0, 1, 10),
                                                                  pilot_K = 5, ..., K = 10, seed = 5, verbose = FALSE))
}

test_that("run_pilot_only() gives the pilot of a selection and spends the selector", {
  d <- .make_tik_data()
  full <- .pilot_selector(d)
  full$select()

  X <- d$X + 0
  only <- .pilot_selector(d, X = X)
  record <- only$run_pilot_only()
  expect_true(record$ran)
  expect_identical(record$grid, c(0, 1, 10))
  expect_identical(record$counts, full$lambda2_pilot$counts)
  expect_identical(record$lambda2, full$lambda2_pilot$lambda2)
  expect_identical(only$lambda2_used, full$lambda2_used)
  expect_identical(only$lambda2_pilot, record)     # the field holds the record
  expect_equal(X, d$X, tolerance = 1e-12)          # X is given back

  # A selector runs once
  expect_error(only$select(), "has run already")
  expect_error(only$run_pilot_only(), "has run already")
  expect_error(full$run_pilot_only(), "has run already")
})

test_that("run_pilot_only() needs the pilot rule", {
  d <- .make_tik_data()
  fixed <- .pilot_selector(d, lambda2 = 1)
  expect_error(fixed$run_pilot_only(), "PILOT_KNEE")
  # The refused call did not spend the selector
  expect_no_error(fixed$select())
  expect_identical(fixed$lambda2_used, 1)
})

test_that("the clusters of the dummies are reported", {
  d <- .make_tik_data()
  record <- function(...) structure(list(...), class = c("DummyClusters", "trex_record"))
  empty <- record(assigned_groups = integer(0), num_groups = 0L, hc_linkage_used = "")

  before <- .pilot_selector(d, lambda2 = 1)
  expect_identical(before$dummy_clusters, empty)
  before$restore()

  prior <- .pilot_selector(d, lambda2 = 1)
  prior$select()
  expect_identical(prior$dummy_clusters,
                   record(assigned_groups = as.integer(d$groups), num_groups = 8L, hc_linkage_used = "prior"))

  found <- function(...) {
    sel <- trex_tikhonov_selector(d$X + 0, d$y,
                                  tikhonov_control = trex_tikhonov_control(tFDR = 0.2, tikhonov_K = diag(d$p),
                                                                           lambda2 = 1, ..., K = 5, seed = 5,
                                                                           verbose = FALSE))
    sel$select()
    sel$dummy_clusters
  }
  single <- found()
  expect_identical(single$hc_linkage_used, "single")
  expect_length(single$assigned_groups, d$p)
  expect_identical(sort(unique(single$assigned_groups)), seq_len(single$num_groups))
  expect_identical(found(hc_linkage = "complete")$hc_linkage_used, "complete")
  expect_identical(found(cluster_dummies = FALSE), empty)

  # The pilot alone reports them as well
  only <- .pilot_selector(d)
  only$run_pilot_only()
  expect_identical(only$dummy_clusters$hc_linkage_used, "prior")
  expect_error(only$dummy_clusters <- empty, "read-only")
})

test_that("prior_groups is checked in the words of R", {
  d <- .make_tik_data()
  numbers <- "prior_groups must number the groups 1 to M without gaps"
  for (bad in list(c(0, 0, 1, 1), c(1, 1, 3, 3), c(1, 1.5, 2, 2), c(1, NA, 2, 2), "a")) {
    expect_error(trex_tikhonov_control(tikhonov_K = diag(4), prior_groups = bad), numbers)
  }
  expect_no_error(trex_tikhonov_control(tikhonov_K = diag(4), prior_groups = c(2, 1, 1, 2)))

  short <- trex_tikhonov_control(tikhonov_K = diag(d$p), prior_groups = rep(1, d$p - 1), lambda2 = 1)
  len <- "prior_groups must have one entry per predictor. Got: 39 entries and 40 predictors."
  expect_error(trex_tikhonov_selector(d$X, d$y, tikhonov_control = modifyList(short, list(verbose = FALSE))), len)
  expect_error(trex_tikhonov_lambda2_power_rule(d$X, d$y,
                                                tikhonov_control = modifyList(short, list(seed = 0, verbose = FALSE)),
                                                trex_lambda2_power_rule_control(grid = c(0, 1))), len)

  # A list changed by hand behind the control function is checked by the selector and by the power rule,
  # in the same words. Its numbers would reach the library minus 1, whose text counts from 0.
  by_hand <- "prior_groups must number the groups 1 to M without gaps"
  for (bad in list(rep(c(1, 3), length.out = d$p), rep(c(0, 1), length.out = d$p))) {
    changed <- trex_tikhonov_control(tikhonov_K = diag(d$p), lambda2 = 1, K = 4, verbose = FALSE)
    changed$prior_groups <- bad
    expect_error(trex_tikhonov_selector(d$X + 0, d$y, changed), by_hand, fixed = TRUE)
    expect_error(trex_tikhonov_lambda2_power_rule(d$X + 0, d$y, modifyList(changed, list(seed = 0)),
                                                  trex_lambda2_power_rule_control(grid = c(0, 1))),
                 by_hand, fixed = TRUE)
  }
})

test_that("trex_build_group_centering_K builds the matrix of GROUP_CENTERING", {
  skip_if_not_installed("Matrix")
  K <- trex_build_group_centering_K(c(1, 1, 1, 2, 2, 3))
  expect_s4_class(K, "dgCMatrix")
  ref <- matrix(0, 6, 6)
  ref[1:3, 1:3] <- diag(3) - 1 / 3
  ref[4:5, 4:5] <- diag(2) - 1 / 2
  expect_equal(unname(as.matrix(K)), ref)             # the singleton contributes nothing
  # The order of the variables is free
  expect_equal(unname(as.matrix(trex_build_group_centering_K(c(2, 1, 2)))),
               rbind(c(0.5, 0, -0.5), 0, c(-0.5, 0, 0.5)))
  numbers <- "prior_groups must number the groups 1 to M without gaps"
  expect_error(trex_build_group_centering_K(c(0, 1)), numbers)
  expect_error(trex_build_group_centering_K(c(1, 3)), numbers)

  # GROUP_CENTERING takes the built matrix and runs as without one
  d <- .make_tik_data()
  run <- function(K) {
    sel <- trex_tikhonov_selector(d$X + 0, d$y,
                                  tikhonov_control = trex_tikhonov_control(tFDR = 0.2, tikhonov_K = K,
                                                                           penalty_structure = "GROUP_CENTERING",
                                                                           prior_groups = d$groups, lambda2 = 1,
                                                                           K = 5, seed = 5, verbose = FALSE))
    sel$select()
    sel$selected_indices
  }
  expect_identical(run(trex_build_group_centering_K(d$groups)), run(NULL))
})

test_that("the power rule takes a memory-mapped design", {
  d <- .make_tik_data()
  n <- nrow(d$X)
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mem_matrix_from(d$X, f)
  rule <- function(X, ...) {
    tik <- trex_tikhonov_control(tikhonov_K = .group_mean_k(d$p), prior_groups = d$groups, K = 5, ...)
    trex_tikhonov_lambda2_power_rule(X, d$y,
                                     tikhonov_control = modifyList(tik, list(tFDR = 0.2, seed = 42, verbose = FALSE)),
                                     trex_lambda2_power_rule_control(grid = c(0, 1, 10)))
  }
  in_memory <- rule(d$X + 0)
  on_file <- rule(mem_matrix(f, rows = n, cols = d$p, mode = "READ_WRITE"))
  for (field in c("lambda2", "index", "selection", "grid_scale", "counts")) {
    expect_identical(on_file[[field]], in_memory[[field]], info = field)
  }
  # Every probe hands the design back, so the file holds it as before
  expect_equal(as.matrix(mem_matrix(f, rows = n, cols = d$p, mode = "READ_ONLY")), d$X,
               tolerance = 1e-12)

  # A read-only file is refused where the probes write, and serves under NONE
  ro <- mem_matrix(f, rows = n, cols = d$p, mode = "READ_ONLY")
  expect_error(rule(ro), "READ_ONLY")
  pre <- trex_normalize_design(d$X, d$y)
  g <- tempfile(fileext = ".bin")
  on.exit(unlink(g), add = TRUE)
  mem_matrix_from(pre$X, g)
  md5 <- unname(tools::md5sum(g))
  none <- function(X) {
    tik <- trex_tikhonov_control(tikhonov_K = .group_mean_k(d$p), prior_groups = d$groups, K = 5,
                                 scaling_mode = "NONE")
    trex_tikhonov_lambda2_power_rule(X, pre$y,
                                     tikhonov_control = modifyList(tik, list(tFDR = 0.2, seed = 42, verbose = FALSE)),
                                     trex_lambda2_power_rule_control(grid = c(0, 1, 10)))
  }
  expect_identical(none(mem_matrix(g, rows = n, cols = d$p, mode = "READ_ONLY"))$selection,
                   none(pre$X + 0)$selection)
  expect_identical(unname(tools::md5sum(g)), md5)     # nothing was written
})


test_that("a symmetric or a dense K of the package Matrix is taken, as tsolver_tiknet() takes it", {
  skip_if_not_installed("Matrix")
  set.seed(31)
  X <- matrix(rnorm(60 * 8), 60, 8)
  y <- X[, 1] - X[, 2] + rnorm(60)
  Kd <- diag(8) + 0.1
  run <- function(K) {
    ctrl <- trex_tikhonov_control(tikhonov_K = K, lambda2 = 0.5, K = 5, seed = 3, verbose = FALSE)
    sel <- trex_tikhonov_selector(X + 0, y, ctrl)
    sel$select()
    sel$selected_var
  }
  expected <- run(Kd)
  expect_identical(run(Matrix::Matrix(Kd, sparse = TRUE)), expected)   # a dsCMatrix
  expect_identical(run(Matrix::Matrix(Kd, sparse = FALSE)), expected)  # a dsyMatrix
  # A K set into the list after the control function is converted as well
  ctrl <- trex_tikhonov_control(tikhonov_K = Kd, lambda2 = 0.5, K = 5, seed = 3, verbose = FALSE)
  ctrl$tikhonov_K <- Matrix::Matrix(Kd, sparse = TRUE)
  sel <- trex_tikhonov_selector(X + 0, y, ctrl)
  sel$select()
  expect_identical(sel$selected_var, expected)
})
