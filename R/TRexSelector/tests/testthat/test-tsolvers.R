# =============================================================================
# test-tsolvers.R
# =============================================================================
#
# Unit tests for the R6 T-Solver wrappers (TSolverBase and all subclasses).
# Mirrors the structure of the C++ test bed in
#   tests/test_tsolvers/test_tsolvers_polymorphic.cpp
#   tests/test_tsolvers/test_tsolvers_serialization.cpp
#
# Test groups
#   1. Input validation
#   2. Polymorphic execution test (all 17 factory entries)
#   3. Getter return-type and contract checks (TSolverLARS reference)
#   4. Solver-specific getter checks (lambda, num_removals, cycling_ratio)
#   5. Warm-start / serialization (all 17 factory entries)
# =============================================================================

# ---------------------------------------------------------------------------
# Shared test fixture
# ---------------------------------------------------------------------------

n <- 100L
p <- 30L
d <- 30L
set.seed(42)
X <- matrix(rnorm(n * p), n, p)
D <- matrix(rnorm(n * d), n, d)
y <- X[, 5] * 4.0 + X[, 15] * (-2.5) + X[, 25] * 3.1 + rnorm(n)

# ---------------------------------------------------------------------------
# Solver factory (17 entries: 16 solver types, TNCGMP counted for both variants)
#
# In-place contract: the R6 solvers map X and D without copying.
# A factory call with the defaults builds a WRITER that preprocesses X and D in
# place and claims them until $restore() (or GC); a test that builds several
# writers on the fixture restores each before the next. With (FALSE, FALSE)
# it builds a READER on pre-scaled data (see the serialization group).
# ---------------------------------------------------------------------------

# 1-based contiguous group ids for the IEN solvers (10 groups of 3 predictors)
.tienet_groups <- rep(seq_len(10L), each = 3L)

# Group-mean Tikhonov matrix W = sum_m 1_m 1_m^T / p_m on the same 10 groups
# (dense; the sparse-K solvers accept a dense matrix or a dgCMatrix).
.group_mean_k_30 <- local({
  K <- matrix(0, 30, 30)
  for (g in seq_len(10L)) {
    idx <- ((g - 1L) * 3L + 1L):(g * 3L)
    K[idx, idx] <- 1 / 3
  }
  K
})

.factories <- list(
  TLARS      = function(nrm = TRUE, ic = TRUE) tsolver_lars(X, D, y, options = tsolver_options(normalize = nrm,
      intercept = ic)),
  TLASSO     = function(nrm = TRUE, ic = TRUE) tsolver_lasso(X, D, y, options = tsolver_options(normalize = nrm,
      intercept = ic)),
  TSTEPWISE  = function(nrm = TRUE, ic = TRUE) tsolver_stepwise(X, D, y, options = tsolver_options(normalize = nrm,
      intercept = ic)),
  TENET      = function(nrm = TRUE, ic = TRUE) tsolver_enet(X, D, y, options = tsolver_options(normalize = nrm,
      intercept = ic, lambda2 = 0.5)),
  TENET_AUG  = function(nrm = TRUE, ic = TRUE) tsolver_enet_aug(X, D, y, options = tsolver_options(normalize = nrm,
      intercept = ic, lambda2 = 0.5)),
  TIENET_AUG = function(nrm = TRUE, ic = TRUE) tsolver_ienet_aug(X, D, y, groups = .tienet_groups,
                                              options = tsolver_options(normalize = nrm, intercept = ic,
                                                  lambda2 = 0.5)),
  TSTAGEWISE = function(nrm = TRUE, ic = TRUE) tsolver_stagewise(X, D, y,
      options = tsolver_options(normalize = nrm, intercept = ic)),
  TOMP       = function(nrm = TRUE, ic = TRUE) tsolver_omp(X, D, y, options = tsolver_options(normalize = nrm,
      intercept = ic)),
  TGP        = function(nrm = TRUE, ic = TRUE) tsolver_gp(X, D, y, options = tsolver_options(normalize = nrm,
      intercept = ic)),
  TACGP      = function(nrm = TRUE, ic = TRUE) tsolver_acgp(X, D, y, options = tsolver_options(normalize = nrm,
      intercept = ic)),
  TMP        = function(nrm = TRUE, ic = TRUE) tsolver_mp(X, D, y, options = tsolver_options(normalize = nrm,
      intercept = ic)),
  TOOLS      = function(nrm = TRUE, ic = TRUE) tsolver_ools(X, D, y, options = tsolver_options(normalize = nrm,
      intercept = ic)),
  TNCGMP_ls  = function(nrm = TRUE, ic = TRUE) tsolver_ncgmp(X, D, y, options = tsolver_options(normalize = nrm,
      intercept = ic, ncgmp_variant = "LINE_SEARCH")),
  TNCGMP_fc  = function(nrm = TRUE, ic = TRUE) tsolver_ncgmp(X, D, y, options = tsolver_options(normalize = nrm,
      intercept = ic, ncgmp_variant = "FULLY_CORRECTIVE")),
  TAFS       = function(nrm = TRUE, ic = TRUE) tsolver_afs(X, D, y, options = tsolver_options(normalize = nrm,
      intercept = ic, rho_afs = 1.0)),
  # Native IEN and the sparse-K solver.
  TIENET     = function(nrm = TRUE, ic = TRUE) tsolver_ienet(X, D, y, groups = .tienet_groups,
                                            options = tsolver_options(normalize = nrm, intercept = ic, lambda2 = 0.5)),
  TIKNET     = function(nrm = TRUE, ic = TRUE) tsolver_tiknet(X, D, y, tikhonov_K = .group_mean_k_30,
                                            options = tsolver_options(normalize = nrm, intercept = ic, lambda2 = 0.5))
)


# =============================================================================
# Group 1: Input validation
# =============================================================================

test_that("TSolverBase rejects non-matrix X", {
  expect_error(tsolver_lars("not_a_matrix", D, y))
})

test_that("TSolverBase rejects y length mismatch", {
  expect_error(tsolver_lars(X, D, y[seq_len(50)]))
})

test_that("TSolverBase rejects D row count mismatch", {
  expect_error(tsolver_lars(X, D[seq_len(50), ], y))
})

test_that("TSolverENET rejects negative lambda2", {
  expect_error(tsolver_enet(X, D, y, options = tsolver_options(lambda2 = -0.1)))
})

test_that("TSolverNCGMP rejects unknown variant string", {
  expect_error(tsolver_ncgmp(X, D, y, options = tsolver_options(ncgmp_variant = "bad_variant")))
})


# =============================================================================
# Group 2: Polymorphic execution test (all 17 factory entries)
# Mirrors test_tsolvers_polymorphic.cpp :: ExecutionSmokeTest
# =============================================================================

test_that("All solver types execute without error and produce a valid RSS path", {
  for (nm in names(.factories)) {
    s <- .factories[[nm]]()
    expect_no_error(s$execute_step(T_stop = 5))

    nsteps <- s$get_num_steps()
    expect_type(nsteps, "integer")
    expect_gt(nsteps, 0L, label = nm)

    rss <- s$get_rss()
    expect_length(rss, nsteps + 1L)   # the all-zero start first, as in C++ and Python

    # RSS must decrease from the start to the last step
    expect_gt(rss[[1]], rss[[nsteps + 1L]], label = nm)
    for (stat in list(s$get_r2(), s$get_cp(), s$get_cp(1.0), s$get_dof())) {
      expect_length(stat, nsteps + 1L)
    }
    expect_identical(ncol(s$get_beta_path()), nsteps + 1L, label = nm)

    s$restore()   # hand X and D back before the next writer
  }
})


# =============================================================================
# Group 3: Getter return-type and contract checks (TSolverLARS as reference)
# =============================================================================

local({
  s <- tsolver_lars(X, D, y)
  s$execute_step(T_stop = 8)
  nsteps <- s$get_num_steps()

  test_that("get_num_steps returns a positive integer", {
    expect_type(nsteps, "integer")
    expect_gte(nsteps, 1L)
  })

  test_that("get_beta returns the p + L coefficients, the last column of the path", {
    b <- s$get_beta()
    expect_type(b, "double")
    expect_length(b, p + ncol(D))
    path <- s$get_beta_path()
    expect_equal(b, unname(as.numeric(path[, ncol(path)])))
    expect_equal(s$get_beta(step = 1L), unname(as.numeric(path[, 2L])))
    # A dummy index of get_active_dummy_indices() is an entry of get_beta()
    expect_false(anyNA(b[s$get_active_dummy_indices()]))
  })

  test_that("get_rss returns a positive, strictly decreasing numeric vector", {
    rss <- s$get_rss()
    expect_type(rss, "double")
    expect_length(rss, nsteps + 1L)
    # the first value belongs to the all-zero start: the centered response alone
    expect_equal(rss[[1]], sum((y - mean(y))^2), tolerance = 1e-10)
    expect_true(all(rss > 0), label = "all RSS > 0")
    expect_true(all(diff(rss) <= 1e-12), label = "RSS is non-increasing")
  })

  test_that("get_r2 returns a numeric vector in [0,1] that is non-decreasing", {
    r2 <- s$get_r2()
    expect_type(r2, "double")
    expect_length(r2, nsteps + 1L)
    expect_identical(r2[[1]], 0)
    expect_true(all(r2 >= 0 & r2 <= 1), label = "R2 in [0,1]")
    expect_true(all(diff(r2) >= -1e-12), label = "R2 non-decreasing")
  })

  test_that("get_cp returns a numeric vector of length nsteps + 1", {
    cp <- s$get_cp()
    expect_type(cp, "double")
    expect_length(cp, nsteps + 1L)
  })

  test_that("get_dof returns a non-negative numeric vector of length nsteps + 1", {
    dof <- s$get_dof()
    expect_type(dof, "double")
    expect_length(dof, nsteps + 1L)
    expect_true(all(dof >= 0), label = "all DoF >= 0")
    expect_equal(dof[[1]], 1)   # the all-zero start counts the intercept alone
  })

  test_that("the path statistics and the coefficient path have one entry per column", {
    # one length for the five, as in the C++ library, the Python package and lars
    expect_identical(ncol(s$get_beta_path()), nsteps + 1L)
    expect_length(s$get_lambda(), nsteps)
  })

  test_that("get_actives(r_index=TRUE) returns 1-based indices of the merged space [1, p + d]", {
    a <- s$get_actives(r_index = TRUE)
    expect_type(a, "integer")
    expect_true(all(a >= 1L & a <= p + d), label = "actives 1-based in [1, p + d]")
  })

  test_that("get_actives(r_index=FALSE) returns the C++ indices [0, p + d - 1]", {
    a <- s$get_actives(r_index = FALSE)
    expect_type(a, "integer")
    expect_identical(a + 1L, s$get_actives(r_index = TRUE))
    expect_true(all(a >= 0L & a <= p + d - 1L), label = "actives 0-based in [0, p + d - 1]")
  })

  test_that("get_inactives(r_index=TRUE) returns 1-based indices of the merged space [1, p + d]", {
    i <- s$get_inactives(r_index = TRUE)
    expect_type(i, "integer")
    expect_true(all(i >= 1L & i <= p + d), label = "inactives 1-based in [1, p + d]")
  })

  test_that("get_actives and get_inactives partition [1, p + d]", {
    a <- s$get_actives(r_index = TRUE)
    i <- s$get_inactives(r_index = TRUE)
    expect_setequal(c(a, i), seq_len(p + d))
  })

  test_that("the actives are the active predictors and the active dummies", {
    a <- s$get_actives(r_index = TRUE)
    expect_setequal(a, c(s$get_active_predictor_indices(), s$get_active_dummy_indices()))
    expect_identical(length(a), s$get_num_actives())
  })

  test_that("get_intercept returns a single numeric scalar", {
    ic <- s$get_intercept()
    expect_type(ic, "double")
    expect_length(ic, 1L)
  })

  test_that("get_actions(r_index=TRUE) returns list of 1-based integer-vector elements", {
    acts <- s$get_actions(r_index = TRUE)
    expect_type(acts, "list")
    expect_length(acts, nsteps)
    for (step_acts in acts) {
      expect_type(step_acts, "integer")
      # All action indices must be >= 1 in absolute value (1-based)
      expect_true(all(abs(step_acts) >= 1L), label = "all action |index| >= 1")
    }
  })

  test_that("get_actions(r_index=FALSE) returns list of 0-based integer-vector elements", {
    acts <- s$get_actions(r_index = FALSE)
    expect_type(acts, "list")
    expect_length(acts, nsteps)
    for (step_acts in acts) {
      expect_type(step_acts, "integer")
      # All action indices must be >= 0 in absolute value (0-based)
      expect_true(all(abs(step_acts) >= 0L), label = "all action |index| >= 0")
    }
  })

  test_that("get_actions(r_index=TRUE) is the recorded lars code, r_index=FALSE its 0-based magnitude", {
    a1 <- s$get_actions(r_index = TRUE)
    a0 <- s$get_actions(r_index = FALSE)
    expect_identical(lapply(a1, function(a) abs(a) - 1L), a0)
    # The first action of T-LARS is the addition of one variable with a
    # 1-based code in [1, p + d]
    expect_length(a1[[1]], 1L)
    expect_true(a1[[1]] >= 1L && a1[[1]] <= p + d)
  })

  s$restore()
})


# =============================================================================
# Group 4: Solver-specific getter contracts
# =============================================================================

test_that("TSolverLARS: get_lambda returns a non-increasing numeric vector of length nsteps", {
  s <- tsolver_lars(X, D, y)
  s$execute_step(T_stop = 8)
  lam <- s$get_lambda()
  expect_type(lam, "double")
  expect_length(lam, s$get_num_steps())
  expect_true(all(diff(lam) <= 1e-12), label = "lambda non-increasing")
  s$restore()
})

test_that("TSolverLASSO: get_lambda, get_num_removals, get_cycling_ratio all correct", {
  s <- tsolver_lasso(X, D, y)
  s$execute_step(T_stop = 8)
  expect_type(s$get_lambda(), "double")
  nr <- s$get_num_removals()
  expect_type(nr, "integer")
  expect_gte(nr, 0L)
  cr <- s$get_cycling_ratio()
  expect_type(cr, "double")
  expect_gte(cr, 0.0)
  expect_lte(cr, 1.0)
  s$restore()
})

test_that("TSolverStepwise: get_lambda returns a numeric vector", {
  s <- tsolver_stepwise(X, D, y)
  s$execute_step(T_stop = 8)
  expect_type(s$get_lambda(), "double")
  s$restore()
})

test_that("TSolverENET: get_lambda, get_num_removals, get_cycling_ratio all correct", {
  s <- tsolver_enet(X, D, y, options = tsolver_options(lambda2 = 0.5))
  s$execute_step(T_stop = 8)
  expect_type(s$get_lambda(), "double")
  expect_length(s$get_lambda(), s$get_num_steps())   # one knot per step
  nr <- s$get_num_removals()
  expect_type(nr, "integer")
  expect_gte(nr, 0L)
  cr <- s$get_cycling_ratio()
  expect_type(cr, "double")
  expect_gte(cr, 0.0)
  expect_lte(cr, 1.0)
  s$restore()
})

test_that("the augmented solvers report the knots of their twins, T-ENET-Aug also alpha", {
  # Pre-scaled data with the flags off, as the selectors run them: the twins solve one system
  Xs <- scale(X) / sqrt(n - 1)
  Ds <- scale(D) / sqrt(n - 1)
  ys <- y - mean(y)
  opts <- tsolver_options(normalize = FALSE, intercept = FALSE, precentered = TRUE, lambda2 = 0.5)
  e <- tsolver_enet(Xs, Ds, ys, options = opts)
  a <- tsolver_enet_aug(Xs, Ds, ys, options = opts)
  expect_identical(a$get_lambda(), numeric(0))
  expect_identical(a$get_alpha(), 1)
  e$execute_step(T_stop = 4)
  a$execute_step(T_stop = 4)
  expect_identical(a$get_actions(), e$get_actions())
  expect_length(a$get_lambda(), a$get_num_steps())
  expect_equal(a$get_lambda(), e$get_lambda(), tolerance = 1e-12)
  expect_equal(a$get_alpha(), e$get_alpha(), tolerance = 1e-10)
  expect_lt(a$get_alpha(), 1)

  ien <- tsolver_ienet(Xs, Ds, ys, groups = .tienet_groups, options = opts)
  ien_aug <- tsolver_ienet_aug(Xs, Ds, ys, groups = .tienet_groups, options = opts)
  ien$execute_step(T_stop = 4)
  ien_aug$execute_step(T_stop = 4)
  expect_identical(ien_aug$get_actions(), ien$get_actions())
  expect_length(ien_aug$get_lambda(), ien_aug$get_num_steps())
  expect_equal(ien_aug$get_lambda(), ien$get_lambda(), tolerance = 1e-12)
})

test_that("the augmented solvers count RSS, R-squared, DoF, Cp and the residuals on the data rows, as their twins do", {
  # Raw data and the default flags: each twin standardizes, the wrapper its own copies
  for (lambda2 in c(0, 0.5, 5)) {
    o <- tsolver_options(lambda2 = lambda2)
    pairs <- list(
      list(tsolver_enet(X + 0, D + 0, y, options = o), tsolver_enet_aug(X, D, y, options = o)),
      list(tsolver_ienet(X + 0, D + 0, y, groups = .tienet_groups, options = o),
           tsolver_ienet_aug(X, D, y, groups = .tienet_groups, options = o))
    )
    for (pair in pairs) {
      path <- pair[[1]]
      aug <- pair[[2]]
      path$execute_step(T_stop = 4)
      aug$execute_step(T_stop = 4)
      expect_identical(aug$get_num_steps(), path$get_num_steps())
      expect_equal(aug$get_rss(), path$get_rss(), tolerance = 1e-9)
      expect_equal(aug$get_r2(), path$get_r2(), tolerance = 1e-9)
      expect_identical(aug$get_dof(), path$get_dof())
      expect_equal(aug$get_cp(), path$get_cp(), tolerance = 1e-9)
      expect_identical(aug$get_r2()[[1]], 0)
      # n values on both sides, equal, with the sum of squares of the last RSS
      for (s in list(path, aug)) {
        expect_length(s$get_residuals(), n)
        expect_equal(sum(s$get_residuals()^2), tail(s$get_rss(), 1), tolerance = 1e-9)
      }
      expect_equal(aug$get_residuals(), path$get_residuals(), tolerance = 1e-9)
      path$restore()
    }
  }
})

test_that("the augmented solvers log no already-preprocessed warning on centered data, their twins do", {
  # The inputs of T-Rex+GVS: centered X and D with intercept = TRUE. The twin preprocesses the
  # matrices in place and warns once for X and once for D, the wrapper works on its own copies.
  Xc <- X - rep(colMeans(X), each = nrow(X))
  Dc <- D - rep(colMeans(D), each = nrow(D))
  for (lambda2 in c(0, 0.5)) {
    o <- tsolver_options(lambda2 = lambda2, normalize = FALSE, intercept = TRUE)
    texts <- warning_texts(pairs <- list(
      list(tsolver_enet(Xc + 0, Dc + 0, y, options = o), tsolver_enet_aug(Xc, Dc, y, options = o)),
      list(tsolver_ienet(Xc + 0, Dc + 0, y, groups = .tienet_groups, options = o),
           tsolver_ienet_aug(Xc, Dc, y, groups = .tienet_groups, options = o))
    ))
    # The same two warnings of each twin come as R warnings, none of a wrapper
    expect_identical(sub(" .*", "", texts), c("TENET:", "TENET:", "TIENET:", "TIENET:"))
    expect_match(texts, "the input matrix [XD] was already centered")
    for (pair in pairs) {
      expect_identical(sum(grepl("was already centered", pair[[1]]$get_warnings())), 2L)
      pair[[2]]$execute_step(T_stop = 3)
      expect_false(any(grepl("already", pair[[2]]$get_warnings())))
      pair[[1]]$restore()
    }
  }
})

test_that("TSolverStagewise: get_num_removals non-negative, get_cycling_ratio in [0,1]", {
  s <- tsolver_stagewise(X, D, y)
  s$execute_step(T_stop = 8)
  nr <- s$get_num_removals()
  expect_type(nr, "integer")
  expect_gte(nr, 0L)
  cr <- s$get_cycling_ratio()
  expect_type(cr, "double")
  expect_gte(cr, 0.0)
  expect_lte(cr, 1.0)
  s$restore()
})

test_that("TSolverIENETAug: get_lambda2, get_groups (1-based), get_num_groups", {
  s <- tsolver_ienet_aug(X, D, y, groups = .tienet_groups,
                         options = tsolver_options(lambda2 = 0.5))
  s$execute_step(T_stop = 8)
  expect_equal(s$get_lambda2(), 0.5)
  expect_identical(s$get_groups(), as.integer(.tienet_groups))
  expect_identical(s$get_num_groups(), 10L)
  s$restore()
})


# =============================================================================
# Group 5: Warm-start / serialization — all 17 factory entries
# Mirrors test_tsolvers_polymorphic.cpp :: SerializationEquivalence and the
# C++ buffer-guard round trip: X and D are pre-scaled ONCE (the statistics
# live in the scalers), and the reference, checkpoint and resumed solvers are
# READERS on the same matrices, so the three paths see bit-identical data.
# The former per-solver writers would each re-normalize the already
# normalized X (the T-Stagewise "Paths differ" finding).
# =============================================================================

test_that("All solver types resume from checkpoint identically to a continuous run", {
  T_partial <- 4L
  T_final   <- 8L

  sx <- ml_lp_norm_scaler(); sx$fit_transform_inplace(X)
  sd <- ml_lp_norm_scaler(); sd$fit_transform_inplace(D)
  on.exit({ sx$inverse_transform_inplace(X); sd$inverse_transform_inplace(D) }, add = TRUE)

  for (nm in names(.factories)) {
    # --- Reference: uninterrupted run to T_final ---
    s_ref <- .factories[[nm]](FALSE, FALSE)
    s_ref$execute_step(T_stop = T_final)

    # --- Partial run, save, reload into a reader, continue ---
    ck <- tempfile(fileext = ".bin")
    on.exit(unlink(ck), add = TRUE)

    s1 <- .factories[[nm]](FALSE, FALSE)
    s1$execute_step(T_stop = T_partial)
    s1$save(ck)
    expect_true(file.exists(ck), label = paste(nm, "checkpoint created"))

    s2 <- .factories[[nm]](FALSE, FALSE)
    s2$load(ck)
    expect_equal(s2$get_num_steps(), s1$get_num_steps(),
                 label = paste(nm, "num_steps after load"))
    s2$execute_step(T_stop = T_final)

    # Number of steps must match
    expect_equal(
      s_ref$get_num_steps(), s2$get_num_steps(),
      label = paste(nm, "num_steps after resume")
    )

    # Action path must match
    expect_identical(
      s_ref$get_actions(), s2$get_actions(),
      label = paste(nm, "action path after resume")
    )

    # Final beta: the LARS / OMP / AFS families are bit-identical; the CD
    # family re-enters its gram state after load and matches to rounding
    # (the C++ test uses the same tolerance)
    expect_equal(
      s_ref$get_beta(), s2$get_beta(),
      tolerance = 1e-9,
      label = paste(nm, "beta after resume")
    )
  }
})


# =============================================================================
# Group 6: family getters
# =============================================================================

test_that("TSolverIENET: lambda2, groups (1-based), num_groups", {
  s <- tsolver_ienet(X, D, y, groups = .tienet_groups,
                     options = tsolver_options(lambda2 = 0.5))
  s$execute_step(T_stop = 6)
  expect_equal(s$get_lambda2(), 0.5)
  expect_identical(s$get_groups(), as.integer(.tienet_groups))
  expect_identical(s$get_num_groups(), 10L)
  expect_gt(s$get_num_steps(), 0L)
  s$restore()
})

test_that("TSolverTIKNET accepts a dense K or a dgCMatrix and reports lambda2", {
  skip_if_not_installed("Matrix")
  K_sparse <- Matrix::Matrix(.group_mean_k_30, sparse = TRUE)
  # Readers on pre-scaled data: dense and sparse K then see identical X, D
  sx <- ml_lp_norm_scaler(); sx$fit_transform_inplace(X)
  sd <- ml_lp_norm_scaler(); sd$fit_transform_inplace(D)
  on.exit({ sx$inverse_transform_inplace(X); sd$inverse_transform_inplace(D) }, add = TRUE)
  reader <- tsolver_options(lambda2 = 0.5, normalize = FALSE, intercept = FALSE)
  dense  <- tsolver_tiknet(X, D, y, tikhonov_K = .group_mean_k_30, options = reader)
  sparse <- tsolver_tiknet(X, D, y, tikhonov_K = K_sparse, options = reader)
  dense$execute_step(T_stop = 6)
  sparse$execute_step(T_stop = 6)
  expect_equal(dense$get_lambda2(), 0.5)
  expect_identical(dense$get_beta(), sparse$get_beta())
  expect_error(tsolver_tiknet(X, D, y, tikhonov_K = -diag(30), options = reader), "PSD|positive")
})


# =============================================================================
# The base methods shared with the Python binding, and the family getters.
# =============================================================================

test_that("the T-solver base methods added in the surface catch-up work", {
  s <- tsolver_lars(X, D, y, options = tsolver_options(tie_seed = 3))
  on.exit(s$restore(), add = TRUE)
  expect_true(s$is_connected())
  expect_identical(s$solver_type_to_string(), "TLARS")
  expect_identical(s$get_dummy_start_index(), p + 1L)
  s$set_tolerance(1e-12)$set_tie_seed(5)$set_exchangeable_tie(0)   # chainable, no-ops for LARS
  s$execute_step(T_stop = 6)
  nsteps <- s$get_num_steps()
  expect_length(s$get_residuals(), n)
  bp <- s$get_beta_path()                     # step 0 (all zero) included, as in Python
  expect_equal(dim(bp), c(p + d, nsteps + 1L))
  expect_true(all(bp[, 1] == 0))
  expect_equal(as.numeric(bp[, nsteps + 1L]), s$get_beta(), tolerance = 1e-12)   # the p + L coefficients
  expect_length(s$get_cp(1.0), nsteps + 1L)
  expect_identical(s$get_num_actives(),
                   length(s$get_active_predictor_indices()) + length(s$get_active_dummy_indices()))
  expect_setequal(c(s$get_active_predictor_indices(), s$get_active_dummy_indices()), s$get_actives())
  expect_true(all(s$get_active_predictor_indices() <= p))
  # the merged space: a dummy index is a row of the coefficient path
  dummies <- s$get_active_dummy_indices()
  expect_true(all(dummies >= s$get_dummy_start_index() & dummies <= nrow(bp)))
  expect_type(s$get_dropped_indices(), "integer")
  expect_type(s$get_warnings(), "character")
  s$clear_warnings()
  expect_length(s$get_warnings(), 0L)
})

test_that("the family getters: Kahan interval, alpha, Tikhonov K, KKT violation", {
  s <- tsolver_lars(X, D, y)
  k0 <- s$get_kahan_refresh_interval()
  expect_type(k0, "integer")
  s$set_kahan_refresh_interval(7L)
  expect_identical(s$get_kahan_refresh_interval(), 7L)
  s$restore()

  e <- tsolver_enet(X, D, y, options = tsolver_options(lambda2 = 0.5))
  expect_true(is.numeric(e$get_alpha()) && e$get_alpha() > 0 && e$get_alpha() <= 1)
  e$restore()

  skip_if_not_installed("Matrix")
  t <- tsolver_tiknet(X, D, y, tikhonov_K = .group_mean_k_30,
                      options = tsolver_options(lambda2 = 0.5))
  K <- t$get_tikhonov_K()
  expect_s4_class(K, "dgCMatrix")
  expect_equal(as.matrix(K), .group_mean_k_30, tolerance = 1e-12)
  t$restore()
})

test_that("precentered counts the intercept like intercept = TRUE and caps the active set at n - 1", {
  # Integer columns with exactly zero sums: the writer's own centering is a
  # bitwise no-op, so both solvers see the same numbers.
  set.seed(7)
  centered_int <- function(nr, nc) {
    M <- matrix(sample(-6:6, (nr - 1L) * nc, replace = TRUE), nr - 1L, nc)
    rbind(M, -colSums(M)) * 1.0
  }
  nn <- 20L
  Xc <- centered_int(nn, 30L)
  Dc <- centered_int(nn, 30L)
  yc <- drop(Xc[, 2] * 3 - Xc[, 5] * 2 + centered_int(nn, 1L))

  texts <- warning_texts(
    fitted <- tsolver_omp(Xc + 0, Dc + 0, yc,
                          options = tsolver_options(normalize = FALSE, intercept = TRUE,
                                                    tie_seed = 7)))
  # The writer centers columns that are centered already, and says so for X and D
  expect_length(texts, 2L)
  expect_match(texts, "^TOMP: the input matrix [XD] was already centered")
  on.exit(fitted$restore(), add = TRUE)
  reader <- tsolver_omp(Xc, Dc, yc,
                        options = tsolver_options(normalize = FALSE, intercept = FALSE,
                                                  precentered = TRUE, tie_seed = 7))
  fitted$execute_step(T_stop = 30)
  reader$execute_step(T_stop = 30)

  expect_identical(reader$get_actions(), fitted$get_actions())
  expect_identical(reader$get_dof(), fitted$get_dof())
  expect_identical(reader$get_cp(), fitted$get_cp())
  # get_dof() starts at the all-zero step; the intercept is counted at every step
  expect_equal(reader$get_dof()[[1]], 1)
  expect_equal(tail(reader$get_dof(), 1), reader$get_num_actives() + 1)
  expect_lte(reader$get_num_actives(), nn - 1L)
})

test_that("lambda2 and rho_afs have one default in a selector and in the stand-alone solver", {
  expect_identical(tsolver_options()$lambda2, 0.1)
  expect_identical(tsolver_options()$rho_afs, 0.3)
  expect_identical(trex_control()$lambda2, tsolver_options()$lambda2)
  expect_identical(trex_control()$rho_afs, tsolver_options()$rho_afs)

  # The two tolerances differ on purpose
  expect_identical(trex_control()$tol, 1e-6)
  expect_identical(tsolver_options()$tol, .Machine$double.eps)
})

test_that("the default tie seed is fixed (reproducible tie-breaking)", {
  expect_identical(tsolver_options()$tie_seed, 0)
  expect_identical(tsolver_options(tie_seed = -1)$tie_seed, -1)
})

test_that("the augmented wrappers pass the tie seed to the inner solver", {
  # Two bitwise identical dummies tie at the first step, and with T_stop = 1 the
  # inner solver's tie-break engine draws the survivor. The seed set with
  # $set_tie_seed() (the base-pointer path) and the seed set in the options give
  # the same survivor, and the seed decides it.
  set.seed(3)
  nn <- 40L
  pp <- 10L
  center_scale <- function(M) {
    M <- sweep(M, 2, colMeans(M))
    sweep(M, 2, sqrt(colSums(M^2)), "/")
  }
  Xt <- matrix(rnorm(nn * pp), nn, pp)
  Dt <- matrix(rnorm(nn * pp), nn, pp)
  Dt[, 2] <- Dt[, 1]
  yt <- 3 * Dt[, 1] + 0.1 * rnorm(nn)
  Xt <- center_scale(Xt)
  Dt <- center_scale(Dt)
  yt <- yt - mean(yt)
  grp <- rep(1:2, each = 5)
  reader <- function(seed) {
    tsolver_options(normalize = FALSE, intercept = FALSE, precentered = TRUE,
                    lambda2 = 0.5, tie_seed = seed)
  }
  survivor <- function(s) {   # 1 or 2: which of the tied dummies entered
    s$execute_step(T_stop = 1)
    k <- s$get_active_dummy_indices()
    expect_length(k, 1L)
    k
  }
  seen_enet <- integer(0)
  seen_ienet <- integer(0)
  for (seed in 0:15) {
    s1 <- tsolver_enet_aug(Xt, Dt, yt, options = reader(0))
    s1$set_tie_seed(seed)
    k <- survivor(s1)
    s2 <- tsolver_enet_aug(Xt, Dt, yt, options = reader(seed))
    expect_identical(survivor(s2), k)
    seen_enet <- union(seen_enet, k)

    g1 <- tsolver_ienet_aug(Xt, Dt, yt, grp, options = reader(0))
    g1$set_tie_seed(seed)
    kg <- survivor(g1)
    g2 <- tsolver_ienet_aug(Xt, Dt, yt, grp, options = reader(seed))
    expect_identical(survivor(g2), kg)
    seen_ienet <- union(seen_ienet, kg)
  }
  expect_identical(sort(seen_enet), pp + 1:2)   # the two tied dummies in the merged space
  expect_identical(sort(seen_ienet), pp + 1:2)
})


test_that("n_threads is the solver's own budget: default 1, at least 1, the path unchanged", {
  set.seed(5)
  n <- 400
  p <- 1500
  L <- 1500   # 1.2 million entries per pass, so the budget is live
  X <- matrix(rnorm(n * p), n, p)
  D <- matrix(rnorm(n * L), n, L)
  y <- as.numeric(X[, 1:5] %*% c(3, -2, 2, -3, 2.5) + rnorm(n))
  expect_identical(tsolver_options()$n_threads, 1L)

  run <- function(nt) {
    Xc <- X + 0
    Dc <- D + 0
    s <- tsolver_lars(Xc, Dc, y, options = tsolver_options(n_threads = nt))
    s$execute_step(4, TRUE)
    list(threads = s$get_num_threads(), actions = s$get_actions(), beta = s$get_beta())
  }
  # two threads and no more: the check machines of CRAN allow two
  one <- run(1)
  two <- run(2)
  expect_identical(one$threads, 1L)
  expect_identical(two$threads, 2L)
  expect_identical(two$actions, one$actions)
  expect_identical(two$beta, one$beta)

  expect_error(tsolver_lars(X + 0, D + 0, y, options = tsolver_options(n_threads = 0)),
               "n_threads")
  s <- tsolver_lars(X + 0, D + 0, y, options = tsolver_options(n_threads = 2))
  expect_identical(s$get_num_threads(), 2L)
  s$set_num_threads(1)
  expect_identical(s$get_num_threads(), 1L)
  # The setter of a built solver speaks under its tag
  expect_error(s$set_num_threads(-1), "TLARS: n_threads must be >= 1. Got: -1", fixed = TRUE)
  expect_error(s$set_num_threads(0), "TLARS: n_threads must be >= 1. Got: 0", fixed = TRUE)
  expect_identical(s$get_num_threads(), 1L)
})

test_that("tikhonov_validated lets a Tikhonov solver skip the check of its matrix", {
  expect_false(tsolver_options()$tikhonov_validated)
  set.seed(71)
  n <- 30; p <- 6
  X <- matrix(rnorm(n * p), n, p)
  D <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)
  K <- diag(p); K[1, 2] <- 0.5                      # not symmetric
  expect_error(tsolver_tiknet(X + 0, D + 0, y, K, options = tsolver_options(lambda2 = 1)),
               "not symmetric")
  expect_no_error(
    tsolver_tiknet(X + 0, D + 0, y, K,
                   options = tsolver_options(lambda2 = 1, tikhonov_validated = TRUE))$restore())
})


# =============================================================================
# The exchangeable-tie band of the greedy solvers
# =============================================================================

test_that("every greedy solver draws its first pick from the tie set when the band is on", {
  # The signal sits in one cluster of four nearly equal columns (1 to 4)
  set.seed(7)
  nc <- 120L
  pc <- 12L
  base <- rnorm(nc)
  Xc <- matrix(rnorm(nc * pc), nc, pc)
  for (j in 1:4) Xc[, j] <- base + 0.1 * Xc[, j]
  Dc <- matrix(rnorm(nc * pc), nc, pc)
  yc <- 3 * base + 0.5 * rnorm(nc)

  first_pick <- function(build, alpha, seed, ...) {
    s <- build(Xc + 0, Dc + 0, yc + 0,
               options = tsolver_options(exch_tie_alpha = alpha, tie_seed = seed, ...))
    on.exit(s$restore(), add = TRUE)
    s$execute_step(T_stop = 1)
    abs(s$get_actions(r_index = TRUE)[[1]][1])
  }
  solvers <- list(TOMP = list(tsolver_omp), TOOLS = list(tsolver_ools), TGP = list(tsolver_gp),
                  TACGP = list(tsolver_acgp), TMP = list(tsolver_mp), TNCGMP = list(tsolver_ncgmp),
                  `TNCGMP, fully corrective` = list(tsolver_ncgmp, ncgmp_variant = "FULLY_CORRECTIVE"),
                  TAFS = list(tsolver_afs))
  seeds <- 1:24
  for (name in names(solvers)) {
    pick <- function(alpha, seed) do.call(first_pick, c(solvers[[name]], list(alpha = alpha, seed = seed)))
    off <- vapply(seeds, function(seed) pick(0, seed), numeric(1))
    # A band this wide holds every column that correlates with the top one
    on <- vapply(seeds, function(seed) pick(1e6, seed), numeric(1))
    expect_true(off[1] <= 4, label = paste(name, "picks inside the cluster without the band"))
    expect_true(all(off == off[1]), label = paste(name, "has one first pick without the band"))
    expect_true(all(on <= 4), label = paste(name, "picks inside the cluster with the band"))
    expect_true(length(unique(on)) >= 2L, label = paste(name, "draws its first pick with the band"))
    expect_identical(pick(1e6, 5), pick(1e6, 5), label = paste(name, "repeats a seeded run"))
  }
})


# =============================================================================
# The strings of tsolver_options() and get_cp() with a noise variance
# =============================================================================

test_that("tsolver_options() takes its two strings in any case", {
  expect_identical(tsolver_options()$ncgmp_variant, "LINE_SEARCH")
  expect_identical(tsolver_options()$scaling_mode, "L2")
  expect_identical(tsolver_options(ncgmp_variant = "fully_corrective")$ncgmp_variant, "FULLY_CORRECTIVE")
  expect_identical(tsolver_options(scaling_mode = "zscore")$scaling_mode, "ZSCORE")
  expect_error(tsolver_options(ncgmp_variant = "fully"),
               "ncgmp_variant must be one of \"LINE_SEARCH\", \"FULLY_CORRECTIVE\", in any case.", fixed = TRUE)
  expect_error(tsolver_options(scaling_mode = "Z"),
               "scaling_mode must be one of \"L2\", \"ZSCORE\", in any case.", fixed = TRUE)

  # A list built by hand reaches the solver in any case as well
  by_hand <- tsolver_options()
  by_hand$ncgmp_variant <- "fully_corrective"
  a <- tsolver_ncgmp(X + 0, D + 0, y, options = tsolver_options(ncgmp_variant = "FULLY_CORRECTIVE"))
  b <- tsolver_ncgmp(X + 0, D + 0, y, options = by_hand)
  a$execute_step(T_stop = 3)
  b$execute_step(T_stop = 3)
  expect_identical(a$get_beta(), b$get_beta())
  a$restore()
  b$restore()
})


test_that("get_cp() takes the noise variance", {
  s <- tsolver_lars(X + 0, D + 0, y)
  s$execute_step(T_stop = 4)
  expect_identical(s$get_cp(NULL), s$get_cp())
  # Cp = RSS / sigma^2 - n + 2 df, so two variances differ in the RSS term alone
  expect_equal(s$get_cp(2) - s$get_cp(1), s$get_rss() / 2 - s$get_rss(), tolerance = 1e-12)
  s$restore()
})


test_that("the tie seed and the Kahan interval are checked before they reach the solver", {
  s <- tsolver_lars(X, D, y)
  expect_error(s$set_tie_seed(-1), "set_tie_seed(): seed must be a whole number from 0 to 4294967295. Got: -1",
               fixed = TRUE)
  expect_error(s$set_tie_seed(NA), "Got: NA", fixed = TRUE)
  expect_error(s$set_tie_seed(2^32), "Got: 4294967296", fixed = TRUE)
  expect_identical(s$set_tie_seed(4294967295), s)
  expect_error(s$set_kahan_refresh_interval(-1),
               "set_kahan_refresh_interval(): interval must be a whole number >= 0. Got: -1", fixed = TRUE)
  expect_error(s$set_kahan_refresh_interval(NA), "Got: NA", fixed = TRUE)
  # 0 is refused as well, and the interval stays. A large interval is taken with a warning of R
  before <- s$get_kahan_refresh_interval()
  expect_error(s$set_kahan_refresh_interval(0), "the Kahan refresh interval must be >= 1. Got: 0",
               fixed = TRUE)
  expect_identical(s$get_kahan_refresh_interval(), before)
  expect_warning(s$set_kahan_refresh_interval(1000), "is large", fixed = TRUE)
  expect_identical(s$get_kahan_refresh_interval(), 1000L)
  # The tolerance is positive and finite, in the setter (under the tag) and in the options
  for (bad in c(0, -1e-6, NaN, Inf)) {
    expect_error(s$set_tolerance(bad), "TLARS: tol must be positive and finite. Got: ", fixed = TRUE)
  }
  expect_identical(s$set_tolerance(1e-9), s)
  s$restore()
  # The tie seed of the options: NA has no value, a negative seed draws from the entropy source
  expect_error(tsolver_lars(X, D, y, options = tsolver_options(tie_seed = NA)),
               "tsolver_options: tie_seed must be a whole number. Got: NA", fixed = TRUE)
  tsolver_lars(X, D, y, options = tsolver_options(tie_seed = -1))$restore()
  expect_error(tsolver_lars(X, D, y, options = tsolver_options(tol = 0)),
               "T-solver: tol must be positive and finite. Got: 0", fixed = TRUE)
  expect_error(tsolver_enet(X, D, y, options = tsolver_options(lambda2 = NaN)), "lambda2", fixed = TRUE)
})


# =============================================================================
# The surface of the T-solvers against C++ and Python
# =============================================================================

# Readers on the fixture: they never write X or D, so two of them see the same bits
.reader_options <- function(...) tsolver_options(normalize = FALSE, intercept = FALSE, ...)

test_that("execute_step() computes the full path at T_stop = 0, its default, and takes a count alone", {
  default <- tsolver_lars(X, D, y, options = .reader_options())
  expect_identical(formals(default$execute_step)$T_stop, 0)
  default$execute_step()
  zero <- tsolver_lars(X, D, y, options = .reader_options())
  zero$execute_step(T_stop = 0)
  expect_identical(default$get_num_steps(), p + d)
  expect_identical(zero$get_beta_path(), default$get_beta_path())
  # A negative value is deprecated (test-deprecation.R has its warning), which is an error in this file
  s <- tsolver_lars(X, D, y, options = .reader_options())
  error <- tryCatch(s$execute_step(T_stop = -1), error = identity)
  expect_s3_class(error, "deprecatedError")
  expect_identical(conditionMessage(error), "A negative T_stop is deprecated. Use T_stop = 0 for the full path.")
  # A missing value and a number with a fraction are no counts
  expect_error(s$execute_step(T_stop = NA), "execute_step(): T_stop must be a whole number >= 0. Got: NA",
               fixed = TRUE)
  expect_error(s$execute_step(T_stop = NA_integer_), "Got: NA", fixed = TRUE)
  expect_identical(s$get_num_steps(), 0L)
  expect_error(s$execute_step(T_stop = 2.7), "execute_step(): T_stop must be a whole number >= 0. Got: 2.7",
               fixed = TRUE)
  expect_identical(s$get_num_steps(), 0L)
  s$execute_step(T_stop = 2)
  expect_length(s$get_active_dummy_indices(), 2L)
})

test_that("the informed elastic nets refuse group numbers in the terms of R", {
  rule <- "groups must number the groups 1 to M without gaps, with one whole number per variable."
  cases <- list(
    "counted from 0" = .tienet_groups - 1L,
    "a gap"          = replace(.tienet_groups, .tienet_groups == 2L, 11L),
    "a fraction"     = .tienet_groups + 0.5,
    "a missing one"  = replace(.tienet_groups, 1L, NA)
  )
  for (make in list(tsolver_ienet, tsolver_ienet_aug)) {
    for (case in names(cases)) {
      expect_error(make(X, D, y, groups = cases[[case]], options = tsolver_options(lambda2 = 0.5)), rule,
                   fixed = TRUE, info = case)
    }
  }
  # A refusal claims nothing: a writer takes X and D right behind it
  tsolver_ienet(X, D, y, groups = .tienet_groups, options = tsolver_options(lambda2 = 0.5))$restore()
})

test_that("T-IENET and T-TIKNET count their removals as T-LASSO does", {
  makers <- list(
    TLASSO = function() tsolver_lasso(X, D, y, options = .reader_options()),
    TIENET = function() tsolver_ienet(X, D, y, groups = .tienet_groups, options = .reader_options(lambda2 = 0.5)),
    TIKNET = function() tsolver_tiknet(X, D, y, tikhonov_K = .group_mean_k_30,
                                       options = .reader_options(lambda2 = 0.5))
  )
  for (name in names(makers)) {
    s <- makers[[name]]()
    expect_identical(s$get_num_removals(), 0L, info = name)
    expect_identical(s$get_cycling_ratio(), 0, info = name)
    s$execute_step()
    actions <- unlist(s$get_actions())
    removals <- s$get_num_removals()
    expect_type(removals, "integer")
    # The full path of the fixture removes variables, and every removal is a negative action
    expect_gt(removals, 0L, label = paste(name, "removals"))
    expect_identical(removals, sum(actions < 0), info = name)
    expect_identical(s$get_cycling_ratio(), removals / sum(actions > 0), info = name)
  }
})

test_that("the solvers in whose steps the Kahan interval acts take it", {
  makers <- list(
    TLARS      = function() tsolver_lars(X, D, y, options = .reader_options()),
    TLASSO     = function() tsolver_lasso(X, D, y, options = .reader_options()),
    TSTAGEWISE = function() tsolver_stagewise(X, D, y, options = .reader_options()),
    TIENET     = function() tsolver_ienet(X, D, y, groups = .tienet_groups, options = .reader_options(lambda2 = 0.5)),
    TIKNET     = function() tsolver_tiknet(X, D, y, tikhonov_K = .group_mean_k_30,
                                           options = .reader_options(lambda2 = 0.5))
  )
  for (name in names(makers)) {
    s <- makers[[name]]()
    expect_identical(s$get_kahan_refresh_interval(), 20L, info = name)
    expect_identical(s$set_kahan_refresh_interval(7), s, info = name)
    expect_identical(s$get_kahan_refresh_interval(), 7L, info = name)
    expect_error(s$set_kahan_refresh_interval(0), "the Kahan refresh interval must be >= 1. Got: 0",
                 fixed = TRUE, info = name)
    expect_identical(s$get_kahan_refresh_interval(), 7L, info = name)
  }
  # The other solvers have no such sum, and so no method
  for (other in list(tsolver_stepwise(X, D, y, options = .reader_options()),
                     tsolver_enet(X, D, y, options = .reader_options()),
                     tsolver_omp(X, D, y, options = .reader_options()))) {
    expect_null(other$set_kahan_refresh_interval)
    expect_null(other$get_kahan_refresh_interval)
  }
})

test_that("T-ENET and T-ENET-Aug report their lambda2", {
  for (lambda2 in c(0, 0.5)) {
    native <- tsolver_enet(X, D, y, options = .reader_options(lambda2 = lambda2))
    expect_identical(native$get_lambda2(), lambda2)
    augmented <- tsolver_enet_aug(X, D, y, options = tsolver_options(lambda2 = lambda2))
    expect_identical(augmented$get_lambda2(), lambda2)
  }
})

test_that("save() and load() name the solver and the file, with the class of the library", {
  nowhere <- file.path(tempdir(), "no_such_folder", "state.bin")
  s <- tsolver_lasso(X, D, y, options = .reader_options())
  for (method in c("save", "load")) {
    error <- tryCatch(s[[method]](nowhere), error = identity)
    expect_identical(class(error), c("std::runtime_error", "C++Error", "error", "condition"), info = method)
    use <- if (method == "save") "writing" else "reading"
    expect_identical(conditionMessage(error),
                     paste0("TLASSO: ", method, "(): cannot open '", nowhere, "' for ", use, "."))
    expect_null(conditionCall(error))
  }
  # A writer keeps its duty, so it refuses a state of other data, and the text names solver and file
  file <- tempfile(fileext = ".bin")
  on.exit(unlink(file), add = TRUE)
  saver <- tsolver_lasso(X, D, y)
  saver$execute_step(T_stop = 3)$save(file)
  saver$restore()
  X_other <- X + 0
  X_other[1, 1] <- X_other[1, 1] + 1
  D_other <- D + 0
  writer <- tsolver_lasso(X_other, D_other, y)
  error <- tryCatch(writer$load(file), error = identity)
  expect_identical(class(error), c("std::logic_error", "C++Error", "error", "condition"))
  expect_true(startsWith(conditionMessage(error), paste0(
    "TLASSO: load() of '", file, "': this solver holds X and D preprocessed and keeps the duty to write them ",
    "back, and the saved solver was built on other data or with other options.")))
  expect_identical(writer$get_num_steps(), 0L)
  writer$restore()
})

test_that("a verbose solver prints the line of save(), a quiet one prints nothing", {
  file <- tempfile(fileext = ".bin")
  on.exit(unlink(file), add = TRUE)
  header <- capture.output(verbose <- tsolver_lasso(X, D, y, options = .reader_options(verbose = TRUE)))
  expect_gt(length(header), 0L)
  expect_identical(capture.output(verbose$save(file)), paste0("[Info] [TLASSO] saved to '", file, "'"))
  quiet <- tsolver_lasso(X, D, y, options = .reader_options())
  expect_identical(capture.output(quiet$save(file)), character(0))
  # The file of the library loads as before
  expect_identical(quiet$load(file)$get_num_steps(), 0L)
})


test_that("a warning of a solver counts a column from 1, as the getters of the solver do", {
  # The library counts from 0 and says so, and R rewrites the number in a warning and in the record
  expect_identical(
    TRexSelector:::.one_based_message("TLARS: variable 12 (0-based) is collinear with the active set and was dropped."),
    "TLARS: variable 13 is collinear with the active set and was dropped."
  )
  set.seed(9)
  n <- 30
  p <- 6
  Xw <- matrix(rnorm(n * p), n, p)
  Xw[, 5] <- 2.5                              # a constant column, which a normalizing solver drops
  Xw[, 2] <- Xw[, 1]                          # a duplicate of the strongest predictor
  Dw <- matrix(rnorm(n * p), n, p)
  yw <- as.numeric(Xw[, 1] * 3 + rnorm(n))
  s <- NULL
  texts <- warning_texts({
    s <- tsolver_lars(Xw, Dw, yw)
    s$execute_step(T_stop = 3)
  })
  on.exit(s$restore(), add = TRUE)
  dropped <- s$get_dropped_indices()
  expect_true(5L %in% dropped)
  expect_true("TLARS: column 5 has a variance below the tolerance and was dropped." %in% texts)
  # one of the two equal columns is refused, and the warning names it by the number of the getter
  collinear <- grep("is collinear with the active set and was dropped.", texts, fixed = TRUE, value = TRUE)
  expect_length(collinear, 1L)
  number <- as.integer(sub("^TLARS: variable ([0-9]+) is collinear.*$", "\\1", collinear))
  expect_true(number %in% c(1L, 2L))
  expect_true(number %in% dropped)
  # the record holds the same sentences without the tag, and no text says "0-based" in R
  record <- s$get_warnings()
  expect_true("column 5 has a variance below the tolerance and was dropped." %in% record)
  expect_true(sub("^TLARS: ", "", collinear) %in% record)
  expect_false(any(grepl("0-based", c(texts, record), fixed = TRUE)))
})
