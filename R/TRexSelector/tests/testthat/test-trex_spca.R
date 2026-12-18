# =============================================================================
# Unit tests for TRexSPCASelector (trex_spca_selector.R + rcpp_trex_spca.cpp)
#
# Test groups:
#   1. trex_spca_control — default and custom construction
#   2. TRexSPCASelector  — basic execution (modes / GVS variants)
#   3. TRexSPCASelector  — output dimensions
#   4. TRexSPCASelector  — active set bounds
#   5. TRexSPCASelector  — explained variance properties
#   6. TRexSPCASelector  — data integrity (X is restored after select())
#   7. TRexSPCASelector  — input validation
# =============================================================================

library(TRexSelector)

# Shared fixture: small reproducible dataset (kept small for speed)
local_fixture <- function() {
  set.seed(42)
  n <- 30L; p <- 10L
  list(
    X = matrix(rnorm(n * p), n, p),
    n = n, p = p
  )
}

M     <- 2L
tFDR  <- 0.2
ctrl  <- trex_spca_control(K = 3L, max_dummy_multiplier = 3L)


# =============================================================================
# Group 1: trex_spca_control — constructor
# =============================================================================

test_that("trex_spca_control returns a named list with correct defaults", {
  ctrl_def <- trex_spca_control()
  # The fields of the method, then those of trex_gvs_control(), which end with those of trex_control()
  expect_named(ctrl_def, c("M", "spca_mode", "lambda2_ridge_loadings", names(trex_gvs_control())))
  expect_identical(ctrl_def$M, 2)
  expect_identical(ctrl_def$tFDR, 0.1)
  expect_false(ctrl_def$verbose)
  expect_equal(ctrl_def$spca_mode,              "ACTIVE_SET")
  expect_equal(ctrl_def$lambda2_ridge_loadings,  1e-6)
  expect_equal(ctrl_def$gvs_type,               "EN")
  expect_equal(ctrl_def$lambda2,            -1.0)
  expect_equal(ctrl_def$lambda2_method,          "CV_1SE_CCD")
  expect_equal(ctrl_def$solver_type,                 "TENET_AUG")
  expect_false(ctrl_def$tenet_aug_use_lars)
  expect_equal(ctrl_def$K,                       20L)
  expect_equal(ctrl_def$max_dummy_multiplier,    10L)
})

test_that("trex_spca_control rejects invalid mode", {
  expect_error(trex_spca_control(spca_mode = "unknown"))
})

test_that("trex_spca_control rejects invalid gvs_type", {
  expect_error(trex_spca_control(gvs_type = "unknown"))
})

test_that("trex_spca_control rejects IEN (T-Rex+SPCA is EN only)", {
  expect_error(trex_spca_control(gvs_type = "IEN"), "must be \"EN\"")
})

test_that("the selector refuses a negative lambda2_ridge_loadings in both modes, as the C++ library does", {
  set.seed(5)
  X <- matrix(rnorm(40 * 8), 40, 8)
  # The control takes the number, and the constructor of the library checks its range
  expect_identical(trex_spca_control(lambda2_ridge_loadings = -1)$lambda2_ridge_loadings, -1)
  for (mode in c("ACTIVE_SET", "THRESHOLDED")) {
    error <- tryCatch(trex_spca_selector(X + 0, trex_spca_control(lambda2_ridge_loadings = -1, spca_mode = mode,
                                                                  K = 3)),
                      error = identity)
    expect_identical(class(error)[1], "std::invalid_argument", info = mode)
    expect_identical(conditionMessage(error),
                     "TRexSPCASelector: lambda2_ridge_loadings must be >= 0. Got: -1", info = mode)
  }
  expect_error(trex_spca_control(lambda2_ridge_loadings = "a"))
})

test_that("trex_spca_control rejects invalid lambda2_method", {
  expect_error(trex_spca_control(lambda2_method = "unknown"))
})


# =============================================================================
# Group 2: TRexSPCASelector — basic execution (modes / GVS variants)
# =============================================================================

test_that("TRexSPCASelector select() runs to completion (ActiveSet + EN)", {
  d <- local_fixture()
  sel <- trex_spca_selector(d$X, spca_control = trex_spca_control(tFDR = tFDR, M = M,
    spca_mode = "ACTIVE_SET", gvs_type = "EN", K = 3L, max_dummy_multiplier = 3L, seed = 1L))
  expect_no_error(sel$select())
})

test_that("TRexSPCASelector select() runs to completion (Thresholded + EN)", {
  d <- local_fixture()
  sel <- trex_spca_selector(d$X, spca_control = trex_spca_control(tFDR = tFDR, M = M,
    spca_mode = "THRESHOLDED", gvs_type = "EN", K = 3L, max_dummy_multiplier = 3L, seed = 1L))
  expect_no_error(sel$select())
})

test_that("TRexSPCASelector rejects IEN in a hand-built control list", {
  # T-Rex+SPCA is EN only, and the C++ constructor guards a list that bypasses
  # trex_spca_control()
  d <- local_fixture()
  ctrl <- trex_spca_control(spca_mode = "ACTIVE_SET", K = 3L, max_dummy_multiplier = 3L)
  ctrl$gvs_type <- "IEN"
  expect_error({
    sel <- trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = tFDR, M = M, seed = 1L)))
    sel$select()
  }, "gvs_type must be EN")
})

test_that("TRexSPCASelector checks the group numbers of a hand-built control list in the words of R", {
  # trex_spca_control() refuses a gap, and a list changed behind it would reach the library minus 1
  d <- local_fixture()
  numbers <- "prior_groups must number the groups 1 to M without gaps"
  expect_error(trex_spca_control(prior_groups = rep(c(1, 3), length.out = d$p)), numbers, fixed = TRUE)
  for (bad in list(rep(c(1, 3), length.out = d$p), rep(c(0, 1), length.out = d$p))) {
    changed <- trex_spca_control(K = 3L, lambda2 = 1, M = M)
    changed$prior_groups <- bad
    expect_error(trex_spca_selector(d$X + 0, changed), numbers, fixed = TRUE)
  }
  # numbers in order build
  changed <- trex_spca_control(K = 3L, lambda2 = 1, M = M)
  changed$prior_groups <- rep(1:5, each = 2)
  expect_true(trex_spca_selector(d$X + 0, changed)$can_select())
})

test_that("TRexSPCASelector select() accepts a fixed lambda2 bypass value", {
  d <- local_fixture()
  sel <- trex_spca_selector(d$X, spca_control = trex_spca_control(tFDR = tFDR, M = M,
    gvs_type = "EN", lambda2 = 0.01, K = 3L, max_dummy_multiplier = 3L, seed = 1L))
  expect_no_error(sel$select())
})


# =============================================================================
# Group 3: TRexSPCASelector — output dimensions
# =============================================================================

test_that("TRexSPCASelector: score matrix Z has correct dimensions", {
  d <- local_fixture()
  sel <- trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = tFDR, M = M, seed = 1L)))
  sel$select()
  expect_equal(dim(sel$Z), c(d$n, M))
})

test_that("TRexSPCASelector: loading matrix V has correct dimensions", {
  d <- local_fixture()
  sel <- trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = tFDR, M = M, seed = 1L)))
  sel$select()
  expect_equal(dim(sel$V), c(d$p, M))
})

test_that("TRexSPCASelector: adjusted_ev and cumulative_ev have length M", {
  d <- local_fixture()
  sel <- trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = tFDR, M = M, seed = 1L)))
  sel$select()
  expect_equal(length(sel$adjusted_explained_variance),  M)
  expect_equal(length(sel$cumulative_explained_variance), M)
})

test_that("TRexSPCASelector: active_sets is a list of length M", {
  d <- local_fixture()
  sel <- trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = tFDR, M = M, seed = 1L)))
  sel$select()
  expect_type(sel$active_sets, "list")
  expect_equal(length(sel$active_sets), M)
})

test_that("TRexSPCASelector: M = 1 returns correct output shapes", {
  d <- local_fixture()
  sel <- trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = tFDR, M = 1L, seed = 1L)))
  sel$select()
  expect_equal(dim(sel$Z), c(d$n, 1L))
  expect_equal(dim(sel$V), c(d$p, 1L))
  expect_equal(length(sel$active_sets), 1L)
  expect_equal(length(sel$adjusted_explained_variance), 1L)
})


# =============================================================================
# Group 4: TRexSPCASelector — active set bounds
# =============================================================================

test_that("TRexSPCASelector: active set indices are within [1, p]", {
  d <- local_fixture()
  sel <- trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = tFDR, M = M, seed = 1L)))
  sel$select()
  for (as_m in sel$active_sets) {
    # An empty active set is a valid FDR-conservative outcome.
    expect_true(length(as_m) >= 0)
    expect_true(all(as_m >= 1L))
    expect_true(all(as_m <= d$p))
  }
})

test_that("TRexSPCASelector: active set indices are integers", {
  d <- local_fixture()
  sel <- trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = tFDR, M = M, seed = 1L)))
  sel$select()
  for (as_m in sel$active_sets) {
    expect_type(as_m, "integer")
  }
})


# =============================================================================
# Group 5: TRexSPCASelector — explained variance properties
# =============================================================================

test_that("TRexSPCASelector: adjusted_ev is non-negative", {
  d <- local_fixture()
  sel <- trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = tFDR, M = M, seed = 1L)))
  sel$select()
  expect_true(all(sel$adjusted_explained_variance >= 0))
})

test_that("TRexSPCASelector: cumulative_ev is non-decreasing and in [0, 1]", {
  d <- local_fixture()
  sel <- trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = tFDR, M = M, seed = 1L)))
  sel$select()
  ev <- sel$cumulative_explained_variance
  expect_true(all(diff(ev) >= -1e-10))
  expect_true(all(ev >= 0))
  expect_true(all(ev <= 1 + 1e-10))
})


test_that("TRexSPCASelector: cumulative_ev is a fraction of the total variance", {
  d <- local_fixture()
  X0 <- d$X * 1.0
  sel <- trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = tFDR, M = M, seed = 1L)))
  sel$select()
  Xc <- scale(X0, center = TRUE, scale = FALSE)
  total_variance <- sum(Xc^2) / (d$n - 1)
  expect_equal(sel$cumulative_explained_variance, cumsum(sel$adjusted_explained_variance) / total_variance,
               tolerance = 1e-12)
  # adjusted_ev is r_mm^2 / (n - 1) of the QR decomposition of the scores. The reference
  # orthogonalizes by hand, because qr() of R may reorder the columns.
  r2 <- numeric(M)
  Q <- matrix(0, d$n, 0)
  for (m in seq_len(M)) {
    z <- sel$Z[, m] - Q %*% crossprod(Q, sel$Z[, m])
    r2[m] <- sum(z^2)
    if (r2[m] > 0) Q <- cbind(Q, z / sqrt(r2[m]))
  }
  expect_equal(sel$adjusted_explained_variance, r2 / (d$n - 1), tolerance = 1e-8)
})

test_that("TRexSPCASelector: a component without a selection has zero columns", {
  # The rule holds for every component, whatever is selected.
  for (target in c(0, 0.05, 0.2)) {
    d <- local_fixture()
    sel <- trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = target, M = 3L, seed = 1L)))
    sel$select()
    previous <- 0
    for (m in 1:3) {
      if (length(sel$active_sets[[m]]) == 0L) {
        expect_identical(sum(abs(sel$V[, m])), 0)
        expect_identical(sum(abs(sel$Z[, m])), 0)
        expect_identical(sel$adjusted_explained_variance[m], 0)
        expect_identical(sel$cumulative_explained_variance[m], previous)
      } else {
        expect_equal(sqrt(sum(sel$V[, m]^2)), 1, tolerance = 1e-12)
      }
      previous <- sel$cumulative_explained_variance[m]
    }
  }
})

test_that("TRexSPCASelector: Thresholded keeps as many loadings as variables were selected", {
  d <- local_fixture()
  sel <- trex_spca_selector(d$X,
                            spca_control = trex_spca_control(tFDR = tFDR, M = M, spca_mode = "THRESHOLDED", K = 3L,
                                                             max_dummy_multiplier = 3L, seed = 1L))
  sel$select()
  expect_identical(as.integer(colSums(sel$V != 0)), lengths(sel$active_sets))
})

# =============================================================================
# Group 6: TRexSPCASelector — data integrity
# =============================================================================

test_that("TRexSPCASelector: X is restored after select()", {
  d <- local_fixture()
  # `d$X * 1.0` forces a deep copy; R's COW does not protect against direct
  # Rcpp/Eigen writes to the underlying SEXP memory.
  X_orig <- d$X * 1.0
  sel <- trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = tFDR, M = M, seed = 1L)))
  sel$select()
  # The C++ layer centers X in-place and restores it on return
  expect_equal(d$X, X_orig, tolerance = 1e-12)
})


# =============================================================================
# Group 7: TRexSPCASelector — input validation
# =============================================================================

test_that("TRexSPCASelector rejects M < 1 at construction", {
  d <- local_fixture()
  expect_error(trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = tFDR, M = 0L, seed = 1L))))
})

test_that("TRexSPCASelector rejects M above min(n, p) at construction", {
  d <- local_fixture()
  expect_error(trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = tFDR, M = d$p + 1L, seed = 1L))),
               "M must be <= min(n, p). Got: M = 11, n = 30, p = 10", fixed = TRUE)
  expect_no_error(trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = tFDR, M = d$p, seed = 1L))))
})

test_that("TRexSPCASelector takes tFDR in [0, 1] and rejects values outside", {
  d <- local_fixture()
  for (bad in c(-0.1, 1.5, NA_real_)) {
    expect_error(trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = bad, M = M, seed = 1L))),
                 "tFDR must be in \\[0, 1\\]")
  }
  # the two ends are valid, as for the other selectors
  for (good in c(0, 1)) {
    sel <- trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = good, M = M, seed = 1L)))
    expect_no_error(sel$select())
    expect_length(sel$active_sets, M)
  }
})

test_that("TRexSPCASelector warns when lambda2 == 0 (degenerate no-ridge)", {
  d <- local_fixture()
  ctrl0 <- trex_spca_control(K = 3L, max_dummy_multiplier = 3L, lambda2 = 0)
  # The C++ selector is built at construction, so the warning comes there, once, and not on stderr
  printed <- capture.output(
    texts <- warning_texts(
      sel <- trex_spca_selector(d$X, spca_control = modifyList(ctrl0, list(tFDR = tFDR, M = M, seed = 1L)))),
    type = "message")
  expect_length(texts, 1L)
  expect_match(texts, "TRexSPCASelector: lambda2 = 0 is the degenerate no-ridge case", fixed = TRUE)
  expect_length(printed, 0L)
  expect_length(warning_texts(sel$select()), 0L)       # the run does not repeat it
  # Auto (-1) and fixed positive must not warn
  ctrl_auto <- trex_spca_control(K = 3L, max_dummy_multiplier = 3L, lambda2 = -1)
  ctrl_pos  <- trex_spca_control(K = 3L, max_dummy_multiplier = 3L, lambda2 = 0.05)
  expect_no_warning(trex_spca_selector(d$X, spca_control = modifyList(ctrl_auto, list(tFDR = tFDR, M = M, seed = 1L))))
  expect_no_warning(trex_spca_selector(d$X, spca_control = modifyList(ctrl_pos, list(tFDR = tFDR, M = M, seed = 1L))))
})


test_that("TRexSPCASelector accepts tenet_aug_use_lars (LARS vs LASSO inner path)", {
  d <- local_fixture()
  M <- 2L; tFDR <- 0.3
  # tenet_aug_use_lars flows through the per-PC TENET_AUG sub-selector.
  ctrl_lasso <- trex_spca_control(K = 3L, max_dummy_multiplier = 3L,
                                  tenet_aug_use_lars = FALSE)
  ctrl_lars  <- trex_spca_control(K = 3L, max_dummy_multiplier = 3L,
                                  tenet_aug_use_lars = TRUE)
  expect_false(ctrl_lasso$tenet_aug_use_lars)
  expect_true(ctrl_lars$tenet_aug_use_lars)
  expect_no_error(
    r1 <- trex_spca_selector(d$X, spca_control = modifyList(ctrl_lasso, list(tFDR = tFDR, M = M, seed = 1L)))$select())
  expect_no_error(
    r2 <- trex_spca_selector(d$X, spca_control = modifyList(ctrl_lars, list(tFDR = tFDR, M = M, seed = 1L)))$select())
  expect_equal(dim(r1$V), c(d$p, M))
  expect_equal(dim(r2$V), c(d$p, M))
})


# =============================================================================
# Memory-mapped X: the file is centered in
# place during select() and restored; results equal the in-memory path.
# =============================================================================

test_that("TRexSPCASelector on a read-write mmap_matrix equals the in-memory selection", {
  set.seed(61)
  n <- 60; p <- 25
  X <- matrix(rnorm(n * p), n, p)
  X[, 1:3] <- X[, 1:3] + matrix(rnorm(n), n, 3) * 3
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  rw <- mem_matrix_from(X, f)
  X0 <- X + 0

  a <- trex_spca_selector(X, trex_spca_control(tFDR = 0.2, seed = 5)); a$select()
  b <- trex_spca_selector(rw, trex_spca_control(tFDR = 0.2, seed = 5)); b$select()
  expect_identical(b$active_sets, a$active_sets)
  expect_identical(b$adjusted_explained_variance, a$adjusted_explained_variance)
  expect_identical(b$V, a$V)
  expect_equal(as.matrix(rw), X0, tolerance = 1e-12)   # restored in the file
  expect_equal(X, X0, tolerance = 1e-12)               # and in memory
})


# =============================================================================
# The state of the selector before select()
# =============================================================================

test_that("the fields of the SPCA selector are empty before select(), as get_result() gives them", {
  fx <- local_fixture()
  spca <- trex_spca_selector(fx$X + 0, spca_control = modifyList(ctrl, list(tFDR = tFDR, M = M, seed = 1L)))
  before <- spca$get_result()
  fields <- c("Z", "V", "active_sets", "adjusted_explained_variance", "cumulative_explained_variance",
              "mean_FDP_hat", "sd_FDP_hat")
  expect_named(before, fields)
  for (name in fields) {
    expect_identical(spca[[name]], before[[name]], info = name)
  }
  expect_identical(dim(spca$Z), c(0L, 0L))
  expect_identical(dim(spca$V), c(0L, 0L))
  expect_identical(spca$active_sets, list())
  expect_identical(spca$adjusted_explained_variance, numeric(0))
  expect_identical(spca$cumulative_explained_variance, numeric(0))
  expect_identical(spca$mean_FDP_hat, numeric(0))
  expect_identical(spca$sd_FDP_hat, numeric(0))

  spca$select()
  result <- spca$get_result()
  for (name in fields) {
    expect_identical(spca[[name]], result[[name]], info = name)
  }
  expect_identical(dim(spca$Z), c(fx$n, M))
})


# =============================================================================
# The jackknife of the FDP estimate of each component: mean_FDP_hat and sd_FDP_hat.
# The dummy draws differ between the standard libraries, so no test asks a component
# for a selection or for an empty one. Every component is checked in the branch it takes.
# =============================================================================

# The two vectors of a finished run with M components. A component without a selection has 0 in both.
# One with a selection has a mean in [0, 1] and a standard error that is not negative.
.expect_component_numbers <- function(sel, M, info) {
  result <- sel$get_result()
  for (field in c("mean_FDP_hat", "sd_FDP_hat")) {
    expect_type(sel[[field]], "double")
    expect_null(dim(sel[[field]]))
    expect_length(sel[[field]], M)
    # The result carries the vector of the field
    expect_identical(result[[field]], sel[[field]], info = paste(info, field))
  }
  for (m in seq_len(M)) {
    at <- paste(info, "component", m)
    if (length(sel$active_sets[[m]]) == 0L) {
      expect_identical(c(sel$mean_FDP_hat[m], sel$sd_FDP_hat[m]), c(0, 0), info = at)
    } else {
      expect_true(is.finite(sel$mean_FDP_hat[m]) && is.finite(sel$sd_FDP_hat[m]), info = at)
      expect_true(sel$mean_FDP_hat[m] >= 0 && sel$mean_FDP_hat[m] <= 1, info = at)
      expect_true(sel$sd_FDP_hat[m] >= 0, info = at)
    }
  }
}

test_that("TRexSPCASelector reports mean_FDP_hat and sd_FDP_hat of each component", {
  # Two factors of three variables each among twenty variables
  set.seed(12)
  n <- 60
  p <- 20
  X <- matrix(rnorm(n * p), n, p)
  X[, 1:3] <- X[, 1:3] + 3 * rnorm(n)
  X[, 4:6] <- X[, 4:6] + 2 * rnorm(n)
  # The target 0.2 makes a selection likely for a component, and the target 0 an empty one
  for (target in c(0.2, 0)) {
    for (seed in 1:3) {
      at <- paste("tFDR", target, "seed", seed)
      sel <- trex_spca_selector(X + 0, trex_spca_control(tFDR = target, M = 2, K = 8, lambda2 = 0.05, seed = seed))
      expect_identical(warning_texts(sel$select()), character(), info = at)
      .expect_component_numbers(sel, 2L, at)
    }
  }
})

test_that("TRexSPCASelector: a component with an empty active set has mean_FDP_hat 0 and sd_FDP_hat 0", {
  # The rule holds for every component, whatever is selected. The low targets make empty active sets likely
  for (target in c(0, 0.05, 0.2)) {
    d <- local_fixture()
    sel <- trex_spca_selector(d$X, spca_control = modifyList(ctrl, list(tFDR = target, M = 3L, seed = 1L)))
    expect_identical(warning_texts(sel$select()), character(), info = paste("tFDR", target))
    .expect_component_numbers(sel, 3L, paste("tFDR", target))
  }
})

test_that("mean_FDP_hat and sd_FDP_hat of the SPCA selector are read-only", {
  d <- local_fixture()
  sel <- trex_spca_selector(d$X + 0, spca_control = modifyList(ctrl, list(tFDR = tFDR, M = M, seed = 1L)))
  expect_error(sel$mean_FDP_hat <- 1, "TRexSPCASelector: mean_FDP_hat is read-only.", fixed = TRUE)
  expect_error(sel$sd_FDP_hat <- 1, "TRexSPCASelector: sd_FDP_hat is read-only.", fixed = TRUE)
})
