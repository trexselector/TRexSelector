# =======================================================================================
# TRexSelector core - Unit tests
# =======================================================================================

test_that("TRexSelector correctly guards against invalid backend parameters", {
  n <- 50
  p <- 10
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  # tFDR bounds constraints ([0, 1])
  expect_error(
    trex_selector(X, y, trex_control(tFDR = -0.1, verbose = FALSE)),
    "tFDR must be in"
  )
  expect_error(
    trex_selector(X, y, trex_control(tFDR = 1.5, verbose = FALSE)),
    "tFDR must be in"
  )


  # K value checks
  expect_error(
    trex_selector(X, y, trex_control = trex_control(K = 1, verbose = FALSE)),
    "K must be >= 2"
  )


  # Invalid selector solver enum matching
  expect_error(
    trex_selector(X, y, trex_control = trex_control(solver_type = "INVALID_METHOD", verbose = FALSE)),
    "solver_type must be one of"
  )


  # Invalid LLoop strategy enum matching
  expect_error(
    trex_selector(X, y,
                  trex_control = trex_control(lloop_strategy = "INVALID", verbose = FALSE)),
    "lloop_strategy must be one of"
  )

  # max_dummy_multiplier
  expect_error(
    trex_selector(X, y, trex_control = trex_control(max_dummy_multiplier = 0, verbose = FALSE)),
    "max_dummy_multiplier must be >= 1. Got: 0"
  )
})


test_that("TRexSelector handles concurrent execution properly (OpenMP)", {
  n <- 50
  p <- 10
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  # Ensure the object can be created and bound appropriately with concurrency settings
  selector_openmp <- expect_no_error(
    trex_selector(X, y,
                  trex_control = trex_control(parallel_rnd_experiments = TRUE, max_outer_threads = 2, verbose = FALSE))
  )

  # Run the algorithm targeting out threaded branches in C++ and falls back cleanly
  # if openMP is disabled.
  res_openmp <- expect_no_error(selector_openmp$select())

  expect_type(res_openmp, "environment")
  expect_true("selected_indices" %in% names(res_openmp))
})


test_that("a seeded selector selects the same variables whatever the thread options", {
  set.seed(7)
  n <- 80
  p <- 30
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1] * 3 - X[, 2] * 2 + rnorm(n))
  run <- function(ctrl) {
    sel <- trex_selector(X, y, trex_control = modifyList(ctrl, list(seed = 11, verbose = FALSE)))
    sel$select()
    sel$selected_indices
  }
  serial   <- run(trex_control(K = 4))
  parallel <- run(trex_control(K = 4, parallel_rnd_experiments = TRUE, max_outer_threads = 2))
  budget   <- run(trex_control(K = 4, max_inner_threads = 2))
  both     <- run(trex_control(K = 4, parallel_rnd_experiments = TRUE, max_outer_threads = 2,
                               max_inner_threads = 2))
  expect_identical(parallel, serial)
  expect_identical(budget, serial)
  expect_identical(both, serial)

  # use_openmp was renamed parallel_rnd_experiments
  expect_error(trex_control(use_openmp = TRUE), "unused argument")
})


test_that("TRexSelector supports memory mapping workflow correctly", {
  n <- 50
  p <- 10
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  # Activate the memmap_manager_ branch deeply embedded in the backend utilities
  selector_mmap <- expect_no_error(
    trex_selector(X, y, trex_control = trex_control(use_memory_mapping = TRUE, verbose = FALSE))
  )

  # Validate the full data stream workflow holds mapping pointers open effectively
  res_mmap <- expect_no_error(selector_mmap$select())

  expect_type(res_mmap, "environment")
  expect_true("selected_indices" %in% names(res_mmap))
})


test_that("TRexSelector correctly guards against edge-case hyperparameter inputs", {

  n <- 50
  p <- 10
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  # opt_thresh bounds constraints ([0, 1])
  expect_error(
    trex_selector(X, y, trex_control = trex_control(opt_thresh = -0.5, verbose = FALSE)),
    "opt_thresh"
  )
  expect_error(
    trex_selector(X, y, trex_control = trex_control(opt_thresh = 1.5, verbose = FALSE)),
    "opt_thresh"
  )

  # tloop_max_stagnant_steps is at least 1
  expect_error(
    trex_selector(X, y, trex_control = trex_control(tloop_max_stagnant_steps = -1, verbose = FALSE)),
    "tloop_max_stagnant_steps"
  )
  expect_error(trex_control(tloop_max_stagnant_steps = 0), "tloop_max_stagnant_steps must be >= 1. Got: 0",
               fixed = TRUE)
  # a hand-built control reaches the check of the core
  expect_error(
    trex_selector(X, y, trex_control = modifyList(list(tloop_max_stagnant_steps = 0), list(verbose = FALSE))),
    "tloop_max_stagnant_steps must be >= 1. Got: 0", fixed = TRUE
  )
  expect_silent(trex_control(tloop_max_stagnant_steps = 1))

  # The thread options are whole numbers of at least 1 (there is no "every core" value)
  expect_error(
    trex_selector(X, y, trex_control = trex_control(max_outer_threads = -1, verbose = FALSE)),
    "max_outer_threads"
  )
  expect_error(
    trex_selector(X, y, trex_control = trex_control(max_inner_threads = -1, verbose = FALSE)),
    "max_inner_threads"
  )
  expect_error(trex_control(max_outer_threads = 0), "max_outer_threads")
  expect_error(trex_control(max_inner_threads = 0), "max_inner_threads")
  ctrl_bad <- trex_control()
  ctrl_bad$max_outer_threads <- 0   # bypass the R check: the backend rejects it too
  expect_error(trex_selector(X, y, trex_control = modifyList(ctrl_bad, list(verbose = FALSE))), "max_outer_threads")

  # lambda2 (ENET constraint) and rho_afs (AFS constraint) bounds
  expect_error(
    trex_selector(X, y, trex_control = trex_control(lambda2 = -0.1, verbose = FALSE)),
    "lambda2"
  )
  expect_error(
    trex_selector(X, y, trex_control = trex_control(rho_afs = -0.5, verbose = FALSE)),
    "rho_afs"
  )

  # ncgmp_variant valid types (assumed boolean / specific int)
  expect_error(
    trex_selector(X, y, trex_control = trex_control(ncgmp_variant = 5, verbose = FALSE)),
    "ncgmp_variant"
  )

  # Explicitly unsupported solver variants
  expect_error(
    trex_selector(X, y, trex_control = trex_control(solver_type = "UNKNOWN_SOLVER", verbose = FALSE)),
    "solver_type must be one of"
  )
})

# =======================================================================================
# trex_dummy_distribution() — structural tests
# =======================================================================================

test_that("trex_dummy_distribution returns correct list structure for Normal (default)", {
  d <- trex_dummy_distribution()
  expect_type(d, "list")
  expect_equal(d$type, "NORMAL")
  expect_null(d$df)
})

test_that("trex_dummy_distribution returns correct list structure for StudentT", {
  d <- trex_dummy_distribution("STUDENT_T", df = 3)
  expect_equal(d$type, "STUDENT_T")
  expect_equal(d$df, 3)
})

test_that("trex_dummy_distribution returns correct list structure for Uniform", {
  d <- trex_dummy_distribution("Uniform", a = 2.0)
  expect_equal(d$type, "UNIFORM")
  expect_equal(d$a, 2.0)
})

test_that("trex_dummy_distribution rejects unknown type", {
  expect_error(trex_dummy_distribution("GaussianMixture"), "type must be one of")
})

test_that("trex_dummy_distribution passes the Mammen probabilities on", {
  d <- trex_dummy_distribution("Mammen", p1 = 0.7, p2 = 0.3)
  expect_equal(d$type, "MAMMEN")
  expect_equal(d$p1, 0.7)
  expect_equal(d$p2, 0.3)
  expect_null(trex_dummy_distribution("Mammen")$p1)
})

test_that("trex_control includes dummy_distribution field", {
  ctrl <- trex_control()
  expect_true("dummy_distribution" %in% names(ctrl))
  expect_equal(ctrl$dummy_distribution$type, "NORMAL")
})

test_that("trex_control passes custom dummy_distribution through", {
  ctrl <- trex_control(dummy_distribution = trex_dummy_distribution("Rademacher"))
  expect_equal(ctrl$dummy_distribution$type, "RADEMACHER")
})

# =======================================================================================
# trex_dummy_distribution() — integration tests (TRex actually runs). Each takes
# about 10 ms, so they run everywhere: no skip_on_cran(), which also skipped
# them under plain test_dir() / R CMD check (NOT_CRAN unset).
# =======================================================================================

test_that("TRexSelector runs with Rademacher dummy distribution", {
  set.seed(1)
  n <- 60; p <- 12
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] + X[, 2] + rnorm(n)
  sel <- trex_selector(X, y,
                       trex_control = trex_control(tFDR = 0.2,
                         K = 5,
                         dummy_distribution = trex_dummy_distribution("Rademacher")
                       , verbose = FALSE))
  result <- sel$select()
  expect_type(result$selected_var, "logical")
  expect_length(result$selected_var, p)
})

test_that("the Mammen probabilities reach the dummy draw", {
  set.seed(3)
  n <- 60; p <- 12
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] + X[, 2] + rnorm(n)
  run <- function(...) {
    sel <- trex_selector(X + 0, y,
                         trex_control = trex_control(tFDR = 0.2,
                           K = 5,
                           dummy_distribution = trex_dummy_distribution("Mammen", ...)
                         , seed = 11, verbose = FALSE))
    sel$select()
    sel$Phi_mat
  }
  golden <- (sqrt(5) + 1) / (2 * sqrt(5))
  # the defaults of the core are the golden-ratio probabilities
  expect_identical(run(), run(p1 = golden, p2 = 1 - golden))
  # other probabilities draw other dummies
  expect_false(identical(run(), run(p1 = 0.5, p2 = 0.5)))
})

test_that("the sparse Rademacher dummies run with the default s = 0.1", {
  set.seed(4)
  n <- 60; p <- 12
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] + X[, 2] + rnorm(n)
  run <- function(...) {
    sel <- trex_selector(X + 0, y,
                         trex_control = trex_control(tFDR = 0.2,
                           K = 5,
                           dummy_distribution = trex_dummy_distribution("CONSTRAINED_SPARSE_RADEMACHER", ...)
                         , seed = 11, verbose = FALSE))
    sel$select()
    sel$Phi_mat
  }
  expect_identical(run(), run(s = 0.1))
})

# =======================================================================================
# The errors of the data normalizer count rows and columns from 1 in R.
# =======================================================================================

test_that("a constant column is named by its R position", {
  set.seed(5)
  n <- 40; p <- 12
  X <- matrix(rnorm(n * p), n, p)
  X[, 5] <- 1
  y <- rnorm(n)
  msg <- tryCatch(trex_selector(X + 0, y, trex_control(verbose = FALSE)), error = conditionMessage)
  expect_match(msg, "column 5 of X is constant", fixed = TRUE)
  expect_false(grepl("0-based", msg, fixed = TRUE))
  expect_match(msg, "scaling_mode = \"NONE\"", fixed = TRUE)
  expect_error(trex_normalize_design(X, y), "column 5 of X is constant", fixed = TRUE)
  X[, 5] <- 0
  expect_error(trex_selector(X + 0, y, trex_control = trex_control(scaling_mode = "NONE", verbose = FALSE)),
               "column 5 of X has L2 norm", fixed = TRUE)
})

test_that("an entry that is not finite is named by its R position", {
  set.seed(6)
  n <- 40; p <- 12
  X <- matrix(rnorm(n * p), n, p)
  X[3, 7] <- NA
  y <- rnorm(n)
  msg <- tryCatch(trex_selector(X + 0, y, trex_control(verbose = FALSE)), error = conditionMessage)
  expect_match(msg, "X[3, 7] is not finite", fixed = TRUE)
  expect_match(msg, "impute column 7 before", fixed = TRUE)
  expect_false(grepl("0-based", msg, fixed = TRUE))
  expect_error(trex_da_selector(X + 0, y, trex_da_control(verbose = FALSE)), "X[3, 7] is not finite", fixed = TRUE)
})

test_that("an error without a position passes unchanged", {
  set.seed(7)
  X <- matrix(rnorm(40 * 12), 40, 12)
  expect_error(trex_selector(X, rnorm(40),
                             trex_control(tFDR = 2, verbose = FALSE)), "TRexSelector: tFDR must be in [0, 1]. Got: 2",
               fixed = TRUE)
})

test_that("TRexSelector runs with StudentT dummy distribution (df=3)", {
  set.seed(2)
  n <- 60; p <- 12
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] + X[, 2] + rnorm(n)
  sel <- trex_selector(X, y,
                       trex_control = trex_control(tFDR = 0.2,
                         K = 5,
                         dummy_distribution = trex_dummy_distribution("STUDENT_T", df = 3)
                       , verbose = FALSE))
  result <- sel$select()
  expect_type(result$selected_var, "logical")
  expect_length(result$selected_var, p)
})


test_that("every selector refuses a control list with a field that the package does not know", {
  set.seed(3)
  X <- matrix(rnorm(40 * 6), 40, 6)
  y <- X[, 1] + rnorm(40)
  refused <- function(field, function_name) {
    paste0(function_name, ": the list has the field '", field,
           "', which the package does not know. Build the list with ", function_name, "().")
  }
  # An old name in a list built by hand
  control <- trex_control(K = 5)
  control$opt_threshold <- 0.5
  expect_error(trex_selector(X + 0, y, trex_control = modifyList(control, list(verbose = FALSE))),
               refused("opt_threshold", "trex_control"), fixed = TRUE)
  control <- trex_control(K = 5, dummy_distribution = c(trex_dummy_distribution(), list(sd = 2)))
  expect_error(trex_selector(X + 0, y, trex_control = modifyList(control, list(verbose = FALSE))),
               refused("sd", "trex_dummy_distribution"), fixed = TRUE)
  da <- trex_da_control(K = 5)
  da$cor_coef <- 0.5
  expect_error(trex_da_selector(X + 0, y, da_control = modifyList(da, list(verbose = FALSE))),
               refused("cor_coef", "trex_da_control"), fixed = TRUE)
  gvs <- trex_gvs_control()
  gvs$lambda_2 <- 1
  expect_error(trex_gvs_selector(X + 0, y, gvs_control = modifyList(gvs, list(verbose = FALSE))),
               refused("lambda_2", "trex_gvs_control"), fixed = TRUE)
  screening <- trex_screening_control(K = 5)
  screening$trex_method <- "TREX"
  expect_error(trex_screening_selector(X + 0, y, screening_control = modifyList(screening, list(verbose = FALSE))),
               refused("trex_method", "trex_screening_control"), fixed = TRUE)
  tikhonov <- trex_tikhonov_control(tikhonov_K = diag(6))
  tikhonov$lambda_2 <- 1
  expect_error(trex_tikhonov_selector(X + 0, y, tikhonov_control = modifyList(tikhonov, list(verbose = FALSE))),
               refused("lambda_2", "trex_tikhonov_control"), fixed = TRUE)
  spca <- trex_spca_control(K = 3L, max_dummy_multiplier = 2L)
  spca$mode <- "ACTIVE_SET"
  expect_error({
    selector <- trex_spca_selector(X + 0, spca_control = modifyList(spca, list(tFDR = 0.2, M = 1)))
    selector$select()
  }, refused("mode", "trex_spca_control"), fixed = TRUE)
  biobank <- trex_biobank_screening_control(K = 5)
  biobank$lower_bound <- 0.1
  expect_error({
    selector <- trex_biobank_screening_selector(X + 0, cbind(y, -y),
                                                biobank_screening_control = biobank)
    selector$select()
  }, refused("lower_bound", "trex_biobank_screening_control"), fixed = TRUE)
})


# =======================================================================================
# The jackknife of the FDP estimate over the K random experiments: mean_FDP_hat and
# sd_FDP_hat. The dummy draws differ between the standard libraries, so no test asks a
# run for a selection or for an empty one. Every run is checked in the branch it takes.
# =======================================================================================

# Two strong variables among twelve
.jackknife_data <- function() {
  set.seed(8)
  X <- matrix(rnorm(60 * 12), 60, 12)
  list(X = X, y = X[, 1] * 3 + X[, 2] * 2 + rnorm(60))
}

# The selectors that compute the two numbers, each with a short seeded run
.jackknife_selectors <- list(
  TRexSelector = function(d, tFDR = 0.2, seed = 2, ...) {
    trex_selector(d$X + 0, d$y, trex_control(tFDR = tFDR, K = 8, seed = seed, verbose = FALSE, ...))
  },
  TRexGVSSelector = function(d, tFDR = 0.2, seed = 2) {
    trex_gvs_selector(d$X + 0, d$y, trex_gvs_control(tFDR = tFDR, K = 8, lambda2 = 1, seed = seed, verbose = FALSE))
  },
  TRexTikhonovSelector = function(d, tFDR = 0.2, seed = 2) {
    trex_tikhonov_selector(d$X + 0, d$y, trex_tikhonov_control(tFDR = tFDR, tikhonov_K = diag(12), lambda2 = 1,
                                                              K = 8, seed = seed, verbose = FALSE))
  }
)

# The two numbers of a finished run. Without a selection both are 0. With one the mean lies in [0, 1]
# and the standard error is not negative. The result carries the numbers of the fields.
.expect_jackknife_numbers <- function(selector, info) {
  result <- selector$get_result()
  for (field in c("mean_FDP_hat", "sd_FDP_hat")) {
    expect_type(selector[[field]], "double")
    expect_length(selector[[field]], 1L)
    expect_identical(result[[field]], selector[[field]], info = paste(info, field))
  }
  if (length(selector$selected_indices) == 0L) {
    expect_identical(c(selector$mean_FDP_hat, selector$sd_FDP_hat), c(0, 0), info = info)
  } else {
    expect_true(is.finite(selector$mean_FDP_hat) && is.finite(selector$sd_FDP_hat), info = info)
    expect_true(selector$mean_FDP_hat >= 0 && selector$mean_FDP_hat <= 1, info = info)
    expect_true(selector$sd_FDP_hat >= 0, info = info)
  }
}

test_that("mean_FDP_hat and sd_FDP_hat are NaN before select() and numbers of the run after it", {
  d <- .jackknife_data()
  for (cls in names(.jackknife_selectors)) {
    # The target 0.2 makes a selection likely, and the target 0 an empty one
    for (target in c(0.2, 0)) {
      for (seed in 1:3) {
        at <- paste(cls, "tFDR", target, "seed", seed)
        selector <- .jackknife_selectors[[cls]](d, tFDR = target, seed = seed)
        expect_true(is.nan(selector$mean_FDP_hat), info = at)
        expect_true(is.nan(selector$sd_FDP_hat), info = at)
        expect_identical(warning_texts(selector$select()), character(), info = at)
        .expect_jackknife_numbers(selector, at)
      }
    }
  }
})

test_that("a seeded run gives the same mean_FDP_hat and sd_FDP_hat whatever the thread options", {
  d <- .jackknife_data()
  numbers <- function(...) {
    selector <- .jackknife_selectors$TRexSelector(d, ...)
    selector$select()
    c(selector$mean_FDP_hat, selector$sd_FDP_hat)
  }
  serial <- numbers()
  expect_true(all(is.finite(serial)))
  expect_identical(numbers(), serial)
  expect_identical(numbers(parallel_rnd_experiments = TRUE, max_outer_threads = 2), serial)
})

test_that("mean_FDP_hat and sd_FDP_hat are 0 for a run without a selection on a response without signal", {
  # A low target on noise makes an empty selection likely
  set.seed(9)
  X <- matrix(rnorm(100 * 40), 100, 40)
  y <- rnorm(100)
  for (seed in 1:5) {
    selector <- trex_selector(X + 0, y, trex_control(tFDR = 0.05, K = 8, seed = seed, verbose = FALSE))
    expect_identical(warning_texts(selector$select()), character(), info = paste("seed", seed))
    .expect_jackknife_numbers(selector, paste("seed", seed))
  }
})

test_that("T-Rex+DA computes mean_FDP_hat and sd_FDP_hat at its selected cell, for BT and for AR1", {
  # An AR(1) design with three strong variables far apart
  set.seed(10)
  n <- 80
  p <- 30
  rho <- 0.5
  X <- matrix(0, n, p)
  X[, 1] <- rnorm(n)
  for (j in 2:p) X[, j] <- rho * X[, j - 1] + sqrt(1 - rho^2) * rnorm(n)
  y <- as.numeric(3 * (X[, 5] + X[, 15] + X[, 25]) + rnorm(n))
  # AR1 with a supplied coefficient above rho_thresh_da, so its windows hold neighbors
  controls <- list(
    BT = function(target, seed) trex_da_control(tFDR = target, K = 8, seed = seed, verbose = FALSE),
    AR1 = function(target, seed) {
      trex_da_control(tFDR = target, K = 8, da_method = "AR1", corr_coef = rho, seed = seed, verbose = FALSE)
    }
  )
  expect_gt(controls$AR1(0.2, 1)$corr_coef, controls$AR1(0.2, 1)$rho_thresh_da)
  for (method in names(controls)) {
    # The target 0.2 makes a selection likely, and the target 0 an empty one
    for (target in c(0.2, 0)) {
      for (seed in 1:3) {
        at <- paste(method, "tFDR", target, "seed", seed)
        selector <- trex_da_selector(X + 0, y, controls[[method]](target, seed))
        expect_true(is.nan(selector$mean_FDP_hat), info = at)
        expect_true(is.nan(selector$sd_FDP_hat), info = at)
        expect_identical(warning_texts(selector$select()), character(), info = at)
        expect_identical(selector$da_method_used, method, info = at)
        .expect_jackknife_numbers(selector, at)
      }
    }
  }
})

test_that("T-Rex+Screening reports NaN for mean_FDP_hat and sd_FDP_hat after a run", {
  d <- .jackknife_data()
  selector <- trex_screening_selector(d$X + 0, d$y, trex_screening_control(K = 8, seed = 2, verbose = FALSE))
  expect_identical(warning_texts(selector$select()), character())
  expect_false(selector$can_select())
  result <- selector$get_result()
  for (field in c("mean_FDP_hat", "sd_FDP_hat")) {
    expect_true(is.nan(selector[[field]]), info = field)
    expect_true(is.nan(result[[field]]), info = field)
  }
})

test_that("mean_FDP_hat and sd_FDP_hat are read-only", {
  d <- .jackknife_data()
  for (cls in names(.jackknife_selectors)) {
    selector <- .jackknife_selectors[[cls]](d)
    expect_error(selector$mean_FDP_hat <- 1, paste0(cls, ": mean_FDP_hat is read-only."), fixed = TRUE)
    expect_error(selector$sd_FDP_hat <- 1, paste0(cls, ": sd_FDP_hat is read-only."), fixed = TRUE)
  }
})
