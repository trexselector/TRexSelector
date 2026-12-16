# =======================================================================================
# Unit tests for the R6 class TRexSelector, focusing on active bindings and getters.
# =======================================================================================

test_that("TRexSelector active bindings enforce read-only protection", {
  n <- 50
  p <- 10
  set.seed(42)
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  selector <- trex_selector(X, y, trex_control(verbose = FALSE))

  # Try to assign to an active binding (which should fail)
  expect_error(
    selector$v_thresh <- 0.5,
    "v_thresh is read-only"
  )
  expect_error(
    selector$selected_var <- c(TRUE, FALSE),
    "selected_var is read-only"
  )
  expect_error(
    selector$FDP_hat_mat <- matrix(0),
    "FDP_hat_mat is read-only"
  )
  expect_error(
    selector$.ptr <- NULL,
    ".ptr is read-only"
  )
})


test_that("TRexSelector active bindings return expected data types post-selection", {
  n <- 50
  p <- 10
  set.seed(42)
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  selector <- trex_selector(X, y, trex_control = trex_control(K = 3, verbose = FALSE))

  # Before execution, properties may understandably be empty or matrix of 0
  # We invoke the algorithm directly
  selector$select()

  # Check vector state returns
  expect_type(selector$selected_indices, "integer")
  expect_type(selector$selected_var, "logical")
  expect_length(selector$selected_var, p)

  # Check numeric values
  expect_type(selector$v_thresh, "double")
  expect_type(selector$T_stop, "integer")
  expect_type(selector$dummy_multiplier_L, "integer")
  expect_type(selector$y_mean, "double")

  # Check vector distributions
  expect_type(selector$X_means, "double")
  expect_length(selector$X_means, p)

  # Check the large matrix returns
  expect_true(is.matrix(selector$FDP_hat_mat))
  expect_true(is.matrix(selector$Phi_mat))

})


test_that("TRexSelector selected_indices are 1-based and in [1, p]", {
  n <- 50
  p <- 10
  set.seed(42)
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  selector <- trex_selector(X, y, trex_control = trex_control(K = 3, verbose = FALSE))
  selector$select()

  idx <- selector$selected_indices
  expect_type(idx, "integer")
  expect_true(all(idx >= 1L & idx <= p))
})


test_that("TRexSelector selected_var and selected_indices are consistent", {
  n <- 50
  p <- 10
  set.seed(42)
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  selector <- trex_selector(X, y, trex_control = trex_control(K = 3, verbose = FALSE))
  selector$select()

  idx <- selector$selected_indices
  sv  <- selector$selected_var

  # selected_var has one entry per predictor
  expect_length(sv, p)
  # selected_indices == which(selected_var) (both 1-based)
  expect_equal(sort(idx), which(sv))
})


test_that("TRexSelector phi_prime is at most 1 with length p", {
  n <- 50
  p <- 10
  set.seed(42)
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  selector <- trex_selector(X, y, trex_control = trex_control(K = 3, verbose = FALSE))
  selector$select()

  phi_p <- selector$Phi_prime
  expect_length(phi_p, p)
  expect_true(all(phi_p <= 1.0))  # capped at 1, may be negative
})


test_that("TRexSelector phi_mat has T_stop rows and p columns", {
  n <- 50
  p <- 10
  set.seed(42)
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  selector <- trex_selector(X, y, trex_control = trex_control(K = 3, verbose = FALSE))
  selector$select()

  ts <- selector$T_stop
  pm <- selector$Phi_mat
  if (ts > 0L) {
    expect_equal(nrow(pm), ts)
    expect_equal(ncol(pm), p)
  }
})


test_that("TRexSelector multiple solver methods return 1-based indices consistent with selected_var", {
  n <- 100
  p <- 30
  set.seed(42)
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 5] * 4.0 + X[, 15] * (-2.5) + rnorm(n)

  for (method in c("TLARS", "TLASSO", "TOMP")) {
    sel <- trex_selector(X, y,
                         trex_control = trex_control(K = 20, solver_type = method, verbose = FALSE))
    sel$select()

    idx <- sel$selected_indices
    sv  <- sel$selected_var

    expect_type(idx, "integer")
    expect_length(sv, p)

    expect_true(all(idx >= 1L & idx <= p), label = paste(method, "1-based in [1,p]"))
    expect_equal(sort(idx), which(sv), label = paste(method, "consistency"))
  }
})


test_that("exchangeable tie-breaking is plumbed through for greedy solvers", {
  # Control defaults: the band is left to the selector (-1), floor 0.5.
  ctrl <- trex_control()
  expect_equal(ctrl$exch_tie_alpha, -1)
  expect_equal(ctrl$exch_tie_floor, 0.5)

  # A correlated cluster so the exchangeable tie set is non-trivial.
  n <- 100
  p <- 12
  set.seed(42)
  base <- rnorm(n)
  X <- matrix(rnorm(n * p), n, p)
  for (j in 1:4) X[, j] <- base + 0.3 * rnorm(n)
  y <- base * 3.0 + rnorm(n)

  # Seeded selector (dummies and tie-breaks) and an unconditional
  # expectation, so the expectation count of the suite does not depend on
  # whether this run happened to select anything.
  for (method in c("TOMP", "TAFS")) {
    sel <- trex_selector(
      X, y,
      trex_control = trex_control(tFDR = 0.2, K = 5, solver_type = method,
                               exch_tie_alpha = 0.25, exch_tie_floor = 0.5, seed = 1, verbose = FALSE)
    )
    sel$select()
    idx <- sel$selected_indices
    expect_true(all(idx >= 1L & idx <= p),
                label = paste(method, "tie-broken run in [1,p]"))
  }
})


# =============================================================================
# restore(): give X back before select()
# =============================================================================

test_that("TRexSelector$restore() gives X back before select(); select() then errors", {
  set.seed(51)
  n <- 50; p <- 30
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 2 + rnorm(n)
  X0 <- X + 0
  sel <- trex_selector(X, y, trex_control = trex_control(tFDR = 0.2, K = 5, verbose = FALSE))
  expect_false(isTRUE(all.equal(X, X0)))          # normalized in place at construction
  sel$restore()
  expect_equal(X, X0, tolerance = 1e-12)
  sel$restore()                                    # idempotent
  expect_equal(X, X0, tolerance = 1e-12)
  expect_error(sel$select(), "restore")
  # A fresh selector on the same matrix runs and restores X itself
  sel2 <- trex_selector(X, y, trex_control = trex_control(tFDR = 0.2, K = 5, verbose = FALSE))
  sel2$select()
  expect_equal(X, X0, tolerance = 1e-12)
  sel2$restore()                                   # no-op after select()
  expect_equal(X, X0, tolerance = 1e-12)
})

test_that("the derived selectors inherit restore()", {
  set.seed(52)
  n <- 40; p <- 20
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 2] * 2 + rnorm(n)
  X0 <- X + 0
  sel <- trex_screening_selector(X, y, trex_screening_control(seed = 3, verbose = FALSE))
  sel$restore()
  expect_equal(X, X0, tolerance = 1e-12)
  expect_error(sel$select(), "restore")
})

test_that("a selector runs once: a second select() is an error and the results stay", {
  set.seed(54)
  n <- 50; p <- 30
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 2 + rnorm(n)
  X0 <- X + 0
  sel <- trex_selector(X, y, trex_control = trex_control(tFDR = 0.2, K = 5, seed = 3, verbose = FALSE))
  sel$select()
  first <- sel$selected_indices
  expect_error(sel$select(), "has run already")
  expect_error(sel$select(), "has run already")     # and every later call
  expect_identical(sel$selected_indices, first)
  expect_equal(X, X0, tolerance = 1e-12)
  # A new selector on the same matrix repeats the run
  again <- trex_selector(X, y, trex_control = trex_control(tFDR = 0.2, K = 5, seed = 3, verbose = FALSE))
  again$select()
  expect_identical(again$selected_indices, first)
})

test_that("the derived selectors run once as well", {
  set.seed(55)
  n <- 60; p <- 20
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 2] * 2 + rnorm(n)
  X0 <- X + 0
  makers <- list(
    screening = function() trex_screening_selector(X, y, trex_screening_control(seed = 3, verbose = FALSE)),
    da = function() trex_da_selector(X, y,
                                     da_control = trex_da_control(tFDR = 0.2, K = 5, seed = 3, verbose = FALSE)),
    gvs = function() trex_gvs_selector(X, y,
                                       gvs_control = trex_gvs_control(tFDR = 0.2, lambda2 = 1, K = 5, seed = 3,
                                                                      verbose = FALSE)),
    tikhonov = function() trex_tikhonov_selector(X, y,
                                                 tikhonov_control = trex_tikhonov_control(tFDR = 0.2,
                                                                                          tikhonov_K = diag(p),
                                                                                          lambda2 = 1, K = 5, seed = 3,
                                                                                          verbose = FALSE))
  )
  for (name in names(makers)) {
    sel <- makers[[name]]()
    sel$select()
    expect_error(sel$select(), "has run already", info = name)
    expect_equal(X, X0, tolerance = 1e-12, info = name)
  }
})

test_that("a target FDR that is not a number is refused", {
  set.seed(56)
  X <- matrix(rnorm(40 * 10), 40, 10)
  y <- X[, 1] + rnorm(40)
  expect_error(trex_selector(X, y, trex_control(tFDR = NaN, verbose = FALSE)), "tFDR must be in \\[0, 1\\]")
})

test_that("the selector control getters and num_dummies are exposed", {
  set.seed(53)
  n <- 40; p <- 20
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 2 + rnorm(n)
  sel <- trex_selector(X, y,
                       trex_control = trex_control(tFDR = 0.2, K = 5, max_dummy_multiplier = 2, verbose = FALSE))
  expect_equal(sel$tFDR, 0.2)
  expect_identical(sel$K, 5L)
  expect_identical(sel$max_dummy_multiplier, 2L)
  expect_type(sel$use_max_T_stop, "logical")
  expect_type(sel$tloop_stagnation_stop, "logical")
  sel$select()
  expect_identical(sel$num_selected, length(sel$selected_indices))
  expect_true(sel$num_dummies >= p)
})

test_that("SKIPL with a large budget warns only without the stagnation stop", {
  set.seed(42)
  X <- matrix(rnorm(50 * 10), 50, 10)
  y <- rnorm(50)
  warns <- function(strategy, multiplier, stop = NULL) {
    ctrl <- trex_control(solver_type = "TLARS", K = 3, lloop_strategy = strategy,
                         max_dummy_multiplier = multiplier, tloop_stagnation_stop = stop)
    out <- warning_texts(trex_selector(X, y, trex_control = modifyList(ctrl, list(verbose = FALSE)))$select())
    any(startsWith(out, "TRexSelector: lloop_strategy = SKIPL with max_dummy_multiplier >= 10"))
  }
  expect_true(warns("SKIPL", 10))
  expect_false(warns("SKIPL", 5))
  expect_false(warns("SKIPL", 20, TRUE))
  expect_false(warns("STANDARD", 20))
})


# =======================================================================================
# Solvers of the plain selector
# =======================================================================================

# Planted design: strong signal on the variables 1:5.
.planted_data <- function(n = 100, p = 20, data_seed = 42) {
  set.seed(data_seed)
  X <- matrix(rnorm(n * p), n, p)
  beta <- c(rep(5, 5), rep(0, p - 5))
  y <- as.vector(X %*% beta + rnorm(n))
  list(X = X, y = y, support = 1:5, p = p)
}


test_that("a solver of another selector is refused at construction, with the text of the C++ constructor", {
  # TIENET and TIENET_AUG need the groups of T-Rex+GVS, TIKNET the penalty matrix of T-Rex+Tikhonov. The base
  # selector, T-Rex+DA, T-Rex+Screening and the biobank screening refuse them, and X is not touched.
  d <- .planted_data(n = 50, p = 10)
  X0 <- d$X + 0
  text <- c(TIENET = "solver_type = TIENET needs a group assignment. Use TRexGVSSelector with gvs_type = IEN.",
            TIENET_AUG = "solver_type = TIENET_AUG needs a group assignment. Use TRexGVSSelector with gvs_type = IEN.",
            TIKNET = "solver_type = TIKNET needs a Tikhonov penalty matrix. Use TRexTikhonovSelector.")
  for (s in names(text)) {
    expect_error(trex_selector(d$X, d$y, trex_control(solver_type = s, K = 3, seed = 42, verbose = FALSE)),
                 paste0("TRexSelector: ", text[[s]]), fixed = TRUE)
    expect_error(trex_da_selector(d$X, d$y, trex_da_control(solver_type = s, K = 3, seed = 42, verbose = FALSE)),
                 paste0("TRexDASelector: ", text[[s]]), fixed = TRUE)
    expect_error(trex_screening_selector(d$X, d$y, trex_screening_control(solver_type = s, K = 3, seed = 42)),
                 paste0("TRexScreeningSelector: ", text[[s]]), fixed = TRUE)
    expect_error(trex_biobank_screening_selector(d$X, d$y,
                                                 trex_biobank_screening_control(solver_type = s, K = 3, seed = 42)),
                 paste0("TRexBiobankScreeningSelector: ", text[[s]]), fixed = TRUE)
  }
  expect_identical(d$X, X0)
})


test_that("TENET_AUG runs in the plain selector and matches TENET", {
  d <- .planted_data()

  run_with <- function(s) {
    selector <- trex_selector(d$X, d$y,
                              trex_control = trex_control(tFDR = 0.2, solver_type = s, K = 5, seed = 42,
                                                          verbose = FALSE))
    selector$select()
    selector$selected_var
  }

  sel_tenet <- run_with("TENET")
  sel_aug   <- run_with("TENET_AUG")

  # TENET_AUG is the row-augmented formulation of the same elastic-net
  # problem (proved equivalent for lambda2 >= 0): identical data and seed
  # must select identically.
  expect_identical(sel_aug, sel_tenet)
  expect_true(all(d$support %in% which(sel_aug)))
})


test_that("an error from inside the random experiments reaches R, and the design comes back", {
  # The trigger is an option that the solver checks and the selector does not: TAFS refuses a
  # shrinkage step of 0 when it is constructed inside the experiments. select() then ends with
  # the error of the solver, the design is given back at once and the selector is retired.
  d <- .planted_data(n = 50, p = 10)
  X <- d$X
  X0 <- X + 0

  sel <- trex_selector(X, d$y,
                       trex_control = trex_control(tFDR = 0.2, solver_type = "TAFS", rho_afs = 0, K = 5, seed = 4,
                                                   verbose = FALSE))
  expect_false(isTRUE(all.equal(X, X0)))          # standardized in place
  expect_error(sel$select(), "TAFS: rho_afs must be in (0, 1]. Got: 0", fixed = TRUE)
  expect_equal(X, X0, tolerance = 1e-12)          # given back
  expect_error(sel$select(), "can no longer run") # retired
})


test_that("the voting grid ends at the last point below one, as in the T-Rex paper", {
  # 0.5 in steps of 1/K, (K + 2i) / (2K) below 1: K = 20 gives 0.5 to 0.95, K = 5 gives 0.5, 0.7, 0.9. The
  # 1.x versions added 1 - eps for an even K through the rounding of seq(), the paper's grid stops below it.
  # v_thresh is a point of the grid, or exactly 1 for the empty selection.
  d <- .planted_data(n = 50, p = 10)
  for (K in c(20L, 5L)) {
    sel <- trex_selector(d$X + 0, d$y, trex_control = trex_control(tFDR = 0.2, K = K, seed = 4, verbose = FALSE))
    sel$select()
    grid <- as.numeric(sel$voting_grid)
    expect_identical(grid, (K + 2 * seq(0, (K - 1) %/% 2)) / (2 * K))
    expect_equal(ncol(sel$FDP_hat_mat), length(grid))
    expect_true(sel$v_thresh %in% grid || (sel$v_thresh == 1 && sel$T_star == 0))
  }
})


test_that("tFDR, seed and verbose are fields of every control, with the defaults of C++ and Python", {
  controls <- list(trex_control(), trex_da_control(), trex_gvs_control(), trex_screening_control(),
                   trex_tikhonov_control(tikhonov_K = diag(3)), trex_biobank_screening_control(), trex_spca_control())
  expect_identical(vapply(controls, `[[`, 1, "tFDR"), rep(0.1, 7))
  expect_identical(vapply(controls, `[[`, 1, "seed"), rep(-1, 7))
  expect_identical(vapply(controls, `[[`, TRUE, "verbose"), c(rep(TRUE, 5), FALSE, FALSE))
  # tFDR is the first argument of every control, seed and verbose are the last two
  for (fn in list(trex_control, trex_da_control, trex_gvs_control, trex_screening_control, trex_tikhonov_control,
                  trex_biobank_screening_control, trex_spca_control)) {
    arguments <- names(formals(fn))
    expect_identical(arguments[1L], "tFDR")
    expect_identical(tail(setdiff(arguments, "..."), 2L), c("seed", "verbose"))
  }
  # A call by position of 2.0.3 put a string, a flag or a matrix where tFDR stands now and stops
  expect_error(trex_control("TLASSO"), "tFDR must be in [0, 1]. Got: TLASSO", fixed = TRUE)
  expect_error(trex_da_control("AR1"), "tFDR must be in [0, 1]. Got: AR1", fixed = TRUE)
  expect_error(trex_gvs_control("IEN"), "tFDR must be in [0, 1]. Got: IEN", fixed = TRUE)
  expect_error(trex_screening_control(TRUE), "tFDR must be in [0, 1]. Got: TRUE", fixed = TRUE)
  expect_error(trex_spca_control("ACTIVE_SET"), "tFDR must be in [0, 1]. Got: ACTIVE_SET", fixed = TRUE)
  expect_error(trex_tikhonov_control(diag(2)), "tFDR must be in [0, 1]. Got: 1, 0, 0, 1", fixed = TRUE)
  expect_error(trex_control(seed = 1.5), "seed must be a whole number between -2147483647 and 2147483647. Got: 1.5",
               fixed = TRUE)
  # A seed is an int of C++
  for (seed in list(2^31, Inf, NA_real_)) {
    expect_error(trex_control(seed = seed), "seed must be a whole number between", fixed = TRUE)
  }
  expect_error(trex_control(verbose = NA), "verbose must be TRUE or FALSE.", fixed = TRUE)
})


test_that("a power rule prints one line per grid value, and its probes stay quiet", {
  data(Gauss_data, package = "TRexSelector", envir = environment())
  X <- Gauss_data$X[, 1:20] + 0
  y <- Gauss_data$y
  output <- capture.output(rule <- trex_gvs_lambda2_power_rule(X, y, trex_gvs_control(K = 3, seed = 1),
                                                               trex_lambda2_power_rule_control(grid = c(0, 1))))
  expect_identical(length(output), 2L)
  expect_match(output, "^\\[lambda2 power rule\\] grid point [12] / 2: lambda2 = ")
  quiet <- trex_gvs_control(K = 3, seed = 1, verbose = FALSE)
  expect_length(capture.output(rule <- trex_gvs_lambda2_power_rule(X, y, quiet,
                                                                   trex_lambda2_power_rule_control(grid = c(0, 1)))),
                0L)
})


test_that("a number in the place of the control is refused with the way of today", {
  data(Gauss_data, package = "TRexSelector", envir = environment())
  X <- Gauss_data$X + 0
  y <- Gauss_data$y
  expect_error(trex_selector(X, y, 0.05),
               paste("TRexSelector: trex_control must be a list from trex_control() or NULL. Got: 0.05.",
                     "The target tFDR, the seed and the output verbose are arguments of trex_control(), such as",
                     "trex_control(tFDR = 0.05)."), fixed = TRUE)
  expect_error(trex_da_selector(X, y, 0.05), "TRexDASelector: da_control must be a list", fixed = TRUE)
  expect_error(trex_gvs_selector(X, y, 0.05), "TRexGVSSelector: gvs_control must be a list", fixed = TRUE)
  expect_error(trex_screening_selector(X, y, 0.05), "TRexScreeningSelector: screening_control must be a list",
               fixed = TRUE)
  expect_error(trex_biobank_screening_selector(X, y, 0.05),
               "TRexBiobankScreeningSelector: biobank_screening_control must be a list", fixed = TRUE)
  expect_error(trex_spca_selector(X, 2), "TRexSPCASelector: spca_control must be a list", fixed = TRUE)
  expect_error(trex_tikhonov_selector(X, y, 0.05), "TRexTikhonovSelector: tikhonov_control must be a list",
               fixed = TRUE)
  expect_error(trex_tikhonov_selector(X, y, NULL), "tikhonov_control is required", fixed = TRUE)
  expect_error(trex_gvs_lambda2_power_rule(X, y, "a"), "gvs_control must be a list", fixed = TRUE)
  expect_error(trex_gvs_lambda2_power_rule(X, y, trex_gvs_control(), list(grid = 1)),
               "rule_control must be a list from trex_lambda2_power_rule_control() or NULL.", fixed = TRUE)
  expect_error(trex_lambda2_power_rule_control(knee_tolerance = c(1, 2)),
               "knee_tolerance must be a single number >= 0. Got: a numeric vector of length 2", fixed = TRUE)
})


test_that("$new() of 2.0.3 with a control of today keeps what the control sets", {
  data(Gauss_data, package = "TRexSelector", envir = environment())
  control <- trex_control(tFDR = 0.2, seed = 3, verbose = FALSE)
  texts <- with_old_names(warning_texts(old <- TRexSelector$new(Gauss_data$X + 0, Gauss_data$y,
                                                                 trex_control = control)))
  expect_identical(texts, "TRexSelector$new() is deprecated. Use trex_selector().")
  expect_identical(old$tFDR, 0.2)
  new <- trex_selector(Gauss_data$X + 0, Gauss_data$y, control)
  expect_identical(old$select()$selected_indices, new$select()$selected_indices)
  # The call shown on the help page of the class runs, also for T-Rex+SPCA without M
  texts <- with_old_names(warning_texts(spca <- TRexSPCASelector$new(Gauss_data$X + 0, spca_control = NULL)))
  expect_identical(texts, "TRexSPCASelector$new() is deprecated. Use trex_spca_selector().")
  expect_match(capture.output(print(spca))[1L], "M = 2, tFDR = 0.1", fixed = TRUE)
})


test_that("the power rules of 2.0.3 run by position and by name, and a mixed call keeps the seed of its control", {
  data(Gauss_data, package = "TRexSelector", envir = environment())
  X <- Gauss_data$X[, 1:15] + 0
  y <- Gauss_data$y
  control <- trex_gvs_control(K = 3, verbose = FALSE)
  rule <- trex_lambda2_power_rule_control(grid = c(0, 1))
  shape <- TRexSelector:::.old_names()$call_shapes$trex_gvs_lambda2_power_rule
  old_shape <- paste0(shape[["old"]], " is deprecated. Use ", shape[["new"]], ".")
  new <- trex_gvs_lambda2_power_rule(X, y, modifyList(control, list(tFDR = 0.2, seed = 5)), rule)
  # By position, with the base control NULL in its place, as in 2.0.3
  texts <- with_old_names(warning_texts(by_position <- trex_gvs_lambda2_power_rule(X, y, 0.2, control, NULL, 5,
                                                                                    c(0, 1))))
  expect_identical(texts, old_shape)
  expect_identical(by_position$selection, new$selection)
  expect_identical(by_position$seed, 5L)
  # By name the call of 2.0.3 is a call of today with old arguments: each warns, and the seed 0 of 2.0.3
  # holds for a control at its default seed
  texts <- with_old_names(warning_texts(by_name <- trex_gvs_lambda2_power_rule(X, y, tFDR = 0.2,
                                                                               gvs_control = control,
                                                                               grid = c(0, 1))))
  expect_identical(texts, c("The argument tFDR is deprecated. Use gvs_control$tFDR.",
                            "The argument grid is deprecated. Use rule_control$grid."))
  expect_identical(by_name$seed, 0L)
  expect_identical(by_name$selection, trex_gvs_lambda2_power_rule(X, y, modifyList(control, list(tFDR = 0.2,
                                                                                                 seed = 0)),
                                                                  rule)$selection)
  # A base control in its place stops, NULL by name passes
  expect_error(with_old_names(suppressWarnings(trex_gvs_lambda2_power_rule(X, y, 0.2, control, trex_control(), 5),
                                               classes = "deprecatedWarning")),
               "The argument control of trex_gvs_lambda2_power_rule() is gone.", fixed = TRUE)
  texts <- warning_texts(quiet <- trex_gvs_lambda2_power_rule(X, y, gvs_control = control, control = NULL,
                                                              rule_control = rule))
  expect_identical(texts, character())
  # A control of today with an argument of 2.0.3 by name keeps the seed of the control
  texts <- with_old_names(warning_texts(mixed <- trex_gvs_lambda2_power_rule(X, y, modifyList(control,
                                                                                              list(seed = 42)),
                                                                             grid = c(0, 1))))
  expect_identical(texts, "The argument grid is deprecated. Use rule_control$grid.")
  expect_identical(mixed$seed, 42L)
  # tik_control is the name of 2.0.3, so its call keeps the seed 0 and warns once
  tik <- trex_tikhonov_control(penalty_structure = "GROUP_CENTERING", prior_groups = rep(1:5, each = 3), K = 3,
                               verbose = FALSE)
  shape <- TRexSelector:::.old_names()$call_shapes$trex_tikhonov_lambda2_power_rule
  texts <- with_old_names(warning_texts(tik_old <- trex_tikhonov_lambda2_power_rule(X, y, tik_control = tik,
                                                                                    grid = c(0, 1))))
  expect_identical(texts, paste0(shape[["old"]], " is deprecated. Use ", shape[["new"]], "."))
  expect_identical(tik_old$seed, 0L)
})


test_that("T-Rex+Screening does not use the target", {
  data(Gauss_data, package = "TRexSelector", envir = environment())
  run <- function(tFDR) {
    selector <- trex_screening_selector(Gauss_data$X + 0, Gauss_data$y,
                                        trex_screening_control(tFDR = tFDR, K = 5, seed = 7, verbose = FALSE))
    selector$select()
    list(selector$selected_indices, selector$estimated_FDR)
  }
  low <- run(0.1)
  expect_gt(length(low[[1]]), 0L)
  expect_identical(low, run(0.5))
})


test_that("a control of another kind and a value in the place of the base control get a text of the package", {
  data(Gauss_data, package = "TRexSelector", envir = environment())
  X <- Gauss_data$X[, 1:15] + 0
  y <- Gauss_data$y
  expect_error(trex_gvs_selector(X, y, trex_control(K = 5)),
               paste("TRexGVSSelector: gvs_control must be a list from trex_gvs_control() or NULL. Got: a list",
                     "without the field gvs_type."), fixed = TRUE)
  expect_error(trex_gvs_lambda2_power_rule(X, y, trex_lambda2_power_rule_control()),
               "gvs_control must be a list from trex_gvs_control() or NULL. Got: a list without the field gvs_type.",
               fixed = TRUE)
  expect_error(trex_spca_selector(X, 2),
               paste("The number of components M, the target tFDR, the seed and the output verbose are arguments",
                     "of trex_spca_control(), such as trex_spca_control(M = 2, tFDR = 0.05)."), fixed = TRUE)
  control <- trex_gvs_control(K = 3, verbose = FALSE)
  expect_error(with_old_names(suppressWarnings(trex_gvs_lambda2_power_rule(X, y, 0.2, control, 5, c(0, 1)),
                                               classes = "deprecatedWarning")),
               paste("trex_gvs_lambda2_power_rule() got 5 in the place of control, the base control of 2.0.3, in the",
                     "order trex_gvs_lambda2_power_rule(X, y, tFDR, gvs_control, control, seed, grid, knee_tolerance,",
                     "verbose). Pass NULL there, or pass the arguments by name."), fixed = TRUE)
  expect_error(with_old_names(suppressWarnings(TRexDASelector$new(X, y, 0.1, 1, FALSE, trex_da_control(K = 3), 7),
                                               classes = "deprecatedWarning")),
               paste("TRexDASelector$new() got 7 in the place of control, the base control of 2.0.3, in the order",
                     "TRexDASelector$new(X, y, tFDR, seed, verbose, da_control, control)."), fixed = TRUE)
})


test_that("a control of today in the place of a value of a call of 2.0.3 stops with the order of 2.0.3", {
  data(Gauss_data, package = "TRexSelector", envir = environment())
  X <- Gauss_data$X[, 1:15] + 0
  y <- Gauss_data$y
  expect_error(with_old_names(suppressWarnings(TRexSelector$new(X, y, trex_control(seed = 1)),
                                               classes = "deprecatedWarning")),
               paste("TRexSelector$new() got a list in the place of tFDR, in the order",
                     "TRexSelector$new(X, y, tFDR, seed, verbose, control). Pass the control by name, or build the",
                     "selector with trex_selector()."), fixed = TRUE)
  expect_error(with_old_names(suppressWarnings(TRexScreeningSelector$new(X, y, trex_screening_control()),
                                               classes = "deprecatedWarning")),
               paste("TRexScreeningSelector$new() got a list in the place of seed, in the order",
                     "TRexScreeningSelector$new(X, y, seed, verbose, screen_control, control)."), fixed = TRUE)
  expect_error(with_old_names(suppressWarnings(TRexSPCASelector$new(X, trex_spca_control()),
                                               classes = "deprecatedWarning")),
               "TRexSPCASelector$new() got a list in the place of M", fixed = TRUE)
})


test_that("a derived control list is refused with its selector", {
  data(Gauss_data, package = "TRexSelector", envir = environment())
  X <- Gauss_data$X[, 1:15] + 0
  y <- Gauss_data$y
  text_of <- function(call) tryCatch({
    call
    NA_character_
  }, error = conditionMessage)
  # The whole text: for a list it ends with what the function got, by position and by name
  derived <- paste("TRexSelector: trex_control must be a list from trex_control() or NULL. Got: a list of",
                   "trex_gvs_control(), which belongs to trex_gvs_selector().")
  expect_identical(text_of(trex_selector(X, y, trex_gvs_control())), derived)
  expect_identical(text_of(trex_selector(X, y, trex_control = trex_gvs_control())), derived)
  expect_identical(text_of(trex_gvs_selector(X, y, trex_control(K = 5))),
                   paste("TRexGVSSelector: gvs_control must be a list from trex_gvs_control() or NULL. Got: a",
                         "list without the field gvs_type."))
  expect_error(trex_gvs_selector(X, y, trex_spca_control()),
               "Got: a list of trex_spca_control(), which belongs to trex_spca_selector().", fixed = TRUE)
  expect_error(trex_gvs_selector(X, y, gvs_control = trex_spca_control()),
               "Got: a list of trex_spca_control(), which belongs to trex_spca_selector().", fixed = TRUE)
  expect_error(trex_screening_selector(X, y, trex_biobank_screening_control()),
               "Got: a list of trex_biobank_screening_control(), which belongs to trex_biobank_screening_selector().",
               fixed = TRUE)
  expect_error(trex_gvs_lambda2_power_rule(X, y, trex_spca_control()),
               "Got: a list of trex_spca_control(), which belongs to trex_spca_selector().", fixed = TRUE)
})


test_that("the progress lines keep their order with the output of R and stand on their own lines", {
  data(Gauss_data, package = "TRexSelector", envir = environment())
  out <- capture.output({
    cat("before\n")
    selector <- trex_selector(Gauss_data$X + 0, Gauss_data$y, trex_control(K = 3, seed = 3))
    selector$select()
    cat("after\n")
  })
  expect_identical(out[1L], "before")
  expect_identical(out[length(out)], "after")
  expect_true(any(startsWith(out, "[T-Rex Selector] L-loop")))
  # An empty line follows only the end of a phase
  empty <- which(out == "")
  expect_true(all(grepl("converged|Denormalizing", out[empty - 1L])))
  # The biobank screening writes the estimates in plain text
  out <- capture.output(trex_biobank_screening_selector(Gauss_data$X + 0, Gauss_data$y,
                                                        trex_biobank_screening_control(K = 3, seed = 3,
                                                                                       verbose = TRUE))$select())
  expect_true(any(grepl("alpha_hat (ordinary)", out, fixed = TRUE)))
  expect_false(any(grepl("[^ -~]", out)))
})


test_that("no progress line has an empty line behind it but the end of a phase, and every line is ASCII", {
  data(Gauss_data, package = "TRexSelector", envir = environment())
  X <- Gauss_data$X[, 1:15] + 0
  y <- Gauss_data$y
  # T-Rex+GVS: an empty line only behind the L-loop, the T-loop and the last line of the base selector
  out <- capture.output(trex_gvs_selector(X + 0, y, trex_gvs_control(K = 3, seed = 3, lambda2 = 1))$select())
  expect_gt(length(out), 4L)
  expect_true(all(grepl("converged|Denormalizing", out[which(out == "") - 1L])))
  expect_false(any(grepl("[^ -~]", out)))
  # T-Rex+Screening: no empty line, and no symbol beyond ASCII for any screening method
  for (method in c("TREX", "TREX_DA_AR1", "TREX_DA_EQUI", "TREX_DA_BLOCK_EQUI", "TREX_DA_NN")) {
    control <- trex_screening_control(K = 3, seed = 3, screening_method = method)
    out <- capture.output(trex_screening_selector(X + 0, y, control)$select())
    expect_gte(length(out), 2L)
    expect_false(any(out == ""), info = method)
    expect_false(any(grepl("[^ -~]", out)), info = method)
  }
})


test_that("the biobank block prints its estimates with four digits", {
  data(Gauss_data, package = "TRexSelector", envir = environment())
  X <- Gauss_data$X[, 1:15] + 0
  Y <- cbind(Gauss_data$y, -Gauss_data$y)
  control <- trex_biobank_screening_control(K = 3, seed = 3, R_boot = 100, verbose = TRUE)
  out <- capture.output(trex_biobank_screening_selector(X, Y, control)$select())
  for (start in c(" Est. FDR: ", "  alpha_hat (ordinary): ", "  alpha_hat_C (bootstrap): ")) {
    numbers <- substring(out[startsWith(out, start)], nchar(start) + 1L)
    expect_length(numbers, 2L)
    expect_match(numbers, "^[0-9]+\\.[0-9]{4}$")
  }
})


test_that("a count of a control that is negative or missing stops with a text that names it", {
  # A negative count or NA has no value in the unsigned integers of C++, so the glue refuses it
  data(Gauss_data, package = "TRexSelector", envir = environment())
  X <- Gauss_data$X[, 1:15] + 0
  y <- Gauss_data$y
  expect_error(trex_selector(X, y, trex_control(K = -1, verbose = FALSE)),
               "K must be a whole number >= 0. Got: -1", fixed = TRUE)
  expect_error(trex_selector(X, y, trex_control(K = NA, verbose = FALSE)),
               "K must be a whole number >= 0. Got: NA", fixed = TRUE)
  expect_error(trex_selector(X, y, trex_control(K = 1e30, verbose = FALSE)),
               "K must be a whole number >= 0. Got: 1e+30", fixed = TRUE)
  # A list changed by hand passes the checks of trex_control()
  control <- trex_control(K = 3, verbose = FALSE)
  control$max_dummy_multiplier <- -1
  expect_error(trex_selector(X, y, control), "max_dummy_multiplier must be a whole number >= 0. Got: -1",
               fixed = TRUE)
  control <- trex_control(K = 3, verbose = FALSE)
  control$tloop_max_stagnant_steps <- NA
  expect_error(trex_selector(X, y, control), "tloop_max_stagnant_steps must be a whole number >= 0. Got: NA",
               fixed = TRUE)
  expect_error(trex_da_selector(X, y, trex_da_control(hc_grid_length = -1, K = 3, verbose = FALSE)),
               "hc_grid_length must be a whole number >= 0. Got: -1", fixed = TRUE)
  # The range of a count stays with the library
  expect_error(trex_selector(X, y, trex_control(K = 1, verbose = FALSE)), "K must be >= 2. Got: 1", fixed = TRUE)
})


test_that("the tolerance is positive and finite, and a NaN is refused where a range is checked", {
  data(Gauss_data, package = "TRexSelector", envir = environment())
  X <- Gauss_data$X[, 1:15] + 0
  y <- Gauss_data$y
  for (tol in c(0, -1e-6, NaN, Inf)) {
    expect_error(trex_selector(X, y, trex_control(tol = tol, verbose = FALSE)),
                 "TRexSelector: tol must be positive and finite. Got: ", fixed = TRUE)
  }
  expect_error(trex_selector(X, y, trex_control(opt_thresh = NaN, verbose = FALSE)),
               "TRexSelector: opt_thresh must be in [0, 1]. Got: NaN", fixed = TRUE)
  expect_error(trex_selector(X, y, trex_control(lambda2 = NaN, verbose = FALSE)),
               "TRexSelector: lambda2 must be >= 0. Got: NaN", fixed = TRUE)
})

test_that("a count with a fraction is refused and not cut off, a whole number in double storage runs", {
  set.seed(5)
  n <- 40L
  p <- 8L
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1] * 3 + X[, 2] * 2 + rnorm(n))
  D <- matrix(rnorm(n * p), n, p)
  quiet <- function(...) trex_control(seed = 3, verbose = FALSE, ...)
  whole <- function(name, value) paste0(name, " must be a single whole number. Got: ", value)
  count <- function(name, value) paste0(name, " must be a whole number >= 0. Got: ", value)

  # The counts and the seed of a control
  expect_error(trex_selector(X + 0, y, quiet(K = 2.5)), count("K", 2.5), fixed = TRUE)
  expect_error(trex_selector(X + 0, y, quiet(K = 3, max_dummy_multiplier = 2.5)),
               count("max_dummy_multiplier", 2.5), fixed = TRUE)
  expect_error(trex_da_selector(X + 0, y, trex_da_control(K = 3, hc_grid_length = 2.5, verbose = FALSE)),
               count("hc_grid_length", 2.5), fixed = TRUE)
  expect_error(trex_selector(X + 0, y, trex_control(K = 3, seed = 1.5, verbose = FALSE)), "Got: 1.5", fixed = TRUE)
  expect_error(trex_gvs_control(cv_n_folds = 2.5), whole("cv_n_folds", 2.5), fixed = TRUE)
  expect_error(trex_gvs_control(cv_seed = 1.5), whole("cv_seed", 1.5), fixed = TRUE)
  expect_error(trex_tikhonov_control(tikhonov_K = diag(p), pilot_K = 2.5), whole("pilot_K", 2.5), fixed = TRUE)
  expect_error(trex_spca_selector(X + 0, trex_spca_control(M = 1.5, K = 3)),
               "M must be a single whole number. Got: 1.5",
               fixed = TRUE)

  # The ML methods and the clustering
  expect_error(ml_svd()$compute(X, M = 1.5), whole("M", 1.5), fixed = TRUE)
  expect_error(ml_pca()$fit(X + 0, M = 1.5), whole("M", 1.5), fixed = TRUE)
  expect_error(ml_ridge_cv()$fit(X, y, n_folds = 2.5), whole("n_folds", 2.5), fixed = TRUE)
  expect_error(ml_elastic_net_cv()$fit(X, y, n_lambda = 9.5), whole("n_lambda", 9.5), fixed = TRUE)
  linkage <- ml_agglomerative_cluster(t(X), method = "AVERAGE")
  expect_error(ml_cut_tree(linkage, n_objects = p, n_clusters = 2.5), whole("n_clusters", 2.5), fixed = TRUE)

  # The index vectors of the metrics
  expect_error(metric_fdp(c(1.5, 2), 1), "selected_indices must hold whole numbers >= 0. Got: 1.5 at position 1",
               fixed = TRUE)
  expect_error(metric_tpp(c(1, 2), 2.5), "true_support must hold whole numbers >= 0. Got: 2.5 at position 1",
               fixed = TRUE)

  # The T-solvers and the thread counts
  solver <- tsolver_lars(X + 0, D + 0, y, options = tsolver_options(normalize = FALSE, intercept = FALSE))
  expect_error(solver$set_kahan_refresh_interval(2.5),
               "set_kahan_refresh_interval(): interval must be a whole number >= 0. Got: 2.5", fixed = TRUE)
  expect_error(solver$set_tie_seed(1.5), "set_tie_seed(): seed must be a whole number from 0 to 4294967295. Got: 1.5",
               fixed = TRUE)
  expect_error(solver$get_beta(step = 1.5), whole("step", 1.5), fixed = TRUE)
  expect_error(solver$get_intercept(step = 1.5), whole("step", 1.5), fixed = TRUE)
  expect_error(solver$set_num_threads(1.5), whole("n_threads", 1.5), fixed = TRUE)
  expect_error(tsolver_options(n_threads = 1.5), whole("n_threads", 1.5), fixed = TRUE)
  expect_error(tsolver_lars(X + 0, D + 0, y, options = tsolver_options(tie_seed = 1.5)),
               "tsolver_options: tie_seed must be a whole number. Got: 1.5", fixed = TRUE)
  expect_error(trex_set_num_threads(1.5), whole("n_threads", 1.5), fixed = TRUE)

  # A whole number in double storage is a count
  expect_identical(trex_selector(X + 0, y, quiet(K = 3))$K, 3L)
  expect_identical(metric_fdp(c(1, 2), 1), metric_fdp(c(1L, 2L), 1L))
  expect_identical(dim(ml_svd()$compute(X, M = 2)$U), c(n, 2L))
  expect_identical(solver$set_kahan_refresh_interval(7)$get_kahan_refresh_interval(), 7L)
})

test_that("an option string is a name in any case, in the functions and in a control list set by hand", {
  set.seed(5)
  X <- matrix(rnorm(40 * 8), 40, 8)
  y <- as.numeric(X[, 1] * 3 + X[, 2] * 2 + rnorm(40))
  # "TENET" stands for "TIENET" on the IEN track, as in the C++ library, in any case
  expect_identical(trex_gvs_control(gvs_type = "IEN", solver_type = "TENET")$solver_type, "TIENET")
  expect_identical(trex_gvs_control(gvs_type = "ien", solver_type = "tenet")$solver_type, "TIENET")
  expect_identical(trex_gvs_control(gvs_type = "IEN", solver_type = "tienet_aug")$solver_type, "TIENET_AUG")
  # trex_normalize_design() takes its mode as the controls do: any case, no prefix
  expect_identical(trex_normalize_design(X, y, scaling_mode = "zscore")$params$scaling_mode, "ZSCORE")
  expect_identical(trex_normalize_design(X, y)$params$scaling_mode, "L2")
  expect_error(trex_normalize_design(X, y, scaling_mode = "Z"),
               "scaling_mode must be one of \"L2\", \"ZSCORE\", \"NONE\", in any case.", fixed = TRUE)
  # A list whose fields were set by hand runs as the list of the control function
  upper <- trex_control(K = 3, seed = 2, verbose = FALSE, scaling_mode = "ZSCORE", lloop_strategy = "STANDARD",
                        solver_type = "TLARS")
  lower <- upper
  lower$scaling_mode <- "zscore"
  lower$lloop_strategy <- "standard"
  lower$solver_type <- "tlars"
  lower$dummy_distribution <- list(type = "normal")
  expect_identical(trex_selector(X + 0, y, lower)$select()$selected_indices,
                   trex_selector(X + 0, y, upper)$select()$selected_indices)
  da <- trex_da_control(K = 3, seed = 2, verbose = FALSE, da_method = "AR1")
  da$da_method <- "ar1"
  da$hc_linkage <- "Average"
  expect_true(trex_da_selector(X + 0, y, da)$can_select())
  wrong <- upper
  wrong$scaling_mode <- "zscor"
  expect_error(trex_selector(X + 0, y, wrong),
               "scaling_mode must be one of \"L2\", \"ZSCORE\", \"NONE\". Got: \"zscor\"", fixed = TRUE)
})

test_that("R hands a value on and the library refuses it where it reads it, with its text and its class", {
  set.seed(5)
  X <- matrix(rnorm(40 * 8), 40, 8)
  y <- as.numeric(X[, 1] * 3 + X[, 2] * 2 + rnorm(40))
  refusal <- function(code) tryCatch(code, error = identity)
  quiet <- list(K = 3, seed = 2, verbose = FALSE)
  linkage <- "hc_linkage must be SINGLE, COMPLETE, AVERAGE or WPGMA."

  # The linkage: every linkage of the library is a name, and a selector refuses the ones it cannot use
  expect_identical(trex_da_control(hc_linkage = "ward")$hc_linkage, "WARD")
  for (name in c("WARD", "MEDIAN")) {
    error <- refusal(trex_gvs_selector(X + 0, y, do.call(trex_gvs_control, c(quiet, hc_linkage = name))))
    expect_identical(class(error)[1], "std::invalid_argument", info = name)
    expect_identical(conditionMessage(error), paste0("TRexGVSSelector: ", linkage), info = name)
  }
  error <- refusal(trex_tikhonov_selector(X + 0, y, do.call(trex_tikhonov_control,
                                                            c(quiet, list(tikhonov_K = diag(8), hc_linkage = "ward")))))
  expect_identical(conditionMessage(error), paste0("TRexTikhonovSelector: ", linkage))
  # T-Rex+DA reads the linkage for BT and for prior groups alone
  bt <- do.call(trex_da_control, c(quiet, da_method = "BT", hc_linkage = "WARD"))
  error <- refusal(trex_da_selector(X + 0, y, bt))
  expect_identical(class(error)[1], "std::invalid_argument")
  expect_identical(conditionMessage(error), paste0("TRexDASelector: ", linkage))
  expect_true(trex_da_selector(X + 0, y, do.call(trex_da_control, c(quiet, da_method = "AR1", hc_linkage = "WARD")))
              $can_select())
  expect_error(trex_gvs_control(hc_linkage = "MEDIUM"), "hc_linkage must be one of", fixed = TRUE)

  # n_blocks: a count, whose range the library checks for the one method that reads it
  expect_true(trex_screening_selector(X + 0, y, do.call(trex_screening_control, c(quiet, n_blocks = 0)))$can_select())
  error <- refusal(trex_screening_selector(X + 0, y, do.call(trex_screening_control,
                                                             c(quiet, n_blocks = 0,
                                                               screening_method = "TREX_DA_BLOCK_EQUI"))))
  expect_identical(conditionMessage(error),
                   paste0("TRexScreeningSelector: n_blocks must be in [1, p] for screening_method = ",
                          "TREX_DA_BLOCK_EQUI. Got: n_blocks = 0, p = 8"))
  expect_error(trex_screening_selector(X + 0, y, do.call(trex_screening_control, c(quiet, n_blocks = -1))),
               "n_blocks must be a whole number >= 0. Got: -1", fixed = TRUE)

  # The ML methods: the text and the class are those of the library
  cases <- list(
    list(quote(ml_ridge_cv()$fit(X, y[-1])),
         "RidgeCV: fit(): y must have one entry per row of X. Got: 39 entries and 40 rows."),
    list(quote(ml_ridge()$solve(X, y[-1], 1)),
         "Ridge: solve(): y must have one entry per row of X. Got: 39 entries and 40 rows."),
    list(quote(ml_ridge()$solve(X, y, -1)), "Ridge: solve(): lambda must be >= 0. Got: -1"),
    list(quote(ml_elastic_net()$fit(X, y[-1])),
         "ElasticNet: y must have one entry per row of X. Got: 39 entries and 40 rows."),
    list(quote(ml_elastic_net_cv()$fit(X, y[-1])),
         "ElasticNetCV: fit(): y must have one entry per row of X. Got: 39 entries and 40 rows."),
    list(quote(ml_svd()$compute(X, M = 0)), "SVD: compute(): M must be >= 1. Got: 0"),
    list(quote(ml_svd()$compute(X, M = 99)), "SVD: compute(): M must be <= min(n, p). Got: M = 99, n = 40, p = 8"),
    list(quote(ml_pca()$fit(X + 0, M = 0)), "PCA: M must be >= 1. Got: 0"),
    list(quote(ml_pca()$fit(X + 0, M = 99)), "PCA: M must be <= min(n, p). Got: M = 99, n = 40, p = 8"),
    list(quote(ml_svd(block_size = 0)), "SVD: block_size must be >= 1. Got: 0"),
    list(quote(ml_svd()$set_num_threads(0)), "SVD: n_threads must be >= 1. Got: 0"),
    list(quote(trex_set_num_threads(0)), "set_num_threads: n_threads must be >= 1. Got: 0"),
    list(quote(ml_agglomerative_cluster(t(X), method = "CENTROID", metric = "MANHATTAN")),
         "agglomerative_cluster: the linkage CENTROID needs the metric EUCLIDEAN.")
  )
  for (case in cases) {
    error <- refusal(eval(case[[1]]))
    expect_identical(class(error), c("std::invalid_argument", "C++Error", "error", "condition"),
                     info = deparse(case[[1]]))
    expect_identical(conditionMessage(error), case[[2]], info = deparse(case[[1]]))
  }
  # The library takes min_dim_thresh = 0, so R does as well
  expect_identical(dim(ml_svd(min_dim_thresh = 0)$compute(X, M = 2)$U), c(40L, 2L))
  # The getters of a PCA before fit() have the class of the library
  for (getter in c("get_loadings", "get_scores", "get_explained_variance")) {
    error <- refusal(ml_pca()[[getter]]())
    expect_identical(class(error)[1], "std::logic_error", info = getter)
    expect_identical(conditionMessage(error), paste0("PCA: ", getter, "() called before fit()."), info = getter)
  }
  # A constructor takes the flag low_memory as its setter does
  for (make in list(ml_ridge_cv, ml_elastic_net, ml_elastic_net_cv)) {
    expect_error(make(low_memory = "yes"), "low_memory must be TRUE or FALSE.", fixed = TRUE)
    expect_error(make()$set_low_memory(NA), "low_memory must be TRUE or FALSE.", fixed = TRUE)
  }
})

test_that("trex_dummy_distribution() stops on a parameter that its type does not read", {
  expect_error(trex_dummy_distribution("NORMAL", a = 1),
               "trex_dummy_distribution: type = \"NORMAL\" does not read a. It reads no parameter.", fixed = TRUE)
  expect_error(trex_dummy_distribution("laplace", df = 3, scale = 2),
               "trex_dummy_distribution: type = \"LAPLACE\" does not read df. It reads location, scale.",
               fixed = TRUE)
  expect_error(trex_dummy_distribution("MAMMEN", p1 = 0.5, s = 0.1, a = 1), "does not read a, s. It reads p1, p2.",
               fixed = TRUE)
  expect_error(trex_dummy_distribution("UNIFORM_SPHERE", dim = 2.5), "dim must be a single whole number. Got: 2.5",
               fixed = TRUE)
  # Each type takes its own parameters and keeps the defaults of the library for the ones left out
  expect_identical(trex_dummy_distribution("TRIANGLE", a = -1, b = 0, c = 1),
                   list(type = "TRIANGLE", a = -1, b = 0, c = 1))
  expect_identical(trex_dummy_distribution("uniform_sphere", dim = 4), list(type = "UNIFORM_SPHERE", dim = 4L))
  expect_identical(trex_dummy_distribution(), list(type = "NORMAL"))
  for (type in c("LAPLACE", "GUMBEL", "LOGISTIC")) {
    expect_identical(trex_dummy_distribution(type, location = 0.5, scale = 2),
                     list(type = type, location = 0.5, scale = 2))
  }
})

test_that("the defaults of the eight control functions are those of the C++ structures", {
  # The glue parses a control list as its selector does and names every field that differs from a default
  # constructed control of the library. Not compared: the penalty matrix of T-Rex+Tikhonov, which R requires,
  # the parameters of a dummy distribution, which belong to its type, and the deprecated bt_selection_mode
  differences <- TRexSelector:::trex_control_default_differences
  controls <- list(
    trex_control = trex_control(),
    trex_da_control = trex_da_control(),
    trex_gvs_control = trex_gvs_control(),
    trex_screening_control = trex_screening_control(),
    trex_biobank_screening_control = trex_biobank_screening_control(),
    trex_tikhonov_control = trex_tikhonov_control(tikhonov_K = diag(2)),
    trex_spca_control = trex_spca_control(),
    trex_lambda2_power_rule_control = trex_lambda2_power_rule_control()
  )
  for (kind in names(controls)) {
    expect_identical(differences(kind, controls[[kind]]), character(0), info = kind)
  }
  # The comparison names a field that is not the default one, of the base and of each derived control
  expect_identical(differences("trex_control", trex_control(K = 21, tFDR = 0.2)), c("tFDR", "K"))
  expect_identical(differences("trex_da_control", trex_da_control(rho_thresh_da = 0.5)), "rho_thresh_da")
  expect_identical(differences("trex_gvs_control", trex_gvs_control(corr_max = 0.9)), "corr_max")
  expect_identical(differences("trex_screening_control", trex_screening_control(n_blocks = 3)), "n_blocks")
  expect_identical(differences("trex_biobank_screening_control",
                               trex_biobank_screening_control(upper_bound_FDR = 0.3)), "upper_bound_FDR")
  expect_identical(differences("trex_tikhonov_control", trex_tikhonov_control(tikhonov_K = diag(2), pilot_T = 7)),
                   "pilot_T")
  expect_identical(differences("trex_spca_control", trex_spca_control(M = 3)), "M")
  expect_identical(differences("trex_lambda2_power_rule_control",
                               trex_lambda2_power_rule_control(knee_tolerance = 2)), "knee_tolerance")
  expect_error(differences("no_control", list()), "unknown kind", fixed = TRUE)
})
