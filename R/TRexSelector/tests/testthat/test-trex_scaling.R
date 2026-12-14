# =======================================================================================
# scaling_mode = "NONE" (user-managed design) and input rejection
# =======================================================================================

planted_design <- function(seed = 5, n = 300, p = 60) {
  set.seed(seed)
  X <- matrix(rnorm(n * p), n, p)
  y <- 5 * X[, 2] - 3 * X[, 3] + 2 * X[, 4] + rnorm(n)
  list(X = X, y = y)
}

unit_l2_columns <- function(X) {
  sweep(X, 2, sqrt(colSums(X^2)), "/")
}


test_that("trex_control exposes scaling_mode with the L2 default", {
  expect_equal(trex_control()$scaling_mode, "L2")
  expect_equal(trex_control(scaling_mode = "ZSCORE")$scaling_mode, "ZSCORE")
  expect_equal(trex_control(scaling_mode = "NONE")$scaling_mode, "NONE")
  expect_error(trex_control(scaling_mode = "MAX"), "scaling_mode")
})


test_that("trex_normalize_design reproduces the selector preprocessing", {
  d <- planted_design(n = 40, p = 6)
  X0 <- d$X + 0
  y0 <- d$y + 0

  l2 <- trex_normalize_design(d$X, d$y)
  expect_identical(d$X, X0)   # inputs untouched
  expect_identical(d$y, y0)
  expect_equal(colMeans(l2$X), rep(0, 6), tolerance = 1e-12)
  expect_equal(sqrt(colSums(l2$X^2)), rep(1, 6), tolerance = 1e-12)
  expect_equal(l2$params$X_means, colMeans(d$X))
  expect_equal(l2$params$X_scales, sqrt(colSums(sweep(d$X, 2, colMeans(d$X))^2)))
  expect_equal(l2$params$y_mean, mean(d$y))
  expect_equal(l2$y, d$y - mean(d$y))

  z <- trex_normalize_design(d$X, d$y, scaling_mode = "ZSCORE")
  expect_equal(sqrt(colSums(z$X^2)), rep(sqrt(39), 6), tolerance = 1e-12)
  expect_equal(z$params$X_scales, apply(d$X, 2, sd))

  # The columns of d$X have an L2 norm near sqrt(39), outside the band of the unit-L2 dummies
  expect_warning(none <- trex_normalize_design(d$X, d$y, scaling_mode = "NONE"),
                 paste0("TRex data normalizer: under ScalingMode::NONE, 6 of 6 design columns have an L2 norm ",
                        "outside [0.25, 4]"), fixed = TRUE)
  expect_identical(none$X, X0)
  expect_identical(none$y, y0)
  expect_true(all(none$params$X_means == 0))
  expect_true(all(none$params$X_scales == 1))
  expect_identical(none$params$y_mean, 0)

  expect_error(trex_normalize_design(d$X, d$y, scaling_mode = "MAX"))
})


test_that("trex_normalize_design returns a NormalizedDesign with its NormalizationParams", {
  d <- planted_design(n = 40, p = 6)
  z <- trex_normalize_design(d$X, d$y, scaling_mode = "ZSCORE")
  expect_identical(class(z), c("NormalizedDesign", "trex_record"))
  expect_named(z, c("X", "y", "params"))
  expect_identical(class(z$params), c("NormalizationParams", "trex_record"))
  expect_named(z$params, c("scaling_mode", "X_means", "X_scales", "y_mean"))
  expect_identical(z$params$scaling_mode, "ZSCORE")
  expect_error(trex_normalize_design(d$X, d$y[-1]),
               "normalize_design: y must have one entry per row of X. Got: 39 entries and 40 rows.", fixed = TRUE)
})


test_that("NONE with precentered on a pre-normalized design equals L2 on the raw design", {
  d <- planted_design()

  sel_l2 <- trex_selector(d$X + 0, d$y,
                          trex_control = trex_control(tFDR = 0.2, K = 20, seed = 11, verbose = FALSE))
  sel_l2$select()

  pre <- trex_normalize_design(d$X, d$y)
  X_pre <- pre$X + 0
  sel_none <- trex_selector(pre$X, pre$y,
                            trex_control = trex_control(tFDR = 0.2, K = 20, scaling_mode = "NONE", precentered = TRUE,
                                                        seed = 11, verbose = FALSE))
  sel_none$select()

  expect_identical(pre$X, X_pre)   # NONE never writes into the caller's matrix
  expect_equal(sel_none$T_stop, sel_l2$T_stop)
  expect_identical(sel_none$selected_var, sel_l2$selected_var)
  expect_identical(sel_none$Phi_prime, sel_l2$Phi_prime)   # bitwise
  expect_true(any(sel_l2$selected_var))
  expect_true(all(sel_l2$selected_indices %in% 2:4))

  # Identity parameters under NONE.
  expect_true(all(sel_none$X_means == 0))
  expect_true(all(sel_none$X_scales == 1))
  expect_identical(sel_none$y_mean, 0)
})


test_that("non-finite entries and dead columns are rejected in every mode", {
  d <- planted_design(n = 40, p = 8)
  X <- unit_l2_columns(d$X)

  for (mode in c("L2", "ZSCORE", "NONE")) {
    ctrl <- trex_control(K = 3, scaling_mode = mode)
    Xn <- X + 0
    Xn[3, 4] <- NA_real_
    # the positions are those of R: row 3, column 4
    expect_error(trex_selector(Xn, d$y, trex_control = modifyList(ctrl, list(verbose = FALSE))),
                 "X[3, 4] is not finite", fixed = TRUE)
    expect_error(trex_normalize_design(Xn, d$y, scaling_mode = mode),
                 "X[3, 4] is not finite", fixed = TRUE)
    yi <- d$y + 0
    yi[2] <- Inf
    # The selector's parameter validation catches y first (its own message);
    # the normalizer names the entry when called directly.
    expect_error(trex_selector(X + 0, yi, trex_control = modifyList(ctrl, list(verbose = FALSE))),
                 "NaN or Inf")
    expect_error(trex_normalize_design(X, yi, scaling_mode = mode),
                 "y[2] is not finite", fixed = TRUE)
  }

  # Constant column: rejected under L2 / ZSCORE with the column named.
  Xc <- d$X + 0
  Xc[, 5] <- 3.5
  expect_error(trex_selector(Xc, d$y, trex_control = trex_control(K = 3, verbose = FALSE)),
               "column 5 .*constant")
  expect_error(trex_normalize_design(Xc, d$y, scaling_mode = "ZSCORE"),
               "column 5 .*constant")

  # Intercept-free dictionary: a unit-L2 constant (DC) atom is legitimate
  # under NONE; an all-zero column is not.
  Xd <- X + 0
  Xd[, 5] <- 1 / sqrt(40)
  sel <- trex_selector(Xd, d$y,
                       trex_control = trex_control(K = 3, scaling_mode = "NONE", verbose = FALSE))
  expect_silent(sel$select())
  Xz <- Xd + 0
  Xz[, 5] <- 0
  expect_error(trex_selector(Xz, d$y,
                             trex_control = trex_control(K = 3, scaling_mode = "NONE", verbose = FALSE)),
               "column 5 .*NONE")
})


# ---------------------------------------------------------------------------------------
# A memory-mapped design in "READ_ONLY" mode
# ---------------------------------------------------------------------------------------

# A pre-normalized design, written to a file and reopened read-only
readonly_design <- function(file, n = 120, p = 40) {
  d <- planted_design(n = n, p = p)
  pre <- trex_normalize_design(d$X, d$y)
  mem_matrix_from(pre$X, file)
  list(X = pre$X, y = pre$y, p = p,
       ro = mem_matrix(file, rows = n, cols = p, mode = "READ_ONLY"))
}


test_that("a read-only mmap_matrix serves every selector under NONE", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  d <- readonly_design(f)
  md5 <- unname(tools::md5sum(f))
  none <- trex_control(K = 10, scaling_mode = "NONE")

  # The run on the file equals the run in memory
  ref <- trex_selector(d$X + 0, d$y, trex_control = modifyList(none, list(tFDR = 0.2, seed = 11, verbose = FALSE)))
  ref$select()
  sel <- trex_selector(d$ro, d$y, trex_control = modifyList(none, list(tFDR = 0.2, seed = 11, verbose = FALSE)))
  sel$select()
  expect_identical(sel$selected_var, ref$selected_var)
  expect_identical(sel$Phi_prime, ref$Phi_prime)
  expect_true(any(ref$selected_var))

  expect_no_error(
    trex_da_selector(d$ro, d$y,
                     da_control = trex_da_control(tFDR = 0.2, K = 10, scaling_mode = "NONE", seed = 11,
                                                  verbose = FALSE))$select()
  )
  expect_no_error(
    trex_gvs_selector(d$ro, d$y,
                      gvs_control = trex_gvs_control(tFDR = 0.2, K = 10, scaling_mode = "NONE", seed = 11,
                                                     verbose = FALSE))$select()
  )
  expect_no_error(
    trex_tikhonov_selector(d$ro, d$y,
                           tikhonov_control = trex_tikhonov_control(tFDR = 0.2, tikhonov_K = diag(d$p), lambda2 = 0.5,
                                                                    K = 10, scaling_mode = "NONE", seed = 11,
                                                                    verbose = FALSE))$select()
  )
  expect_no_error(
    trex_screening_selector(d$ro, d$y,
                            screening_control = trex_screening_control(K = 10, scaling_mode = "NONE", seed = 11,
                                                                       verbose = FALSE))$select()
  )
  biobank <- trex_biobank_screening_control(K = 10, scaling_mode = "NONE")
  expect_no_error(
    trex_biobank_screening_selector(d$ro, d$y,
                                    biobank_screening_control = modifyList(biobank,
                                                                           list(tFDR = 0.2, seed = 11)))$select()
  )
  Y <- cbind(d$y, rev(d$y))
  expect_no_error(
    trex_biobank_screening_selector(d$ro, Y,
                                    biobank_screening_control = modifyList(biobank,
                                                                           list(tFDR = 0.2, seed = 11)))$select()
  )

  # The file is as it was
  expect_identical(as.matrix(d$ro), d$X)
  expect_identical(unname(tools::md5sum(f)), md5)
})


test_that("a read-only mmap_matrix is refused where the design is written", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  d <- readonly_design(f)
  md5 <- unname(tools::md5sum(f))

  # L2 and ZSCORE standardize the design in place. The message names the way out.
  for (mode in c("L2", "ZSCORE")) {
    ctrl <- trex_control(K = 10, scaling_mode = mode)
    expect_error(trex_selector(d$ro, d$y, trex_control = modifyList(ctrl, list(verbose = FALSE))),
                 "READ_ONLY.*scaling mode NONE")
    expect_error(trex_da_selector(d$ro, d$y,
                                  da_control = trex_da_control(K = 10, scaling_mode = mode,
                                                               verbose = FALSE)), "READ_ONLY")
    expect_error(trex_gvs_selector(d$ro, d$y,
                                   gvs_control = trex_gvs_control(K = 10, scaling_mode = mode,
                                                                  verbose = FALSE)), "READ_ONLY")
    expect_error(
      trex_tikhonov_selector(d$ro, d$y,
                             tikhonov_control = trex_tikhonov_control(tikhonov_K = diag(d$p), lambda2 = 0.5,
                                                                      K = 10, scaling_mode = mode, verbose = FALSE)),
      "READ_ONLY"
    )
    expect_error(trex_screening_selector(d$ro, d$y,
                                         screening_control = trex_screening_control(K = 10, scaling_mode = mode,
                                                                                    verbose = FALSE)),
                 "READ_ONLY")
    biobank <- trex_biobank_screening_control(K = 10, scaling_mode = mode)
    expect_error(trex_biobank_screening_selector(d$ro, d$y, biobank_screening_control = biobank),
                 "READ_ONLY")
    expect_error(
      trex_biobank_screening_selector(d$ro, cbind(d$y, d$y), biobank_screening_control = biobank),
      "READ_ONLY"
    )
  }

  # The sparse PCA selector centers the design in every run
  expect_error(trex_spca_selector(d$ro, trex_spca_control(tFDR = 0.2, seed = 5)), "READ_WRITE")

  expect_identical(unname(tools::md5sum(f)), md5)
})


test_that("every control builder carries precentered to the selector", {
  builders <- list(
    trex_control = trex_control, trex_da_control = trex_da_control, trex_gvs_control = trex_gvs_control,
    trex_screening_control = trex_screening_control,
    trex_biobank_screening_control = trex_biobank_screening_control,
    trex_tikhonov_control = function(...) trex_tikhonov_control(tikhonov_K = diag(3), ...),
    trex_spca_control = trex_spca_control
  )
  for (name in names(builders)) {
    expect_identical(builders[[name]]()$precentered, FALSE, info = name)
    expect_identical(builders[[name]](precentered = TRUE)$precentered, TRUE, info = name)
  }
  expect_error(trex_control(precentered = NA), "precentered must be TRUE or FALSE")
  expect_error(trex_control(precentered = c(TRUE, FALSE)), "precentered must be TRUE or FALSE")
})

test_that("precentered reaches every selector: under NONE on data that are not centered it warns", {
  d <- planted_design(n = 60, p = 12)
  messages <- function(expr) {
    printed <- capture.output(texts <- warning_texts(expr), type = "message")
    expect_length(printed, 0L)   # the warning comes as an R warning, not as a line on stderr
    paste(texts, collapse = "\n")
  }
  runs <- list(
    base = function(pc) trex_selector(d$X + 0, d$y,
                                      trex_control = trex_control(tFDR = 0.2, K = 5, scaling_mode = "NONE",
                                                                  precentered = pc, seed = 11,
                                                                  verbose = FALSE))$select(),
    da = function(pc) trex_da_selector(d$X + 0, d$y,
                                       da_control = trex_da_control(tFDR = 0.2, K = 5, scaling_mode = "NONE",
                                                                    precentered = pc, seed = 11,
                                                                    verbose = FALSE))$select(),
    gvs = function(pc) trex_gvs_selector(d$X + 0, d$y,
                                         gvs_control = trex_gvs_control(tFDR = 0.2, K = 5, lambda2 = 0.5,
                                                                        scaling_mode = "NONE", precentered = pc,
                                                                        seed = 11, verbose = FALSE))$select(),
    tikhonov = function(pc) trex_tikhonov_selector(d$X + 0, d$y,
                                                   tikhonov_control = trex_tikhonov_control(tFDR = 0.2,
                                                                                            tikhonov_K = diag(12),
                                                                                            lambda2 = 0.5, K = 5,
                                                                                            scaling_mode = "NONE",
                                                                                            precentered = pc, seed = 11,
                                                                                            verbose = FALSE))$select(),
    screening = function(pc) {
      trex_screening_selector(d$X + 0, d$y, trex_screening_control(K = 5, scaling_mode = "NONE", precentered = pc,
                                                                   seed = 11, verbose = FALSE))$select()
    },
    biobank = function(pc) {
      trex_biobank_screening_selector(d$X + 0, d$y,
                                      trex_biobank_screening_control(tFDR = 0.2, K = 5, scaling_mode = "NONE",
                                                                     precentered = pc, seed = 11))$select()
    }
  )
  for (name in names(runs)) {
    expect_match(messages(runs[[name]](TRUE)), "ScalingMode::NONE with precentered", info = name)
    expect_no_match(messages(runs[[name]](FALSE)), "with precentered", info = name)
  }
  # T-Rex+SPCA centers X itself, so its runs never see data that are not centered
  spca <- messages(trex_spca_selector(d$X + 0,
                                      spca_control = trex_spca_control(tFDR = 0.2, M = 1, K = 5, lambda2 = 0.5,
                                                                       scaling_mode = "NONE", precentered = TRUE,
                                                                       seed = 11))$select())
  expect_no_match(spca, "with precentered")
})


test_that("a warning of the library names its column from 1, as an error does", {
  expect_identical(
    TRexSelector:::.one_based_message(paste0("TRex data normalizer: 2 dummy column(s) have a scale near zero and ",
                                             "are not normalized. The first is column 0 (0-based).")),
    paste0("TRex data normalizer: 2 dummy column(s) have a scale near zero and are not normalized. The first is ",
           "column 1."))
  expect_identical(TRexSelector:::.one_based_message("TLARS: 3 steps."), "TLARS: 3 steps.")

  # Two rows: a Rademacher dummy is constant with probability 1/2 and has no scale after centering
  set.seed(4)
  X <- matrix(rnorm(2 * 6), 2, 6)
  y <- rnorm(2)
  texts <- character(0)
  control <- trex_control(dummy_distribution = trex_dummy_distribution("RADEMACHER"), seed = 3, verbose = FALSE)
  withCallingHandlers(trex_selector(X, y, control)$select(), warning = function(w) {
    texts <<- c(texts, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  without_scale <- grep("scale near zero", texts, value = TRUE)
  expect_gt(length(without_scale), 0L)
  expect_true(all(startsWith(without_scale, "TRex data normalizer: ")))
  expect_false(any(grepl("0-based", without_scale, fixed = TRUE)))
  expect_false(any(grepl("The first is column 0.", without_scale, fixed = TRUE)))
  expect_true(any(grepl("The first is column 1.", without_scale, fixed = TRUE)))
})
