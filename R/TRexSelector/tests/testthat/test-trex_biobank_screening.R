# =======================================================================================
# TRexBiobankScreeningSelector - Unit tests
# =======================================================================================

test_that("TRexBiobankScreeningSelector instantiation and data types work", {

  set.seed(42)
  n <- 50
  p <- 15
  X <- matrix(rnorm(n * p), n, p)

  # Valid 1D
  y_vec <- rnorm(n)
  expect_silent(trex_biobank_screening_selector(X, y_vec))

  # Valid 2D
  Y_mat <- matrix(rnorm(n * 3), n, 3)
  expect_silent(trex_biobank_screening_selector(X, Y_mat))

  # Invalid type for Y
  expect_error(
    trex_biobank_screening_selector(X, "invalid"),
    "Y must be a numeric or logical vector or matrix, or a memory-mapped matrix. Got: a string"
  )

  # Dimension mismatch 1D
  y_bad <- rnorm(n + 10)
  expect_error(trex_biobank_screening_selector(X, y_bad))


  # Dimension mismatch 2D
  Y_bad <- matrix(rnorm((n + 1) * 3), n + 1, 3)
  expect_error(trex_biobank_screening_selector(X, Y_bad))
})



test_that("TRexBiobankScreeningSelector screens single phenotype correctly (1D)", {

  set.seed(42)
  n <- 50
  p <- 15
  X <- matrix(rnorm(n * p), n, p)

  # Inject specific signal
  y <- X[, 1] * 5 + X[, 2] * -4 + rnorm(n)

  selector <- trex_biobank_screening_selector(X, y)
  res <- selector$select()

  # Check object structure
  expect_type(res, "list")
  expect_true("phenotype_index" %in% names(res))
  expect_true("selected_indices" %in% names(res))
  expect_true("estimated_FDR" %in% names(res))
  expect_true("method_used" %in% names(res))
  expect_true("fallback_used" %in% names(res))

  # R indexing base check
  expect_equal(res$phenotype_index, 1)
})



test_that("TRexBiobankScreeningSelector screens multiple phenotypes correctly (2D)", {

  set.seed(42)
  n <- 50
  p <- 15
  X <- matrix(rnorm(n * p), n, p)
  Y <- matrix(rnorm(n * 3), n, 3)

  # Inject signals for some phenotypes
  Y[, 1] <- X[, 1] * 5 + rnorm(n)
  Y[, 2] <- X[, 2] * 4 + X[, 3] * -3 + rnorm(n)

  selector <- trex_biobank_screening_selector(X, Y)
  res <- selector$select()

  # 2-D returns a plain list of per-phenotype records: res[[i]] has the same
  # shape as the 1-D return (mirrors Python's list[BiobankScreenTRexResult]).
  expect_type(res, "list")
  expect_equal(length(res), 3)

  record_fields <- c("phenotype_index", "selected_indices", "estimated_FDR",
                     "method_used", "estimated_FDR_ordinary",
                     "estimated_FDR_bootstrap",
                     "selected_indices_ordinary",
                     "selected_indices_bootstrap", "fallback_used")

  for (i in seq_len(3)) {
    rec <- res[[i]]
    expect_type(rec, "list")
    expect_true(all(record_fields %in% names(rec)),
                label = paste("phenotype", i, "record fields"))
    expect_equal(rec$phenotype_index, i)
  }

  # The former $statistics data.frame is a one-line projection of the records.
  stats <- do.call(rbind, lapply(res, function(r) {
    as.data.frame(r[c("phenotype_index", "estimated_FDR",
                      "method_used", "fallback_used")])
  }))
  expect_s3_class(stats, "data.frame")
  expect_equal(nrow(stats), 3)
})



test_that("TRexBiobankScreeningSelector correctly triggers fallback T-Rex decision logic", {

  set.seed(42)
  n <- 50
  p <- 15
  X <- matrix(rnorm(n * p), n, p)

  # Strong noisy signal to trigger an FDR outside constraints
  y <- X[, 1] * 5 + rnorm(n)

  # Force fallback by setting an impossible FDR acceptance range for Screen-TRex
  selector <- trex_biobank_screening_selector(
    X, y,
    biobank_screening_control = trex_biobank_screening_control(lower_bound_FDR = 0.0001, upper_bound_FDR = 0.0002)
  )
  res <- selector$select()

  # With such extreme bounds, it should reject Screen-TRex evaluation and use the full T-Rex
  expect_true(res$fallback_used)

  # A fallback result reports the target level (tFDR, default 0.1), the flag marks it,
  # and the screening estimates stay in their own fields
  expect_equal(res$estimated_FDR, 0.1)
  expect_equal(res$method_used, "T-Rex (fallback)")
  for (variant in c("ordinary", "bootstrap")) {
    selected <- length(res[[paste0("selected_indices_", variant)]])
    expect_identical(res[[paste0("estimated_FDR_", variant)]], min(1, selected) / max(1, selected))
  }
})



test_that("TRexBiobankScreeningSelector protects against invalid framework strings", {

  set.seed(42)
  n <- 50
  p <- 15
  X <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)

  # Invalid solver fallback
  expect_error(
    trex_biobank_screening_selector(X, y,
                                    biobank_screening_control = trex_biobank_screening_control(
                                      solver_type = "UNKNOWN_SOLVER")),
    "solver_type must be one of"
  )

  # Invalid core screening method parameter mapping
  expect_error(
    trex_biobank_screening_selector(X, y,
                                    biobank_screening_control = trex_biobank_screening_control(
                                      screening_method = "UNKNOWN_VARIANT")),
    "screening_method must be one of"
  )
})


test_that("TRexBiobankScreeningSelector 1D result has 1-based indices in [1, p]", {
  set.seed(42)
  n <- 50
  p <- 15
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 5 + X[, 2] * -4 + rnorm(n)

  selector <- trex_biobank_screening_selector(X, y)
  res <- selector$select()

  # phenotype_index is 1 (single phenotype, 1-based)
  expect_equal(res$phenotype_index, 1L)

  # selected_indices are 1-based integers in [1, p]
  idx <- res$selected_indices
  expect_type(idx, "integer")
  expect_true(all(idx >= 1L & idx <= p))

  # sub-method index fields are present and also 1-based in [1, p]
  expect_true("selected_indices_ordinary" %in% names(res))
  expect_true("selected_indices_bootstrap" %in% names(res))

  for (field in c("selected_indices_ordinary", "selected_indices_bootstrap")) {
    sub_idx <- res[[field]]
    expect_type(sub_idx, "integer")
    expect_true(all(sub_idx >= 1L & sub_idx <= p), label = paste(field, "1-based in [1,p]"))
  }

  # estimated_FDR is a non-negative double
  expect_type(res$estimated_FDR, "double")
  expect_true(res$estimated_FDR >= 0.0)
})


test_that("TRexBiobankScreeningSelector 2D result has 1-based phenotype_index and per-phenotype indices", {

  set.seed(42)
  n <- 50
  p <- 15
  q <- 3
  X <- matrix(rnorm(n * p), n, p)
  Y <- matrix(rnorm(n * q), n, q)
  Y[, 1] <- X[, 1] * 5 + rnorm(n)
  Y[, 2] <- X[, 2] * 4 + X[, 3] * -3 + rnorm(n)

  selector <- trex_biobank_screening_selector(X, Y)
  res <- selector$select()

  # 2-D returns a list of q per-phenotype records.
  expect_equal(length(res), q)

  # phenotype_index is 1-based: res[[i]]$phenotype_index == i
  expect_equal(vapply(res, function(r) r$phenotype_index, numeric(1)),
               as.numeric(seq_len(q)))

  # each record's index vectors are 1-based integers in [1, p]
  index_fields <- c("selected_indices", "selected_indices_ordinary",
                    "selected_indices_bootstrap")
  for (i in seq_len(q)) {
    rec <- res[[i]]
    for (field in index_fields) {
      idx <- rec[[field]]
      expect_type(idx, "integer")
      expect_true(all(idx >= 1L & idx <= p),
                  label = paste(field, "phenotype", i, "1-based in [1,p]"))
    }
  }
})


# =============================================================================
# Memory-mapped X: mapped directly instead of
# being read whole; results equal the in-memory path.
# =============================================================================

test_that("TRexBiobankScreeningSelector on a read-write mmap_matrix equals the in-memory run", {
  set.seed(71)
  n <- 60; p <- 40
  X <- matrix(rnorm(n * p), n, p)
  y <- X[, 1] * 3 - X[, 5] * 2 + rnorm(n)
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  rw <- mem_matrix_from(X, f)
  X0 <- X + 0

  a <- trex_biobank_screening_selector(X, y, trex_biobank_screening_control(tFDR = 0.2, seed = 9)); a$select()
  b <- trex_biobank_screening_selector(rw, y, trex_biobank_screening_control(tFDR = 0.2, seed = 9)); b$select()
  expect_identical(b$selected_indices, a$selected_indices)
  expect_equal(as.matrix(rw), X0, tolerance = 1e-12)
})


test_that("TRexBiobankScreeningSelector takes a memory-mapped Y and only reads it", {
  set.seed(73)
  n <- 80; p <- 40; q <- 4
  X <- matrix(rnorm(n * p), n, p)
  Y <- sapply(seq_len(q), function(k) 4 * X[, k] - 3 * X[, k + 10] + rnorm(n))
  fx <- tempfile(fileext = ".bin")
  fy <- tempfile(fileext = ".bin")
  on.exit(unlink(c(fx, fy)), add = TRUE)
  mx <- mem_matrix_from(X, fx)
  my <- mem_matrix_from(Y, fy)
  ro <- mem_matrix(fy, rows = n, cols = q, mode = "READ_ONLY")
  md5 <- unname(tools::md5sum(fy))
  X0 <- X + 0

  run <- function(design, response) {
    trex_biobank_screening_selector(design, response,
                                    biobank_screening_control = trex_biobank_screening_control(tFDR = 0.2, K = 10,
                                                                                               R_boot = 100,
                                                                                               seed = 9))$select()
  }
  expected <- run(X + 0, Y)
  expect_length(expected, q)

  # Y in a file, in either mode, with X in memory and with X in a file
  for (res in list(run(X + 0, my), run(X + 0, ro), run(mx, ro))) {
    expect_length(res, q)
    for (k in seq_len(q)) {
      expect_identical(res[[k]]$selected_indices, expected[[k]]$selected_indices)
      expect_identical(res[[k]]$method_used, expected[[k]]$method_used)
    }
  }

  # The file of Y is as it was, and the file of X is restored
  expect_identical(as.matrix(ro), Y)
  expect_identical(unname(tools::md5sum(fy)), md5)
  expect_equal(as.matrix(mx), X0, tolerance = 1e-12)

  expect_error(trex_biobank_screening_selector(X + 0, "Y"), "logical vector or matrix, or a memory-mapped matrix")
  short <- mem_matrix_from(Y[-1, ], tempfile(fileext = ".bin"))
  expect_error(trex_biobank_screening_selector(X + 0, short), "Y must have the rows of X")
})


test_that("TRexBiobankScreeningSelector gives every phenotype its own seed", {

  set.seed(42)
  n <- 80
  p <- 40
  seed <- 11
  X <- matrix(rnorm(n * p), n, p)
  y_noise <- rnorm(n)
  biobank <- trex_biobank_screening_control(R_boot = 100, K = 10)
  fields <- c("selected_indices", "selected_indices_ordinary",
              "selected_indices_bootstrap", "estimated_FDR_ordinary",
              "estimated_FDR_bootstrap", "method_used")
  single <- function(run_seed) {
    trex_biobank_screening_selector(X + 0, y_noise,
                                    biobank_screening_control = modifyList(biobank,
                                                                           list(seed = run_seed)))$select()[fields]
  }

  # The dummy draw has to show in the result. The screening of this noise response has few
  # outcomes, and most seeds give the same one, so no fixed number of seeds is sure to show a
  # second one. The single-phenotype runs go on until a seed changes the result.
  limit <- 1000
  singles <- list(single(seed))
  while (length(singles) < limit && identical(singles[[length(singles)]], singles[[1]])) {
    singles[[length(singles) + 1]] <- single(seed + length(singles))
  }
  copies <- length(singles)
  expect_false(identical(singles[[copies]], singles[[1]]), info = "1,000 seeds in a row gave one result")

  # Copies of the response: phenotype k runs with seed + k - 1, and the single-phenotype run
  # with that seed reproduces it. With one shared dummy draw the last copy would equal the first.
  Y <- matrix(y_noise, n, copies)
  multi <- trex_biobank_screening_selector(X + 0, Y,
                                           biobank_screening_control = modifyList(biobank, list(seed = seed)))$select()
  expect_length(multi, copies)
  for (k in seq_len(copies)) {
    for (field in fields) {
      expect_equal(multi[[k]][[field]], singles[[k]][[field]], label = paste("phenotype", k, field))
    }
  }
})


test_that("TRexBiobankScreeningSelector takes the four strategies of the core and refuses HCONCAT and SKIPL", {
  set.seed(11)
  n <- 100
  p <- 60
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1:5] %*% rep(3, 5) + rnorm(n))
  run <- function(strategy) {
    sel <- trex_biobank_screening_selector(X, y,
                                           biobank_screening_control = trex_biobank_screening_control(
                                             K = 10, lloop_strategy = strategy, seed = 3))
    sel$select()$selected_indices
  }
  expect_identical(run("SEEDED"), run("STANDARD"))
  expect_identical(run("PERMUTATION_SEEDED"), run("PERMUTATION"))
  for (strategy in c("HCONCAT", "SKIPL")) {
    expect_error(run(strategy), paste0("TRexBiobankScreeningSelector: lloop_strategy must be STANDARD, SEEDED, ",
                                       "PERMUTATION or PERMUTATION_SEEDED."), fixed = TRUE)
    expect_error(run(strategy), paste0("Got: ", strategy), fixed = TRUE)
  }
})


test_that("TRexBiobankScreeningSelector takes its target from tFDR and is quiet by default", {
  # The defaults of the control follow C++ and Python
  ctrl <- trex_biobank_screening_control()
  expect_identical(ctrl$tFDR, 0.1)
  expect_false(ctrl$verbose)

  # tFDR is the first argument of the control. The old name trex_biobank_control() keeps the order of
  # 2.0.3, the two bounds and the target, so its calls by position keep their meaning
  expect_identical(names(formals(trex_biobank_screening_control))[1:3],
                   c("tFDR", "lower_bound_FDR", "upper_bound_FDR"))
  expect_identical(warning_texts(old <- with_old_names(trex_biobank_control(0.02, 0.1, 0.3))),
                   "trex_biobank_control() is deprecated. Use trex_biobank_screening_control().")
  expect_identical(old[c("lower_bound_FDR", "upper_bound_FDR", "tFDR")],
                   list(lower_bound_FDR = 0.02, upper_bound_FDR = 0.1, tFDR = 0.3))
  # The target of the fallback is tFDR of the control, and its name of 2.0.3 warns
  expect_identical(warning_texts(renamed <- with_old_names(trex_biobank_screening_control(target_FDR_trex = 0.2))),
                   "The argument target_FDR_trex is deprecated. Use tFDR.")
  expect_identical(renamed$tFDR, 0.2)

  set.seed(11)
  n <- 100
  p <- 60
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1:5] %*% rep(3, 5) + rnorm(n))
  # Bounds that no estimate meets, so the fallback runs and reports its target
  never <- trex_biobank_screening_control(lower_bound_FDR = 0.0001, upper_bound_FDR = 0.0002, K = 10, seed = 3)
  run <- function(...) {
    trex_biobank_screening_selector(X, y, modifyList(never, list(...)))$select()
  }
  expect_identical(run()$estimated_FDR, 0.1)
  expect_identical(run(tFDR = 0.2)$estimated_FDR, 0.2)
})


test_that("TRexBiobankScreeningSelector follows the documented decision rule", {
  set.seed(11)
  n <- 100
  p <- 60
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1:5] %*% rep(3, 5) + rnorm(n))
  run <- function(lower, upper, ...) {
    control <- trex_biobank_screening_control(lower_bound_FDR = lower, upper_bound_FDR = upper, K = 10, ..., seed = 3)
    trex_biobank_screening_selector(X, y, control)$select()
  }
  # The rule of the help: a variant is accepted inside the bounds, the larger accepted estimate
  # wins, the bootstrap variant on a tie, and the T-Rex selector runs otherwise
  expected <- function(res, lower, upper) {
    ordinary <- res$estimated_FDR_ordinary
    bootstrap <- res$estimated_FDR_bootstrap
    ok_ordinary <- ordinary >= lower && ordinary <= upper
    ok_bootstrap <- bootstrap >= lower && bootstrap <= upper
    if (ok_bootstrap && (!ok_ordinary || bootstrap >= ordinary)) {
      "Screen-TRex (bootstrap-CI)"
    } else if (ok_ordinary) {
      "Screen-TRex (ordinary)"
    } else {
      "T-Rex (fallback)"
    }
  }
  for (bounds in list(c(0.01, 0.05), c(0.05, 0.15), c(0.1, 0.25), c(0.15, 0.3), c(0.2, 1), c(0.3, 0.5))) {
    res <- run(bounds[1], bounds[2])
    expect_identical(res$method_used, expected(res, bounds[1], bounds[2]))
    expect_identical(res$fallback_used, res$method_used == "T-Rex (fallback)")
  }

  # Both variants are computed for every phenotype, whatever the screening control says
  expect_identical(run(0.05, 0.15, use_bootstrap_ci = TRUE), run(0.05, 0.15, use_bootstrap_ci = FALSE))
})


test_that("TRexBiobankScreeningSelector never accepts an empty screening result", {
  # An empty screening result reports an estimated FDR of 0. An empty set that its window accepts goes
  # to the T-Rex selector (step 2.3 of Algorithm 1), as does one outside the window. The windows from 0
  # accept the estimate 0, the default one does not.
  set.seed(23)
  n <- 80
  p <- 40
  X <- matrix(rnorm(n * p), n, p)
  noise <- rnorm(n)
  # A response orthogonal to the design and to the intercept leaves every variable behind the first dummy
  y <- as.numeric(resid(lm(noise ~ X)))
  for (window in list(c(0, 0.15), c(0, 1), c(0.05, 0.15))) {
    control <- trex_biobank_screening_control(lower_bound_FDR = window[1], upper_bound_FDR = window[2],
                                              R_boot = 100, K = 5, seed = 5)
    res <- trex_biobank_screening_selector(X + 0, y + 0, biobank_screening_control = control)$select()
    label <- paste0("window [", window[1], ", ", window[2], "]")
    expect_length(res$selected_indices_ordinary, 0)
    expect_length(res$selected_indices_bootstrap, 0)
    expect_identical(res$estimated_FDR_ordinary, 0, info = label)
    expect_identical(res$estimated_FDR_bootstrap, 0, info = label)
    expect_true(res$fallback_used, info = label)
    expect_identical(res$method_used, "T-Rex (fallback)")
    expect_equal(res$estimated_FDR, 0.1)   # a fallback result reports the target level tFDR
  }
})
