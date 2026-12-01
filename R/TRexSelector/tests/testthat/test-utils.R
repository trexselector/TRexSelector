# =======================================================================================
# Utils - Unit tests for evaluation metric functions
# =======================================================================================


test_that("trex_fdp returns correct values for known inputs", {
  # 1 false discovery out of 3 selected: FDP = 1/3
  expect_equal(trex_fdp(c(1L, 2L, 3L), c(1L, 3L)), 1 / 3)

  # All selected are true positives: FDP = 0
  expect_equal(trex_fdp(c(1L, 3L), c(1L, 3L)), 0.0)

  # All selected are false discoveries: FDP = 1
  expect_equal(trex_fdp(c(2L, 4L), c(1L, 3L)), 1.0)
})


test_that("trex_fdp returns 0 for an empty selection", {
  expect_equal(trex_fdp(integer(0), c(1L, 2L)), 0.0)
  expect_equal(trex_fdp(integer(0), integer(0)), 0.0)
})


test_that("trex_fdp returns 1 for a selection under an empty true support", {
  # Null model: every selected variable is a false positive
  expect_equal(trex_fdp(c(1L, 2L), integer(0)), 1.0)
  expect_equal(trex_fdp(7L, integer(0)), 1.0)

  # The dense metric gives the same value for the null model
  expect_equal(trex_fdp_dense(c(1.0, 2.0, 0.0), c(0.0, 0.0, 0.0)), 1.0)
})


test_that("trex_fdp is the share of false positives among the selected, also for empty sets", {
  cases <- list(
    list(selected = integer(0), support = integer(0)),
    list(selected = integer(0), support = 1:3),
    list(selected = 1:3, support = integer(0)),
    list(selected = c(1L, 4L), support = 1:3),
    list(selected = 1:3, support = 1:3)
  )
  for (case in cases) {
    expected <- length(setdiff(case$selected, case$support)) / max(length(case$selected), 1)
    expect_equal(trex_fdp(case$selected, case$support), expected)

    # FDP and precision of a non-empty selection sum to one
    if (length(case$selected) > 0) {
      expect_equal(trex_fdp(case$selected, case$support) +
                     trex_precision(case$selected, case$support), 1.0)
    }
  }
})


test_that("trex_tpp returns correct values for known inputs", {
  # Both true support found: TPP = 1
  expect_equal(trex_tpp(c(1L, 2L, 3L), c(1L, 3L)), 1.0)

  # Only 1 of 2 true positives found: TPP = 0.5
  expect_equal(trex_tpp(c(1L, 4L), c(1L, 3L)), 0.5)

  # None of the true support selected: TPP = 0
  expect_equal(trex_tpp(c(2L, 4L), c(1L, 3L)), 0.0)
})


test_that("trex_tpp returns 0 for empty inputs", {
  expect_equal(trex_tpp(integer(0), c(1L, 2L)), 0.0)
  expect_equal(trex_tpp(c(1L, 2L), integer(0)), 0.0)
})


test_that("trex_precision returns correct values for known inputs", {
  # 2 of 3 selected are true positives: precision = 2/3
  expect_equal(trex_precision(c(1L, 2L, 3L), c(1L, 3L)), 2 / 3)

  # All selected are true positives: precision = 1
  expect_equal(trex_precision(c(1L, 3L), c(1L, 3L)), 1.0)

  # No selected are true positives: precision = 0
  expect_equal(trex_precision(c(2L, 4L), c(1L, 3L)), 0.0)
})


test_that("trex_precision returns 0 for empty inputs", {
  expect_equal(trex_precision(integer(0), c(1L, 2L)), 0.0)
  expect_equal(trex_precision(c(1L, 2L), integer(0)), 0.0)
})


test_that("trex_recall returns correct values for known inputs", {
  # Both true support found: recall = 1
  expect_equal(trex_recall(c(1L, 2L, 3L), c(1L, 3L)), 1.0)

  # Only 1 of 2 found: recall = 0.5
  expect_equal(trex_recall(c(1L, 4L), c(1L, 3L)), 0.5)

  # None found: recall = 0
  expect_equal(trex_recall(c(2L, 4L), c(1L, 3L)), 0.0)
})


test_that("trex_recall returns 0 for empty inputs", {
  expect_equal(trex_recall(integer(0), c(1L, 2L)), 0.0)
  expect_equal(trex_recall(c(1L, 2L), integer(0)), 0.0)
})


test_that("trex_fdp_dense returns correct values for known inputs", {
  beta_hat <- c(1.0, 0.0, 1.0, 1.0)   # positions 1, 3, 4 non-zero
  beta     <- c(1.0, 0.0, 0.0, 1.0)   # true support: positions 1, 4

  # 1 false discovery (position 3) out of 3 selected: FDP = 1/3
  expect_equal(trex_fdp_dense(beta_hat, beta), 1 / 3)

  # All estimates match support: FDP = 0
  expect_equal(trex_fdp_dense(c(1.0, 0.0, 1.0), c(1.0, 0.0, 1.0)), 0.0)

  # All selected are false discoveries: FDP = 1
  expect_equal(trex_fdp_dense(c(0.0, 1.0, 0.0), c(1.0, 0.0, 1.0)), 1.0)
})


test_that("trex_fdp_dense returns 0 when nothing is selected", {
  expect_equal(trex_fdp_dense(c(0.0, 0.0), c(1.0, 0.0)), 0.0)
})


test_that("the numerical zero of the dense metrics is machine epsilon by default", {
  beta <- c(1.0, 0.0, 0.0)
  # 5e-16 lies between machine epsilon and 1e-15, the default of the versions before 2.1.0
  beta_hat <- c(1.0, 5e-16, 0.0)
  expect_equal(trex_fdp_dense(beta_hat, beta), 0.5)
  expect_equal(trex_fdp_dense(beta_hat, beta, eps = 1e-15), 0.0)
  expect_equal(trex_tpp_dense(c(5e-16, 0.0), c(1.0, 0.0)), 1.0)
  expect_equal(trex_tpp_dense(c(5e-16, 0.0), c(1.0, 0.0), eps = 1e-15), 0.0)

  # A coefficient at machine epsilon counts as zero
  expect_equal(trex_fdp_dense(c(1.0, .Machine$double.eps, 0.0), beta), 0.0)

  # The default stands in the R functions
  expect_identical(formals(trex_fdp_dense)$eps, quote(.Machine$double.eps))
  expect_identical(formals(trex_tpp_dense)$eps, quote(.Machine$double.eps))
})


test_that("trex_tpp_dense returns correct values for known inputs", {
  beta_hat <- c(1.0, 0.0, 1.0, 1.0)
  beta     <- c(1.0, 0.0, 0.0, 1.0)

  # Both true positives (positions 1 and 4) recovered: TPP = 1
  expect_equal(trex_tpp_dense(beta_hat, beta), 1.0)

  # Only position 1 of 2 true positives found: TPP = 0.5
  expect_equal(trex_tpp_dense(c(1.0, 0.0, 0.0), c(1.0, 0.0, 1.0)), 0.5)

  # No true positive found: TPP = 0
  expect_equal(trex_tpp_dense(c(0.0, 1.0, 0.0), c(1.0, 0.0, 1.0)), 0.0)
})


test_that("metric functions return values in [0, 1]", {
  set.seed(1)
  selected <- sample(1:50, 10)
  support  <- sample(1:50, 10)

  expect_gte(trex_fdp(selected, support), 0.0)
  expect_lte(trex_fdp(selected, support), 1.0)

  expect_gte(trex_tpp(selected, support), 0.0)
  expect_lte(trex_tpp(selected, support), 1.0)

  expect_gte(trex_precision(selected, support), 0.0)
  expect_lte(trex_precision(selected, support), 1.0)

  expect_gte(trex_recall(selected, support), 0.0)
  expect_lte(trex_recall(selected, support), 1.0)
})


# =======================================================================================
# mmap_matrix - Element access (read) and write tests
# =======================================================================================

test_that("mmap_matrix single element read returns plain scalar", {
  mat <- matrix(as.double(1:20), nrow = 4, ncol = 5)
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mm <- mem_matrix_from(mat, f)

  # Must return a plain numeric, not a 1x1 matrix
  val <- mm[2, 3]
  expect_type(val, "double")
  expect_false(is.matrix(val))
  expect_equal(val, mat[2, 3])
})


test_that("mmap_matrix single element write round-trips correctly", {
  mat <- matrix(as.double(1:20), nrow = 4, ncol = 5)
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mm <- mem_matrix_from(mat, f)

  mm[2, 3] <- 99.0
  expect_equal(mm[2, 3], 99.0)
  # Neighbouring elements untouched
  expect_equal(mm[1, 3], mat[1, 3])
  expect_equal(mm[2, 4], mat[2, 4])
})


test_that("mmap_matrix block write round-trips correctly", {
  mat <- matrix(as.double(0), nrow = 4, ncol = 5)
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mm <- mem_matrix_from(mat, f)

  block <- matrix(as.double(1:6), nrow = 2, ncol = 3)
  mm[1:2, 2:4] <- block
  expect_equal(mm[1:2, 2:4], block)
  # Untouched region remains zero
  expect_equal(mm[3, 1], 0.0)
})


test_that("mmap_matrix write on readonly matrix raises error", {
  mat <- matrix(as.double(1:12), nrow = 3, ncol = 4)
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mem_matrix_from(mat, f)
  mm_ro <- mem_matrix(f, rows = 3, cols = 4, mode = "readonly")
  expect_error(mm_ro[1, 1] <- 0.0, regexp = "read-only")
})


test_that("mmap_matrix element access respects bounds", {
  mat <- matrix(as.double(1:6), nrow = 2, ncol = 3)
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mm <- mem_matrix_from(mat, f)

  expect_error(mm[3, 1])  # row out of bounds
  expect_error(mm[1, 4])  # col out of bounds
  expect_error(mm[3, 1] <- 0.0)
  expect_error(mm[1, 4] <- 0.0)
})
