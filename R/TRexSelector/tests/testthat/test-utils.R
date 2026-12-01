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


test_that("mem_matrix takes the two documented modes and refuses any other string", {
  mat <- matrix(as.double(1:6), nrow = 2, ncol = 3)
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mem_matrix_from(mat, f)

  # The default and the two documented strings
  expect_identical(attr(mem_matrix(f, 2, 3), "mode"), "readwrite")
  expect_identical(attr(mem_matrix(f, 2, 3, mode = "readwrite"), "mode"), "readwrite")
  ro <- mem_matrix(f, 2, 3, mode = "readonly")
  expect_identical(attr(ro, "mode"), "readonly")
  expect_error(ro[1, 1] <- 0, "read-only")

  # An unambiguous abbreviation names its mode, as match.arg() reads it
  expect_identical(attr(mem_matrix(f, 2, 3, mode = "reado"), "mode"), "readonly")

  # A typo gave write access before: it is an error, and the file keeps its data
  for (mode in c("read", "readOnly", "READONLY", "r", "write", "")) {
    expect_error(mem_matrix(f, 2, 3, mode = mode), "should be one of", info = mode)
  }
  expect_error(mem_matrix(f, 2, 3, mode = c("readonly", "readwrite")), "length 1")
  expect_error(mem_matrix(f, 2, 3, mode = 1), "must be")
  expect_equal(as.matrix(ro), mat)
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
