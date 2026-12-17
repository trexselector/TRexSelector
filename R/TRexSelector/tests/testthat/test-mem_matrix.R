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
  # Neighboring elements untouched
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


test_that("mmap_matrix write on read-only matrix raises error", {
  mat <- matrix(as.double(1:12), nrow = 3, ncol = 4)
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mem_matrix_from(mat, f)
  mm_ro <- mem_matrix(f, rows = 3, cols = 4, mode = "READ_ONLY")
  expect_error(mm_ro[1, 1] <- 0.0, regexp = "READ_ONLY, so it cannot be written")
})


test_that("a read-only mmap_matrix reads one element, a row, a column and a block", {
  mat <- matrix(as.double(1:12), nrow = 3, ncol = 4)
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mem_close(mem_matrix_from(mat, f))
  ro <- mem_matrix(f, rows = 3, cols = 4, mode = "READ_ONLY")

  # One element is read through the same access as a block
  for (i in 1:3) {
    for (j in 1:4) {
      expect_identical(ro[i, j], mat[i, j])
    }
  }
  expect_identical(as.numeric(ro[2, ]), mat[2, ])
  expect_identical(as.numeric(ro[, 3]), mat[, 3])
  expect_identical(ro[1:2, 2:3], mat[1:2, 2:3])

  # The handle stays read-only, and an element outside the matrix is an error
  expect_error(ro[1, 1] <- 0, "READ_ONLY, so it cannot be written")
  expect_error(ro[4, 1])
  expect_error(ro[1, 5])
  expect_identical(as.matrix(ro), mat)
})


test_that("mem_matrix takes the two modes in any case and refuses any other string", {
  mat <- matrix(as.double(1:6), nrow = 2, ncol = 3)
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mem_close(mem_matrix_from(mat, f))

  # The default and the two enumerators, in any case
  expect_identical(attr(mem_matrix(f, 2, 3), "mode"), "READ_WRITE")
  for (mode in c("READ_WRITE", "read_write", "Read_Write")) {
    expect_identical(attr(mem_matrix(f, 2, 3, mode = mode), "mode"), "READ_WRITE")
  }
  for (mode in c("READ_ONLY", "read_only", "Read_Only")) {
    ro <- mem_matrix(f, 2, 3, mode = mode)
    expect_identical(attr(ro, "mode"), "READ_ONLY")
    expect_identical(mem_info(ro)$mode, "READ_ONLY")
    expect_error(ro[1, 1] <- 0, "READ_ONLY, so it cannot be written")
  }

  # A string that names no mode is an error, and the file keeps its data
  for (mode in c("read", "r", "write", "", "READ ONLY", "read_onl")) {
    expect_error(mem_matrix(f, 2, 3, mode = mode),
                 "mode must be one of \"READ_WRITE\", \"READ_ONLY\", in any case.", fixed = TRUE, info = mode)
  }
  expect_error(mem_matrix(f, 2, 3, mode = c("READ_ONLY", "READ_WRITE")), "mode must be one of")
  expect_error(mem_matrix(f, 2, 3, mode = 1), "mode must be one of")
  expect_error(mem_matrix(f, 2, 3, mode = NA_character_), "mode must be one of")
  expect_identical(as.matrix(mem_matrix(f, 2, 3, mode = "READ_ONLY")), mat)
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


# =======================================================================================
# mem_create, mem_info, is_mem_matrix and as_mem_matrix
# =======================================================================================

test_that("mem_create gives a new file of zeros, opened read-write", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mm <- mem_create(f, rows = 3, cols = 4)

  expect_s3_class(mm, c("MemoryMappedMatrix", "mmap_matrix"), exact = FALSE)
  expect_identical(dim(mm), c(3L, 4L))
  expect_identical(as.matrix(mm), matrix(0, 3, 4))
  expect_identical(file.size(f), 3 * 4 * 8)
  expect_identical(mem_info(mm)$mode, "READ_WRITE")
  mm[2, 3] <- 7
  expect_identical(mm[2, 3], 7)
})


test_that("mem_create refuses a file that exists unless overwrite is TRUE", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mm <- mem_create(f, rows = 2, cols = 2)
  mm[1, 1] <- 5
  mem_close(mm)

  expect_error(mem_create(f, rows = 2, cols = 2), "exists. Pass overwrite = TRUE", fixed = TRUE)
  # The refused call left the file as it was. The reader is closed, because Windows cannot replace a
  # file that a mapping holds
  reader <- mem_matrix(f, 2, 2, mode = "READ_ONLY")
  expect_identical(as.matrix(reader)[1, 1], 5)
  mem_close(reader)

  again <- mem_create(f, rows = 2, cols = 3, overwrite = TRUE)
  expect_identical(as.matrix(again), matrix(0, 2, 3))
  mem_close(again)
})


test_that("mem_create checks its arguments", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  expect_error(mem_create(c(f, f), 2, 2), "filename must be a single string")
  expect_error(mem_create(1, 2, 2), "filename must be a single string")
  for (bad in list(0, -1, 1.5, NA, "2", c(1, 2))) {
    expect_error(mem_create(f, bad, 2), "rows must be a single whole number >= 1")
    expect_error(mem_create(f, 2, bad), "cols must be a single whole number >= 1")
  }
  expect_error(mem_create(f, 2, 2, overwrite = "yes"), "overwrite must be TRUE or FALSE")
  expect_false(file.exists(f))
})


test_that("mem_release_residency() writes the pages and keeps the matrix", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f))
  X <- matrix(rnorm(64 * 9), 64, 9)
  mm <- mem_create(f, rows = 64, cols = 9)
  for (start in c(1L, 4L, 7L)) {             # a file filled block by block
    mm[, start:(start + 2L)] <- X[, start:(start + 2L)]
    expect_null(mem_release_residency(mm))
  }
  # the pages are in the file, read by a second handle, and the first handle reads them again
  ro <- mem_matrix(f, rows = 64, cols = 9, mode = "READ_ONLY")
  expect_identical(as.matrix(ro), X)
  expect_null(mem_release_residency(ro))
  expect_identical(ro[3, 4], X[3, 4])
  expect_identical(as.matrix(mm), X)
  mem_close(ro)
  mem_close(mm)
  expect_null(mem_release_residency(mm))     # a closed matrix: nothing happens
  expect_error(mem_release_residency(X), "mem_release_residency: x must be a memory-mapped matrix", fixed = TRUE)
})

test_that("mem_info() returns a record of the class MemoryMappedMatrixInfo", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f))
  mm <- mem_create(f, rows = 2, cols = 3)
  info <- mem_info(mm)
  mem_close(mm)
  expect_s3_class(info, c("MemoryMappedMatrixInfo", "trex_record"), exact = TRUE)
  expect_named(info, c("filename", "rows", "cols", "bytes", "mode", "is_open"))
})

test_that("mem_info returns the six facts of the matrix and of its file", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mem_close(mem_matrix_from(matrix(as.double(1:6), 2, 3), f))

  info <- mem_info(mem_matrix(f, rows = 2, cols = 3, mode = "READ_ONLY"))
  expect_named(info, c("filename", "rows", "cols", "bytes", "mode", "is_open"))
  expect_identical(info$filename, f)
  expect_identical(info$rows, 2L)
  expect_identical(info$cols, 3L)
  expect_identical(info$bytes, 48)
  expect_identical(info$mode, "READ_ONLY")
  expect_true(info$is_open)

  expect_identical(mem_info(mem_matrix(f, rows = 2, cols = 3))$mode, "READ_WRITE")
})


test_that("is_mem_matrix tells a handle from every other object", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mm <- mem_create(f, 2, 2)

  expect_true(is_mem_matrix(mm))
  expect_false(is_mem_matrix(matrix(0, 2, 2)))
  expect_false(is_mem_matrix(f))
  expect_false(is_mem_matrix(NULL))

  mem_close(mm)
  expect_true(is_mem_matrix(mm))
})


test_that("as_mem_matrix keeps a handle and writes a numeric matrix to its file", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  X <- matrix(as.double(1:12), 3, 4)

  mm <- as_mem_matrix(X, f)
  expect_true(is_mem_matrix(mm))
  expect_identical(as.matrix(mm), X)
  expect_identical(mem_info(mm)$filename, f)

  # A handle is returned as it is, with or without a file name
  expect_identical(as_mem_matrix(mm), mm)
  expect_identical(as_mem_matrix(mm, tempfile()), mm)

  expect_error(as_mem_matrix(X), "a numeric matrix needs filename")
  expect_error(as_mem_matrix("text", f), "numeric matrix")
})


test_that("the functions of a handle refuse another object", {
  X <- matrix(0, 2, 2)
  expect_error(mem_info(X), "mem_info: x must be a memory-mapped matrix", fixed = TRUE)
  expect_error(mem_close(X), "mem_close: x must be a memory-mapped matrix", fixed = TRUE)
  expect_error(mem_unlink("file.bin"), "mem_unlink: x must be a memory-mapped matrix", fixed = TRUE)
})


# =======================================================================================
# mem_close and mem_unlink
# =======================================================================================

test_that("mem_close writes the data back and leaves a closed handle", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  X <- matrix(as.double(1:12), 3, 4)
  mm <- mem_matrix_from(X, f)
  mm[1, 1] <- 99

  out <- withVisible(mem_close(mm))
  expect_null(out$value)
  expect_false(out$visible)
  expect_true(file.exists(f))

  # The closed handle answers its facts
  expect_identical(dim(mm), c(3L, 4L))
  info <- mem_info(mm)
  expect_false(info$is_open)
  expect_identical(info[c("filename", "rows", "cols", "bytes", "mode")],
                   list(filename = f, rows = 3L, cols = 4L, bytes = 96, mode = "READ_WRITE"))
  expect_output(print(mm), "State: closed", fixed = TRUE)

  # Every access to its data is an error of the library
  expect_error(mm[1, 1], "is closed")
  expect_error(mm[1:2, ], "is closed")
  expect_error(mm[1, 1] <- 0, "is closed")
  expect_error(as.matrix(mm), "is closed")

  # A second call does nothing, and a new handle reads what was written
  expect_no_error(mem_close(mm))
  X[1, 1] <- 99
  expect_identical(as.matrix(mem_matrix(f, 3, 4, mode = "READ_ONLY")), X)
})


test_that("print shows no state line for an open handle", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mm <- mem_create(f, 2, 2)
  expect_false(any(grepl("State", capture.output(print(mm)))))
})


test_that("mem_unlink removes the file and tells whether one was removed", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mm <- mem_create(f, 2, 2)

  first <- withVisible(mem_unlink(mm))
  expect_true(first$value)
  expect_false(first$visible)
  expect_false(file.exists(f))
  expect_false(mem_info(mm)$is_open)
  expect_error(mm[1, 1], "is closed")

  # The file is gone already
  expect_false(mem_unlink(mm))

  # A closed handle of a file that exists removes it as well
  other <- mem_create(f, 2, 2)
  mem_close(other)
  expect_true(mem_unlink(other))
  expect_false(file.exists(f))
})


# =======================================================================================
# The objects that hold a matrix
# =======================================================================================

# The glue function is internal, and a test run against the attached package sees exported names alone.
.holders <- TRexSelector:::mmap_matrix_holders

# A pre-normalized design in a file, opened read-only, so several objects can hold it at once
.held_design <- function(file, n = 60, p = 20) {
  set.seed(21)
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1:3] %*% c(3, -3, 2) + rnorm(n))
  pre <- trex_normalize_design(X, y)
  mem_close(mem_matrix_from(pre$X, file))
  list(X = pre$X, y = pre$y, p = p, n = n, mm = mem_matrix(file, rows = n, cols = p, mode = "READ_ONLY"))
}


test_that("mem_close and mem_unlink refuse while a selector holds the matrix", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  d <- .held_design(f)
  none <- trex_control(K = 5, scaling_mode = "NONE")
  expect_identical(.holders(d$mm), 0L)

  sel <- trex_selector(d$mm, d$y, trex_control = modifyList(none, list(tFDR = 0.2, seed = 3, verbose = FALSE)))
  expect_identical(.holders(d$mm), 1L)
  expect_error(mem_close(d$mm), "mem_close: 1 object still holds the matrix. Remove it first", fixed = TRUE)
  expect_error(mem_unlink(d$mm), "mem_unlink: 1 object still holds the matrix. Remove it first", fixed = TRUE)

  # The refused calls left the matrix open, and the selector works on it
  expect_true(mem_info(d$mm)$is_open)
  expect_true(file.exists(f))
  expect_no_error(sel$select())

  # Without the selector the matrix closes, with no garbage collection by the caller
  rm(sel)
  expect_no_error(mem_close(d$mm))
  expect_false(mem_info(d$mm)$is_open)
})


test_that("every selector that keeps the design counts as a holder", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  d <- .held_design(f)
  none <- trex_control(K = 5, scaling_mode = "NONE")

  # The library allows one selector per matrix between its construction and its run,
  # so each selector runs before the next one is constructed. It holds the matrix afterwards.
  ran <- function(selector) {
    selector$select()
    selector
  }
  biobank <- trex_biobank_screening_control(K = 5, scaling_mode = "NONE")
  held <- list(
    ran(trex_selector(d$mm, d$y, trex_control = modifyList(none, list(tFDR = 0.2, seed = 3, verbose = FALSE)))),
    ran(trex_da_selector(d$mm, d$y,
                         da_control = trex_da_control(tFDR = 0.2, K = 5, scaling_mode = "NONE", seed = 3,
                                                      verbose = FALSE))),
    ran(trex_gvs_selector(d$mm, d$y,
                          gvs_control = trex_gvs_control(tFDR = 0.2, K = 5, scaling_mode = "NONE", seed = 3,
                                                         verbose = FALSE))),
    ran(trex_tikhonov_selector(d$mm, d$y,
                               tikhonov_control = trex_tikhonov_control(tFDR = 0.2, tikhonov_K = diag(d$p),
                                                                        lambda2 = 0.5, K = 5, scaling_mode = "NONE",
                                                                        seed = 3, verbose = FALSE))),
    ran(trex_screening_selector(d$mm, d$y,
                                screening_control = trex_screening_control(K = 5, scaling_mode = "NONE", seed = 3,
                                                                           verbose = FALSE))),
    ran(trex_biobank_screening_selector(d$mm, d$y,
                                        biobank_screening_control = modifyList(biobank, list(tFDR = 0.2, seed = 3)))),
    ran(trex_biobank_screening_selector(d$mm, cbind(d$y, rev(d$y)),
                                        biobank_screening_control = modifyList(biobank, list(tFDR = 0.2, seed = 3))))
  )
  expect_identical(.holders(d$mm), length(held))
  expect_error(mem_close(d$mm), "mem_close: 7 objects still hold the matrix. Remove them first", fixed = TRUE)

  # Each removed selector gives its count back
  held[[1]] <- NULL
  invisible(gc())
  expect_identical(.holders(d$mm), 6L)
  rm(held)
  expect_true(mem_unlink(d$mm))
  expect_identical(.holders(d$mm), 0L)
})


test_that("a response in a file is held by the biobank selector", {
  fx <- tempfile(fileext = ".bin")
  fy <- tempfile(fileext = ".bin")
  on.exit(unlink(c(fx, fy)), add = TRUE)
  d <- .held_design(fx)
  my <- mem_matrix_from(cbind(d$y, rev(d$y)), fy)
  none <- trex_biobank_screening_control(K = 5, scaling_mode = "NONE")

  # The design in memory, the response in a file
  sel <- trex_biobank_screening_selector(d$X + 0, my,
                                         biobank_screening_control = modifyList(none, list(tFDR = 0.2, seed = 3)))
  expect_identical(.holders(my), 1L)
  expect_error(mem_close(my), "1 object still holds the matrix")

  # Both in files
  both <- trex_biobank_screening_selector(d$mm, my,
                                          biobank_screening_control = modifyList(none, list(tFDR = 0.2, seed = 3)))
  expect_identical(c(.holders(d$mm), .holders(my)), c(1L, 2L))

  rm(sel, both)
  expect_true(mem_unlink(my))
  expect_true(mem_unlink(d$mm))
})


test_that("a T-solver holds its design and its dummies", {
  fx <- tempfile(fileext = ".bin")
  fd <- tempfile(fileext = ".bin")
  on.exit(unlink(c(fx, fd)), add = TRUE)
  set.seed(22)
  n <- 30
  X <- matrix(rnorm(n * 8), n, 8)
  D <- matrix(rnorm(n * 6), n, 6)
  y <- as.numeric(X[, 1] * 2 + rnorm(n))
  mx <- mem_matrix_from(X, fx)
  md <- mem_matrix_from(D, fd)
  reader <- tsolver_options(normalize = FALSE, intercept = FALSE)

  solver <- tsolver_lars(mx, md, y, options = reader)
  expect_identical(c(.holders(mx), .holders(md)), c(1L, 1L))

  # A second solver on a matrix in memory holds the dummies alone
  second <- tsolver_omp(X + 0, md, y, options = reader)
  expect_identical(c(.holders(mx), .holders(md)), c(1L, 2L))
  expect_error(mem_unlink(md), "mem_unlink: 2 objects still hold the matrix. Remove them first", fixed = TRUE)
  expect_error(mem_close(mx), "mem_close: 1 object still holds the matrix", fixed = TRUE)

  rm(second)
  expect_error(mem_unlink(md), "1 object still holds the matrix")
  rm(solver)
  expect_true(mem_unlink(md))
  expect_true(mem_unlink(mx))
})


test_that("an MLPCA object holds the matrix of its fit", {
  f <- tempfile(fileext = ".bin")
  f2 <- tempfile(fileext = ".bin")
  on.exit(unlink(c(f, f2)), add = TRUE)
  set.seed(23)
  mm <- mem_matrix_from(matrix(rnorm(40 * 6), 40, 6), f)
  mm2 <- mem_matrix_from(matrix(rnorm(30 * 5), 30, 5), f2)

  pca <- ml_pca()
  expect_identical(.holders(mm), 0L)
  pca$fit(mm, M = 2)
  expect_identical(.holders(mm), 1L)
  expect_error(mem_close(mm), "1 object still holds the matrix")

  # A second fit gives the first matrix back, so the object holds the second one alone
  pca$fit(mm2, M = 2)
  expect_identical(.holders(mm), 0L)
  expect_identical(.holders(mm2), 1L)
  expect_no_error(mem_close(mm))
  expect_error(mem_close(mm2), "1 object still holds the matrix")
  rm(pca)
  expect_no_error(mem_close(mm2))
})


test_that("an object keeps the count of its matrix through every garbage collection", {
  # gctorture() collects at every allocation. A hold that was not protected while its object was built had
  # its finalizer scheduled then, and a later gc() gave the count back while the object still held the matrix.
  on.exit(gctorture(FALSE), add = TRUE)
  f <- tempfile(fileext = ".bin")
  fd <- tempfile(fileext = ".bin")
  on.exit(unlink(c(f, fd)), add = TRUE)
  d <- .held_design(f)
  mem_close(mem_matrix_from(d$X[, rev(seq_len(d$p))], fd))
  md <- mem_matrix(fd, rows = d$n, cols = d$p, mode = "READ_ONLY")
  reader <- tsolver_options(normalize = FALSE, intercept = FALSE)
  none <- trex_control(tFDR = 0.2, scaling_mode = "NONE", seed = 3, verbose = FALSE)
  tsolver_create <- TRexSelector:::tsolver_lars_create
  selector_create <- TRexSelector:::trex_selector_mmap_create
  lost <- c(tsolver = 0L, selector = 0L)
  for (round in 1:30) {
    gctorture(TRUE)
    solver <- tsolver_create(d$mm, md, d$y, reader)
    gctorture(FALSE)
    # A finalizer that a collection scheduled while the object was built runs at the next gc()
    invisible(gc(full = FALSE))
    lost[["tsolver"]] <- lost[["tsolver"]] + 2L - .holders(d$mm) - .holders(md)
    rm(solver)
    invisible(gc())

    gctorture(TRUE)
    selector <- selector_create(d$mm, d$y, none)
    gctorture(FALSE)
    invisible(gc(full = FALSE))
    lost[["selector"]] <- lost[["selector"]] + 1L - .holders(d$mm)
    rm(selector)
    invisible(gc())
  }
  expect_identical(lost, c(tsolver = 0L, selector = 0L))
  expect_identical(c(.holders(d$mm), .holders(md)), c(0L, 0L))
})


test_that("a function that returns its result holds nothing afterwards", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  set.seed(24)
  n <- 50
  X <- matrix(rnorm(n * 12), n, 12)
  y <- as.numeric(X[, 1] * 2 + rnorm(n))
  mm <- mem_matrix_from(X, f)

  # A scaler fit, a ridge fit and the copy to R memory read the file and let it go
  ml_zscore_scaler()$fit(mm)
  fit <- ml_ridge_cv()
  fit$fit(mm, y)
  copy <- as.matrix(mm)
  block <- mm[1:3, 1:4]
  expect_identical(.holders(mm), 0L)
  expect_no_error(mem_close(mm))
})


test_that("a closed handle is refused by every constructor, and the refusal leaves no holder", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  d <- .held_design(f)
  mem_close(d$mm)
  none <- trex_control(K = 5, scaling_mode = "NONE")
  D <- matrix(rnorm(d$n * 4), d$n, 4)

  expect_error(trex_selector(d$mm, d$y, trex_control = modifyList(none, list(verbose = FALSE))), "is closed")
  expect_error(trex_da_selector(d$mm, d$y,
                                da_control = trex_da_control(K = 5, scaling_mode = "NONE",
                                                             verbose = FALSE)), "is closed")
  expect_error(trex_gvs_selector(d$mm, d$y,
                                 gvs_control = trex_gvs_control(K = 5, scaling_mode = "NONE",
                                                                verbose = FALSE)), "is closed")
  expect_error(trex_tikhonov_selector(d$mm, d$y,
                                      tikhonov_control = trex_tikhonov_control(tikhonov_K = diag(d$p), lambda2 = 0.5,
                                                                               K = 5, scaling_mode = "NONE",
                                                                               verbose = FALSE)), "is closed")
  expect_error(trex_screening_selector(d$mm, d$y,
                                       screening_control = trex_screening_control(K = 5, scaling_mode = "NONE",
                                                                                  verbose = FALSE)),
               "is closed")
  biobank <- trex_biobank_screening_control(K = 5, scaling_mode = "NONE")
  expect_error(trex_biobank_screening_selector(d$mm, d$y, biobank_screening_control = biobank),
               "is closed")
  expect_error(trex_biobank_screening_selector(d$X + 0, d$mm, biobank_screening_control = biobank),
               "is closed")
  # The SPCA selector centers its design in place, so its closed handle is a read-write one
  rw <- mem_matrix(f, rows = d$n, cols = d$p)
  mem_close(rw)
  expect_error(trex_spca_selector(rw, trex_spca_control(tFDR = 0.2))$select(), "is closed")
  expect_error(tsolver_lars(d$mm, D, d$y,
                            options = tsolver_options(normalize = FALSE, intercept = FALSE)), "is closed")
  expect_error(tsolver_lars(d$X + 0, d$mm, d$y,
                            options = tsolver_options(normalize = FALSE, intercept = FALSE)), "is closed")
  expect_error(ml_pca()$fit(d$mm, M = 2), "is closed")
  expect_error(ml_zscore_scaler()$fit(d$mm), "is closed")
  expect_error(ml_ridge_cv()$fit(d$mm, d$y), "is closed")

  # A refused constructor may leave a token behind, which the next collection frees
  invisible(gc())
  expect_identical(.holders(d$mm), 0L)
  expect_true(mem_unlink(d$mm))
})

test_that("trex_set_temp_dir() moves the memory-mapped dummies of a selector", {
  set.seed(5)
  X <- matrix(rnorm(40 * 20), 40, 20)
  y <- as.numeric(2 * X[, 1] + rnorm(40))
  base <- tempfile("trex_temp_dir_")
  dir.create(base)
  on.exit({
    trex_set_temp_dir(tempdir())                          # back to the default of the package
    unlink(base, recursive = TRUE)
  }, add = TRUE)
  control <- trex_control(K = 4, use_memory_mapping = TRUE)
  missing <- file.path(base, "missing")
  expect_error(trex_set_temp_dir(missing), paste0("'", missing, "' does not exist"), fixed = TRUE)
  gone <- file.path(base, "gone")
  dir.create(gone)
  trex_set_temp_dir(gone)
  unlink(gone, recursive = TRUE)                          # the folder vanishes after the setter
  expect_error(trex_selector(X, y,
                             trex_control = modifyList(control, list(tFDR = 0.2, seed = 1, verbose = FALSE)))$select(),
               paste0("temporary directory '", gone, "', which does not exist"), fixed = TRUE)
  trex_set_temp_dir(base)
  sel <- trex_selector(X, y, trex_control = modifyList(control, list(tFDR = 0.2, seed = 1, verbose = FALSE)))
  sel$select()
  rm(sel)
  invisible(gc())
  expect_length(list.files(base, pattern = "^trex_memmap_"), 0L)   # the run removed its files
  expect_error(trex_set_temp_dir(c("a", "b")), "temp_dir must be a single string")
})

test_that("trex_get_temp_dir() tells the directory in use, and an empty string is no directory", {
  expect_identical(normalizePath(trex_get_temp_dir()), normalizePath(tempdir()))   # the default of the package
  base <- tempfile("trex_get_temp_dir_")
  dir.create(base)
  on.exit({
    trex_set_temp_dir(tempdir())
    unlink(base, recursive = TRUE)
  }, add = TRUE)
  trex_set_temp_dir(base)
  expect_identical(trex_get_temp_dir(), base)
  # The library reads an empty string as the default of the system, which is not the default of the package
  expect_error(trex_set_temp_dir(""),
               "temp_dir must name a directory. Got: an empty string. Pass tempdir() for the default of the package.",
               fixed = TRUE)
  expect_identical(trex_get_temp_dir(), base)                                      # a refusal changes nothing
  expect_error(trex_set_temp_dir(file.path(base, "missing")), "does not exist or is no directory")
  expect_identical(trex_get_temp_dir(), base)
  trex_set_temp_dir(tempdir())
  expect_identical(normalizePath(trex_get_temp_dir()), normalizePath(tempdir()))
})

test_that("trex_library_version() tells the version of the C++ library", {
  version <- trex_library_version()
  expect_type(version, "character")
  expect_length(version, 1L)
  expect_match(version, "^[0-9]+\\.[0-9]+\\.[0-9]+$")
  expect_false(is.na(numeric_version(version, strict = FALSE)))
})


test_that("a logical index of a memory-mapped matrix stops, as a number where a number belongs", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  mm <- mem_matrix_from(matrix(as.numeric(1:12), 4, 3), f)
  expect_error(mm[TRUE, 2], "the row index must be numeric. Got: a logical value", fixed = TRUE)
  expect_error(mm[1, c(TRUE, FALSE)], "the column index must be numeric. Got: a logical vector of length 2",
               fixed = TRUE)
  expect_error(mm[TRUE, 1] <- 100, "the row index must be numeric", fixed = TRUE)
  expect_identical(as.vector(mm[, 1]), c(1, 2, 3, 4))
  expect_error(mm[NA, 1], "the row index NA is out of bounds", fixed = TRUE)   # a lone NA goes to the bounds
  mem_close(mm)
})


test_that("mem_matrix() keeps a file that holds data as it is", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  first <- mem_matrix_from(matrix(as.numeric(1:20), 4, 5), f)
  expect_error(mem_matrix(f, rows = 2, cols = 3), "has 160 bytes, and the 2 x 3 matrix needs 48", fixed = TRUE)
  expect_error(mem_matrix(f, rows = 100, cols = 100), "has 160 bytes", fixed = TRUE)
  expect_identical(file.size(f), 160)
  expect_identical(first[4, 5], 20)
  mem_close(first)
})


test_that("mem_matrix_from() replaces a mapped file, and the first mapping keeps its bytes", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  first <- mem_matrix_from(matrix(as.numeric(1:20), 4, 5), f)
  second <- tryCatch(mem_matrix_from(matrix(1.5, 2, 3), f), error = function(e) e)
  if (inherits(second, "error")) {
    # Only Windows may refuse (Server 2022 does), and then the file stays and the text names the cause
    expect_identical(.Platform$OS.type, "windows", info = conditionMessage(second))
    expect_match(conditionMessage(second), "could not replace '", fixed = TRUE)
    expect_match(conditionMessage(second), "close that matrix first (mem_close() in R, ", fixed = TRUE)
    expect_identical(file.size(f), 160)
  } else {
    expect_identical(second[2, 3], 1.5)
    expect_identical(file.size(f), 48)
    mem_close(second)
  }
  expect_identical(first[4, 5], 20)
  mem_close(first)
})


test_that("mem_unlink() removes a file that a second handle maps, and that handle keeps its bytes", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  first <- mem_matrix_from(matrix(as.numeric(1:20), 4, 5), f)
  second <- mem_matrix(f, rows = 4, cols = 5)
  removed <- tryCatch(mem_unlink(second), error = function(e) e)
  if (inherits(removed, "error")) {
    # Only Windows may refuse (Server 2022 does), and then the file stays and the text names the cause
    expect_identical(.Platform$OS.type, "windows", info = conditionMessage(removed))
    expect_match(conditionMessage(removed), "could not remove '", fixed = TRUE)
    expect_match(conditionMessage(removed), "close that matrix first (mem_close() in R, ", fixed = TRUE)
    expect_identical(file.size(f), 160)
  } else {
    expect_true(removed)
    expect_false(file.exists(f))
  }
  expect_identical(first[4, 5], 20)
  mem_close(first)
})
