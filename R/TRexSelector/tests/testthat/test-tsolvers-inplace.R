# =============================================================================
# test-tsolvers-inplace.R
# =============================================================================
#
# The in-place writer/reader contract of the R6 T-solvers.
#
# The solvers map the R matrices (and memory-mapped files) without copying.
#   - A WRITER (normalize or intercept TRUE) centers / scales X and D in place,
#     visible on the caller's matrix, and holds a claim on both until
#     $restore() or garbage collection; a second writer on a claimed matrix is
#     an error.
#   - A READER (both FALSE) never writes and never claims.
#   - $restore() writes X and D back (idempotent), releases the claim, and the
#     fitted path stays available; the GC finalizer restores a writer that was
#     never restored.
#   - y is never written.
# Mirrors cpp/tests/test_tsolvers/ad/test_tsolvers_buffer_guard.cpp.
# =============================================================================

n <- 60L
p <- 8L
d <- 8L
set.seed(7)
X <- matrix(rnorm(n * p), n, p)
D <- matrix(rnorm(n * d), n, d)
y <- X[, 1] * 3.0 + X[, 2] * (-2.0) + rnorm(n)

writer <- tsolver_options(normalize = TRUE, intercept = TRUE)
reader <- tsolver_options(normalize = FALSE, intercept = FALSE)


test_that("a writer preprocesses the caller's X and D in place and restore() undoes it", {
  X0 <- X + 0; D0 <- D + 0; y0 <- y + 0          # snapshots for the comparison
  s <- tsolver_lars(X, D, y, options = writer)

  # In place: the caller's matrices are now centered and unit-norm
  expect_false(isTRUE(all.equal(X, X0)))
  expect_false(isTRUE(all.equal(D, D0)))
  expect_equal(colMeans(X), rep(0, p), tolerance = 1e-12)
  expect_equal(sqrt(colSums(X^2)), rep(1, p), tolerance = 1e-12)
  expect_identical(y, y0)                         # y is never written

  s$execute_step(T_stop = 4)
  nsteps <- s$get_num_steps()
  beta <- s$get_beta()

  s$restore()
  expect_equal(X, X0, tolerance = 1e-12)
  expect_equal(D, D0, tolerance = 1e-12)
  # The fitted path stays available after restore()
  expect_identical(s$get_num_steps(), nsteps)
  expect_identical(s$get_beta(), beta)

  # Idempotent: a second restore() leaves the data where it is
  X1 <- X + 0
  s$restore()
  expect_identical(X, X1)
})


test_that("a second writer on a claimed matrix is an error; readers are fine; restore() releases", {
  s1 <- tsolver_lars(X, D, y, options = writer)
  on.exit(s1$restore(), add = TRUE)

  expect_error(tsolver_lars(X, D, y, options = writer), "already held")
  expect_error(tsolver_omp(X, D, y, options = writer), "already held")
  expect_error(trex_selector(X, y,
                             trex_control = trex_control(tFDR = 0.2, K = 3, verbose = FALSE)),
               "TRexSelector: the input matrix X is already held by another live", fixed = TRUE)

  # A reader coexists with the writer (and runs on the preprocessed data)
  r <- tsolver_stagewise(X, D, y, options = reader)
  expect_no_error(r$execute_step(T_stop = 3))

  # After restore() the matrix is free for the next writer
  s1$restore()
  s2 <- tsolver_lasso(X, D, y, options = writer)
  expect_no_error(s2$execute_step(T_stop = 3))
  s2$restore()
})


test_that("garbage collection restores a writer that was never restored", {
  X0 <- X + 0
  local({
    s <- tsolver_lars(X, D, y, options = writer)
    s$execute_step(T_stop = 3)
    expect_false(isTRUE(all.equal(X, X0)))
  })
  gc()                                            # runs the finalizer
  expect_equal(X, X0, tolerance = 1e-12)
  # ... and released the claim
  s <- tsolver_lars(X, D, y, options = writer)
  s$restore()
})


test_that("a writer that resumed from a checkpoint restores with the archived statistics", {
  ck <- tempfile(fileext = ".bin")
  on.exit(unlink(ck), add = TRUE)
  X0 <- X + 0; D0 <- D + 0

  s1 <- tsolver_stagewise(X, D, y, options = writer)
  s1$execute_step(T_stop = 3)
  s1$save(ck)
  s1$restore()

  # The same object type, constructed as a writer on the raw data, then loaded
  s2 <- tsolver_stagewise(X, D, y, options = writer)
  s2$load(ck)
  expect_identical(s2$get_num_steps(), s1$get_num_steps())
  s2$execute_step(T_stop = 6)
  s2$restore()
  expect_equal(X, X0, tolerance = 1e-12)
  expect_equal(D, D0, tolerance = 1e-12)
})


test_that("a damaged file is refused with the solver and the file named, and the solver keeps its state", {
  ck <- tempfile(fileext = ".bin")
  cut <- tempfile(fileext = ".bin")
  on.exit(unlink(c(ck, cut)), add = TRUE)
  s1 <- tsolver_stagewise(X, D, y, options = reader)
  s1$execute_step(T_stop = 3)
  s1$save(ck)
  bytes <- readBin(ck, "raw", file.size(ck))
  writeBin(bytes[seq_len(length(bytes) %/% 2)], cut)
  s2 <- tsolver_stagewise(X, D, y, options = reader)
  s2$execute_step(T_stop = 1)
  path <- s2$get_beta_path()
  expect_error(s2$load(cut), paste0("load() of '", cut, "': the file is damaged"), fixed = TRUE)
  expect_identical(s2$get_beta_path(), path)
})


test_that("pre-scaled readers: reference, checkpoint and resumed paths are bit-identical", {
  ck <- tempfile(fileext = ".bin")
  on.exit(unlink(ck), add = TRUE)
  X0 <- X + 0; D0 <- D + 0

  sx <- ml_lp_norm_scaler(); sx$fit_transform_inplace(X)
  sd <- ml_lp_norm_scaler(); sd$fit_transform_inplace(D)
  on.exit({ sx$inverse_transform_inplace(X); sd$inverse_transform_inplace(D) }, add = TRUE)

  ref <- tsolver_stagewise(X, D, y, options = reader)
  ref$execute_step(T_stop = 10)

  part <- tsolver_stagewise(X, D, y, options = reader)
  part$execute_step(T_stop = 4)
  part$save(ck)

  res <- tsolver_stagewise(X, D, y, options = reader)
  res$load(ck)
  res$execute_step(T_stop = 10)

  expect_identical(ref$get_num_steps(), res$get_num_steps())
  expect_identical(ref$get_actions(), res$get_actions())
  expect_identical(ref$get_beta(), res$get_beta())

  # Readers never claimed: a writer may take the matrices right away, and it warns for X and D
  texts <- warning_texts(w <- tsolver_lars(X, D, y, options = writer))
  expect_length(texts, 2L)
  expect_match(texts, "^TLARS: the input matrix [XD] was already centered and unit-norm")
  w$restore()

  sx$inverse_transform_inplace(X); sd$inverse_transform_inplace(D)
  expect_equal(X, X0, tolerance = 1e-12)
  expect_equal(D, D0, tolerance = 1e-12)
})


test_that("a memory-mapped X is preprocessed in the file and restored there", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  X0 <- X + 0
  mm <- mem_matrix_from(X, f)
  expect_equal(as.matrix(mm), X0, tolerance = 0)

  s <- tsolver_lars(mm, D, y, options = writer)
  Xf <- as.matrix(mm)
  expect_false(isTRUE(all.equal(Xf, X0)))       # the file was written in place
  expect_equal(colMeans(Xf), rep(0, p), tolerance = 1e-12)
  expect_identical(X, X0)                         # the R matrix is untouched

  s$execute_step(T_stop = 3)
  expect_gt(s$get_num_steps(), 0L)

  # The file is claimed like a matrix
  expect_error(tsolver_lars(mm, D, y, options = writer), "already held")

  s$restore()
  expect_equal(as.matrix(mm), X0, tolerance = 1e-12)
})


test_that("a memory-mapped D is preprocessed in the file and restored there", {
  fx <- tempfile(fileext = ".bin")
  fd <- tempfile(fileext = ".bin")
  on.exit(unlink(c(fx, fd)), add = TRUE)
  X0 <- X + 0; D0 <- D + 0
  mx <- mem_matrix_from(X, fx)
  md <- mem_matrix_from(D, fd)

  s <- tsolver_lars(mx, md, y, options = writer)
  Df <- as.matrix(md)
  expect_false(isTRUE(all.equal(Df, D0)))        # the file was written in place
  expect_equal(colMeans(Df), rep(0, d), tolerance = 1e-12)
  expect_equal(sqrt(colSums(Df^2)), rep(1, d), tolerance = 1e-12)
  expect_identical(D, D0)                         # the R matrix is untouched

  # The run on the two files equals the run in memory
  ref <- tsolver_lars(X + 0, D + 0, y, options = writer)
  ref$execute_step(T_stop = 3)
  s$execute_step(T_stop = 3)
  expect_identical(s$get_beta(), ref$get_beta())
  ref$restore()

  # The file of D is claimed like a matrix
  expect_error(tsolver_lars(X + 0, md, y, options = writer), "already held")

  s$restore()
  expect_equal(as.matrix(mx), X0, tolerance = 1e-12)
  expect_equal(as.matrix(md), D0, tolerance = 1e-12)

  # Either of the two may be the memory-mapped one. The run takes a fresh file of D: the file
  # above was restored up to rounding, so a run on it equals the run in memory up to rounding only
  fd2 <- tempfile(fileext = ".bin")
  on.exit(unlink(fd2), add = TRUE)
  md2 <- mem_matrix_from(D, fd2)
  only_d <- tsolver_lars(X + 0, md2, y, options = writer)
  only_d$execute_step(T_stop = 3)
  expect_identical(only_d$get_beta(), ref$get_beta())
  only_d$restore()
  expect_equal(as.matrix(md2), D0, tolerance = 1e-12)

  expect_error(tsolver_lars(X, "D", y), "D must be a numeric matrix or a memory-mapped matrix")
})


test_that("a reader runs on read-only files for X and D and a writer is refused", {
  fx <- tempfile(fileext = ".bin")
  fd <- tempfile(fileext = ".bin")
  on.exit(unlink(c(fx, fd)), add = TRUE)
  unit_columns <- function(M) {
    M <- sweep(M, 2, colMeans(M))
    sweep(M, 2, sqrt(colSums(M^2)), "/")
  }
  Xs <- unit_columns(X)
  Ds <- unit_columns(D)
  yc <- y - mean(y)
  mem_matrix_from(Xs, fx)
  mem_matrix_from(Ds, fd)
  ro <- mem_matrix(fx, rows = n, cols = p, mode = "READ_ONLY")
  rod <- mem_matrix(fd, rows = n, cols = d, mode = "READ_ONLY")
  md5 <- unname(tools::md5sum(c(fx, fd)))

  # A writer standardizes the files in place. The message names the way out.
  expect_error(tsolver_lars(ro, rod, yc, options = writer),
               "READ_ONLY.*normalize and intercept off")
  expect_error(tsolver_lars(ro, Ds + 0, yc, options = tsolver_options(normalize = FALSE)),
               "READ_ONLY")
  expect_error(tsolver_lars(ro, Ds + 0, yc, options = tsolver_options(intercept = FALSE)),
               "READ_ONLY")
  expect_error(tsolver_lars(Xs + 0, rod, yc, options = writer), "READ_ONLY")

  # A reader equals the run in memory, with one or both of X and D in a file
  ref <- tsolver_lars(Xs + 0, Ds + 0, yc, options = reader)
  ref$execute_step(T_stop = 3)
  for (make in list(function() tsolver_lars(ro, rod, yc, options = reader),
                    function() tsolver_lars(ro, Ds + 0, yc, options = reader),
                    function() tsolver_lars(Xs + 0, rod, yc, options = reader))) {
    s <- make()
    s$execute_step(T_stop = 3)
    expect_identical(s$get_beta(), ref$get_beta())
    s$restore()   # a reader has nothing to write back
  }

  # Every solver class takes the two files as a reader
  groups <- rep(1:4, each = 2)
  K <- diag(p)
  readers <- list(
    function() tsolver_lasso(ro, rod, yc, options = reader),
    function() tsolver_stepwise(ro, rod, yc, options = reader),
    function() tsolver_stagewise(ro, rod, yc, options = reader),
    function() tsolver_enet(ro, rod, yc, options = reader),
    function() tsolver_enet_aug(ro, rod, yc, options = reader),
    function() tsolver_ienet(ro, rod, yc, groups, options = reader),
    function() tsolver_ienet_aug(ro, rod, yc, groups, options = reader),
    function() tsolver_tiknet(ro, rod, yc, K, options = reader),
    function() tsolver_omp(ro, rod, yc, options = reader),
    function() tsolver_gp(ro, rod, yc, options = reader),
    function() tsolver_acgp(ro, rod, yc, options = reader),
    function() tsolver_mp(ro, rod, yc, options = reader),
    function() tsolver_ools(ro, rod, yc, options = reader),
    function() tsolver_ncgmp(ro, rod, yc, options = reader),
    function() tsolver_afs(ro, rod, yc, options = reader)
  )
  for (make in readers) {
    solver <- make()
    expect_no_error(solver$execute_step(T_stop = 2))
  }

  # The files are as they were
  expect_identical(as.matrix(ro), Xs)
  expect_identical(as.matrix(rod), Ds)
  expect_identical(unname(tools::md5sum(c(fx, fd))), md5)
})


# A saved LARS state after two dummies, and the data it was built on
.saved_lars <- function(file, X0, D0, y, options = tsolver_options()) {
  saved <- tsolver_lars(X0 + 0, D0 + 0, y, options = options)
  saved$execute_step(2)
  saved$save(file)
  invisible(NULL)
}


test_that("load() into a writer on the same data resumes the path of an uninterrupted run", {
  set.seed(7)
  n <- 50
  p <- 8
  X0 <- matrix(rnorm(n * p, mean = 3, sd = 2), n, p)
  D0 <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X0[, 1] * 2 - X0[, 2] + rnorm(n))
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)

  uninterrupted <- tsolver_lars(X0 + 0, D0 + 0, y, options = tsolver_options())
  uninterrupted$execute_step(4)
  reference <- uninterrupted$get_beta_path()
  rm(uninterrupted)
  .saved_lars(f, X0, D0, y)
  invisible(gc())

  X <- X0 + 0
  D <- D0 + 0
  resumed <- tsolver_lars(X, D, y, options = tsolver_options())
  resumed$load(f)
  resumed$execute_step(4)
  expect_identical(resumed$get_beta_path(), reference)

  # The writer keeps the duty to write back and gives the matrices back intact
  rm(resumed)
  invisible(gc())
  expect_equal(X, X0, tolerance = 1e-12)
  expect_equal(D, D0, tolerance = 1e-12)
})


test_that("load() into a T-ENET or T-IENET writer on the same data continues as the saver", {
  set.seed(9)
  n <- 50
  p <- 8
  X0 <- matrix(rnorm(n * p, mean = 3, sd = 2), n, p)
  D0 <- matrix(rnorm(n * p, mean = -1), n, p)
  y <- as.numeric(X0[, 1] * 2 - X0[, 2] + rnorm(n))
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  o <- tsolver_options(lambda2 = 0.5)
  makers <- list(
    function(X, D) tsolver_enet(X, D, y, options = o),
    function(X, D) tsolver_ienet(X, D, y, groups = rep(seq_len(p / 2), each = 2), options = o)
  )
  for (make in makers) {
    X1 <- X0 + 0
    D1 <- D0 + 0
    saver <- make(X1, D1)
    saver$execute_step(2)
    saver$save(f)
    X2 <- X0 + 0
    D2 <- D0 + 0
    loader <- make(X2, D2)
    loader$load(f)
    expect_true(loader$holds_preprocessed())
    saver$execute_step(4)
    loader$execute_step(4)
    expect_gt(loader$get_num_steps(), 2)
    expect_identical(loader$get_actions(), saver$get_actions())
    expect_identical(loader$get_beta_path(), saver$get_beta_path())
    expect_identical(loader$get_lambda(), saver$get_lambda())

    # The writer gives its matrices back intact
    rm(loader)
    invisible(gc())
    expect_equal(X2, X0, tolerance = 1e-12)
    expect_equal(D2, D0, tolerance = 1e-12)
  }
})


test_that("load() into a built augmented solver at lambda2 = 0 continues as the saver and refuses another p", {
  # At lambda2 = 0 the inner solver preprocesses the copies of the augmented solver in place
  set.seed(11)
  n <- 50
  p <- 8
  raw <- function(n, p) {
    X0 <- matrix(rnorm(n * p, mean = 3, sd = 2), n, p)
    list(X = X0, D = matrix(rnorm(n * p, mean = -1), n, p), y = as.numeric(X0[, 1] * 2 - X0[, 2] + rnorm(n)))
  }
  a <- raw(n, p)
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  makers <- list(
    function(r, o) tsolver_enet_aug(r$X + 0, r$D + 0, r$y, options = o),
    function(r, o) tsolver_ienet_aug(r$X + 0, r$D + 0, r$y, groups = rep(seq_len(ncol(r$X) / 2), each = 2),
                                     options = o)
  )
  for (use_lars in c(FALSE, TRUE)) {
    o <- tsolver_options(lambda2 = 0, tenet_aug_use_lars = use_lars)
    for (make in makers) {
      saver <- make(a, o)
      saver$execute_step(2)
      saver$save(f)
      loader <- make(a, o)
      loader$execute_step(1)
      loader$load(f)
      saver$execute_step(4)
      loader$execute_step(4)
      expect_identical(loader$get_actions(), saver$get_actions())
      expect_identical(loader$get_beta_path(), saver$get_beta_path())

      # A state of another n loads, as the static load of C++ takes it
      other_n <- make(raw(70, p), o)
      other_n$execute_step(2)
      other_n$save(f)
      loader$load(f)
      other_n$execute_step(4)
      loader$execute_step(4)
      expect_identical(loader$get_beta_path(), other_n$get_beta_path())

      # Another p is refused before anything changes
      other_p <- make(raw(n, 6), o)
      other_p$execute_step(2)
      other_p$save(f)
      path <- loader$get_beta_path()
      expect_error(loader$load(f), "of the saved")
      expect_identical(loader$get_beta_path(), path)
      loader$execute_step(5)
      expect_gt(loader$get_num_steps(), 0)
    }
  }
})


test_that("load() into a reader refuses a broken file and other sizes and changes nothing", {
  set.seed(13)
  n <- 40
  p <- 6
  raw <- function(n, p) {
    X0 <- matrix(rnorm(n * p), n, p)
    list(X = X0, D = matrix(rnorm(n * p), n, p), y = as.numeric(X0[, 1] - X0[, 2] + rnorm(n)))
  }
  a <- raw(n, p)
  f <- tempfile(fileext = ".bin")
  cut <- tempfile(fileext = ".bin")
  on.exit(unlink(c(f, cut)), add = TRUE)
  saver <- tsolver_lars(a$X, a$D, a$y, options = reader)
  saver$execute_step(2)
  saver$save(f)
  bytes <- readBin(f, "raw", file.size(f))
  twin <- tsolver_lars(a$X, a$D, a$y, options = reader)
  twin$execute_step(1)
  solver <- tsolver_lars(a$X, a$D, a$y, options = reader)
  solver$execute_step(1)
  path <- solver$get_beta_path()

  # A file cut short
  for (keep in round(length(bytes) * c(0.3, 0.5, 0.9))) {
    writeBin(bytes[seq_len(keep)], cut)
    expect_error(solver$load(cut))
    expect_identical(solver$get_beta_path(), path)
  }

  # Another p, and another n
  for (b in list(raw(n, p + 2), raw(2 * n, p))) {
    other <- tsolver_lars(b$X, b$D, b$y, options = reader)
    other$execute_step(2)
    other$save(f)
    expect_error(solver$load(f), "of the saved")
    expect_identical(solver$get_beta_path(), path)
  }

  # The solver continues as its twin
  solver$execute_step(4)
  twin$execute_step(4)
  expect_identical(solver$get_actions(), twin$get_actions())
  expect_identical(solver$get_beta_path(), twin$get_beta_path())
})


test_that("load() keeps the thread budget of the solver", {
  set.seed(17)
  n <- 50
  p <- 8
  X0 <- matrix(rnorm(n * p, mean = 3, sd = 2), n, p)
  D0 <- matrix(rnorm(n * p, mean = -1), n, p)
  y0 <- as.numeric(X0[, 1] * 2 - X0[, 2] + rnorm(n))
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  groups <- rep(seq_len(p / 2), each = 2)
  makers <- list(
    function() tsolver_lars(X0 + 0, D0 + 0, y0, options = writer),
    function() tsolver_lars(X0 + 0, D0 + 0, y0, options = reader),
    function() tsolver_enet_aug(X0 + 0, D0 + 0, y0, options = tsolver_options(lambda2 = 0)),
    function() tsolver_ienet_aug(X0 + 0, D0 + 0, y0, groups = groups, options = tsolver_options(lambda2 = 0))
  )
  for (make in makers) {
    saver <- make()
    saver$execute_step(2)
    saver$save(f)
    solver <- make()
    solver$set_num_threads(2)
    solver$load(f)
    expect_equal(solver$get_num_threads(), 2)
  }
})


test_that("load() refuses a writer on other data or with other options and changes nothing", {
  set.seed(3)
  n <- 40
  p <- 6
  Xa <- matrix(rnorm(n * p, mean = 5, sd = 3), n, p)
  Da <- matrix(rnorm(n * p, mean = 2), n, p)
  y <- as.numeric(Xa[, 1] + rnorm(n))
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  .saved_lars(f, Xa, Da, y)
  invisible(gc())

  # Other data
  Xb <- matrix(rnorm(n * p, mean = -4, sd = 0.5), n, p)
  Db <- matrix(rnorm(n * p, mean = 1), n, p)
  Xb0 <- Xb + 0
  Db0 <- Db + 0
  b <- tsolver_lars(Xb, Db, y, options = tsolver_options())
  path <- b$get_beta_path()
  expect_error(b$load(f), "built on other data or with other options")
  expect_identical(b$get_beta_path(), path)
  rm(b)
  invisible(gc())
  expect_equal(Xb, Xb0, tolerance = 1e-12)
  expect_equal(Db, Db0, tolerance = 1e-12)

  # The same data with other options
  Xc <- Xa + 0
  Dc <- Da + 0
  c_solver <- tsolver_lars(Xc, Dc, y, options = tsolver_options(scaling_mode = "ZSCORE"))
  expect_error(c_solver$load(f), "built on other data or with other options")
  rm(c_solver)
  invisible(gc())
  expect_equal(Xc, Xa, tolerance = 1e-12)
  expect_equal(Dc, Da, tolerance = 1e-12)
})


test_that("holds_preprocessed() is TRUE for a writer until restore() and FALSE for a reader", {
  w <- tsolver_lars(X + 0, D + 0, y, options = writer)
  expect_true(w$holds_preprocessed())
  w$restore()
  expect_false(w$holds_preprocessed())
  r <- tsolver_lars(X + 0, D + 0, y, options = reader)
  expect_false(r$holds_preprocessed())
})


test_that("reconnect() refuses a writer for other matrices and lets it rebind to its own", {
  X1 <- X + 0
  D1 <- D + 0
  w <- tsolver_lars(X1, D1, y, options = writer)
  w$execute_step(T_stop = 2)
  X2 <- X + 0
  D2 <- D + 0
  expect_error(w$reconnect(X2, D2), "restore() gives them back first", fixed = TRUE)
  # The refused call changed nothing
  expect_identical(w$X, X1)
  expect_identical(X2, X + 0)
  expect_true(w$holds_preprocessed())

  # Its own matrices are allowed, and restore() still writes them back
  w$reconnect(X1, D1)
  w$restore()
  expect_equal(X1, X, tolerance = 1e-12)
  expect_equal(D1, D, tolerance = 1e-12)

  # After restore() the solver holds nothing and rebinds to other matrices of its sizes
  w$reconnect(X2, D2)
  expect_identical(w$X, X2)
  expect_error(w$reconnect(X2[, -1], D2), "reconnect(): X must have the", fixed = TRUE)
})


test_that("reconnect() moves the hold of a reader from one file to another at once", {
  fx1 <- tempfile(fileext = ".bin")
  fx2 <- tempfile(fileext = ".bin")
  fd <- tempfile(fileext = ".bin")
  on.exit(unlink(c(fx1, fx2, fd)), add = TRUE)
  unit_columns <- function(M) {
    M <- sweep(M, 2, colMeans(M))
    sweep(M, 2, sqrt(colSums(M^2)), "/")
  }
  Xs <- unit_columns(X)
  Ds <- unit_columns(D)
  yc <- y - mean(y)
  m1 <- mem_matrix_from(Xs, fx1)
  m2 <- mem_matrix_from(Xs, fx2)
  md <- mem_matrix_from(Ds, fd)
  holders <- TRexSelector:::mmap_matrix_holders
  ref <- tsolver_lars(Xs, Ds, yc, options = reader)
  ref$execute_step(T_stop = 5)

  s <- tsolver_lars(m1, md, yc, options = reader)
  s$execute_step(T_stop = 2)
  expect_identical(c(holders(m1), holders(m2), holders(md)), c(1L, 0L, 1L))
  s$reconnect(m2, md)
  # The first file is free at once, without a garbage collection
  expect_identical(c(holders(m1), holders(m2), holders(md)), c(0L, 1L, 1L))
  mem_close(m1)
  s$execute_step(T_stop = 5)
  expect_identical(s$get_actions(), ref$get_actions())
  expect_identical(s$get_beta(), ref$get_beta())
  expect_error(mem_close(m2), "mem_close: 1 object still holds the matrix", fixed = TRUE)

  # A refused reconnect takes no hold
  expect_error(s$reconnect(m2, Ds[, -1]), "reconnect(): D must have the", fixed = TRUE)
  expect_identical(c(holders(m2), holders(md)), c(1L, 1L))
})


test_that("load() refuses a file whose tie-breaker text another standard library wrote and changes nothing", {
  # The text of the tie breaker: digits and blanks behind an 8-byte length (little endian), 624 or 625 words
  engine_text <- function(bytes) {
    digit <- bytes >= as.raw(0x30) & bytes <= as.raw(0x39)
    text <- digit | bytes == as.raw(0x20)
    for (i in which(digit)) {
      if (i <= 8) next
      len <- sum(as.numeric(bytes[(i - 8):(i - 1)]) * 256^(0:7))
      if (len < 2 * 624 - 1 || len > 11 * 626 || i + len - 1 > length(bytes)) next
      if (all(text[i:(i + len - 1)])) return(c(i, len))
    }
    NULL
  }
  with_text <- function(bytes, at, new) {
    len <- length(new)
    len_field <- as.raw(c(len %% 256, (len %/% 256) %% 256, rep(0, 6)))
    c(bytes[seq_len(at[1] - 9)], len_field, new, bytes[(at[1] + at[2]):length(bytes)])
  }
  set.seed(17)
  n <- 40
  p <- 6
  X0 <- matrix(rnorm(n * p, mean = 2), n, p)
  D0 <- matrix(rnorm(n * p), n, p)
  y0 <- as.numeric(X0[, 1] - X0[, 2] + rnorm(n))
  f <- tempfile(fileext = ".bin")
  bad <- tempfile(fileext = ".bin")
  on.exit(unlink(c(f, bad)), add = TRUE)
  makers <- list(
    writer = function(X, D) tsolver_lars(X, D, y0),
    reader = function(X, D) tsolver_lars(X, D, y0, options = reader),
    enet_aug = function(X, D) tsolver_enet_aug(X, D, y0, options = tsolver_options(lambda2 = 0.5)),
    ienet_aug = function(X, D) tsolver_ienet_aug(X, D, y0, groups = rep(seq_len(p / 2), each = 2),
                                                 options = tsolver_options(lambda2 = 0.5))
  )
  for (nm in names(makers)) {
    make <- makers[[nm]]
    saver <- make(X0 + 0, D0 + 0)
    saver$execute_step(3)
    saver$save(f)
    bytes <- readBin(f, "raw", file.size(f))
    at <- engine_text(bytes)
    expect_false(is.null(at), label = nm)
    text <- bytes[at[1]:(at[1] + at[2] - 1)]
    last_blank <- max(which(text == as.raw(0x20)))
    variants <- list(c(text, charToRaw(" 624")), text[seq_len(last_blank - 1)])

    X1 <- X0 + 0
    D1 <- D0 + 0
    s <- make(X1, D1)
    s$execute_step(2)
    twin <- make(X0 + 0, D0 + 0)
    twin$execute_step(2)
    path <- s$get_beta_path()
    holds <- s$holds_preprocessed()
    for (v in variants) {
      writeBin(with_text(bytes, at, v), bad)
      expect_error(s$load(bad), "standard library", label = nm)
      expect_identical(s$get_beta_path(), path, label = nm)
      expect_identical(s$holds_preprocessed(), holds, label = nm)
    }
    s$execute_step(4)
    twin$execute_step(4)
    expect_identical(s$get_beta_path(), twin$get_beta_path(), label = nm)

    # The file as saved loads
    s$load(f)
    expect_identical(s$get_beta_path(), saver$get_beta_path(), label = nm)
    s$restore()
    expect_equal(X1, X0, tolerance = 1e-12)
    expect_equal(D1, D0, tolerance = 1e-12)
  }
})


test_that("a step after restore() stops until reconnect() binds matrices in the standardized state", {
  X1 <- X + 0
  D1 <- D + 0
  s <- tsolver_lars(X1, D1, y, options = writer)
  s$execute_step(T_stop = 2)
  X_std <- X1 + 0
  D_std <- D1 + 0
  beta <- s$get_beta()
  s$restore()
  expect_error(s$execute_step(T_stop = 4), "restore() gave X and D back", fixed = TRUE)
  expect_identical(s$get_beta(), beta)
  s$reconnect(X_std, D_std)
  expect_no_error(s$execute_step(T_stop = 4))
})


test_that("a writer refuses an entry that is not finite, and a T-solver refuses an empty design", {
  X1 <- X + 0
  X1[5, 2] <- Inf
  X0 <- X1 + 0
  expect_error(tsolver_lars(X1, D + 0, y, options = writer),
               "TLARS: X[5, 2] is not finite (NaN or Inf). A writer standardizes X in place", fixed = TRUE)
  expect_error(tsolver_lars(X1, D + 0, y, options = writer), "clean or impute column 2 before constructing the solver",
               fixed = TRUE)
  expect_identical(X1, X0)
  expect_error(tsolver_lars(matrix(numeric(0), n, 0), D + 0, y, options = reader),
               "X must have at least one row and one column", fixed = TRUE)
})


test_that("load() refuses a file of another solver class", {
  ck <- tempfile(fileext = ".bin")
  on.exit(unlink(ck), add = TRUE)
  s <- tsolver_lars(X + 0, D + 0, y, options = reader)
  s$execute_step(T_stop = 3)
  s$save(ck)
  other <- tsolver_lasso(X + 0, D + 0, y, options = reader)
  expect_error(other$load(ck), "the file holds a 'TSolverLARS' and not a 'TSolverLASSO'", fixed = TRUE)
})


test_that("a scaler does not transform in place a matrix that a writer holds", {
  X1 <- X + 0
  s <- tsolver_lars(X1, D + 0, y, options = writer)
  scaler <- ml_zscore_scaler()
  expect_error(scaler$fit_transform_inplace(X1), "is held by a live T-Rex selector or T-solver or by a PCA",
               fixed = TRUE)
  s$restore()
  expect_no_error(scaler$fit_transform_inplace(X1))
})


test_that("a selector and a writer that hold memory-mapped files give them back when the session ends", {
  fx <- tempfile(fileext = ".bin")
  fd <- tempfile(fileext = ".bin")
  on.exit(unlink(c(fx, fd)), add = TRUE)
  # The child inherits the variables: system2(env = ) writes them as shell syntax, which Windows lacks
  old <- Sys.getenv(c("R_LIBS", "OMP_NUM_THREADS"), unset = NA)
  on.exit({
    for (v in names(old)) if (is.na(old[[v]])) Sys.unsetenv(v) else do.call(Sys.setenv, as.list(old[v]))
  }, add = TRUE)
  Sys.setenv(R_LIBS = paste(.libPaths(), collapse = .Platform$path.sep), OMP_NUM_THREADS = "2")
  Xf <- X + 5
  for (what in c("selector", "writer")) {
    mem_close(mem_matrix_from(Xf, fx))
    mem_close(mem_matrix_from(D, fd))
    build <- if (what == "selector") {
      "s <- trex_selector(m, y, trex_control(K = 3, verbose = FALSE))"
    } else {
      "s <- tsolver_lars(m, md, y, options = tsolver_options(normalize = TRUE, intercept = TRUE))"
    }
    # Forward slashes: a backslash of a Windows path would be an escape in the code of the child
    code <- paste0("suppressMessages(library(TRexSelector)); ",
                   "m <- mem_matrix('", normalizePath(fx, winslash = "/"), "', ", n, ", ", p, "); ",
                   "md <- mem_matrix('", normalizePath(fd, winslash = "/"), "', ", n, ", ", d, "); ",
                   "y <- as.numeric(seq_len(", n, ")); ", build, "; invisible(s)")
    rscript <- file.path(R.home("bin"), "Rscript")
    # The output of the child stands in the text of a failure, and the status is checked here, not warned
    out <- withCallingHandlers(
      system2(rscript, c("-e", shQuote(code)), stdout = TRUE, stderr = TRUE),
      warning = function(w) if (grepl("had status", conditionMessage(w), fixed = TRUE)) invokeRestart("muffleWarning")
    )
    status <- attr(out, "status")
    expect_identical(if (is.null(status)) 0L else as.integer(status), 0L,
                     label = paste0(what, ", output of the child: ", paste(out, collapse = " | ")))
    back <- mem_matrix(fx, n, p, "READ_ONLY")
    expect_equal(back[seq_len(n), seq_len(p)], Xf, tolerance = 1e-12, label = what)
    mem_close(back)
  }
})
