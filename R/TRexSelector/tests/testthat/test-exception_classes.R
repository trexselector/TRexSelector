# =============================================================================
# The errors of the C++ library in R: no call of an internal function, and one
# C++ class per kind of failure. The class of the condition names it:
# std::invalid_argument for an argument, std::out_of_range for an index or a
# step, std::logic_error for an object in the wrong state, std::runtime_error
# for a failure of the data of a fit and for a file.
# =============================================================================

library(TRexSelector)

.class_data <- function(n = 60L, p = 12L, seed = 3L) {
  set.seed(seed)
  X <- matrix(rnorm(n * p), n, p)
  D <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X[, 1] * 3 - X[, 2] * 2 + X[, 3] + rnorm(n))
  list(X = X, D = D, y = y, n = n, p = p)
}

# The error that code raises, or NULL
.error_of <- function(code) {
  tryCatch({
    force(code)
    NULL
  }, error = function(e) e)
}


test_that("an error of the C++ library carries no call of an internal function", {
  d <- .class_data()
  X_nan <- d$X + 0
  X_nan[4, 6] <- NaN
  errors <- list(
    # a throw of the library, behind the bridge of the warnings
    library = .error_of(trex_selector(d$X, d$y, trex_control(K = 1, verbose = FALSE))),
    # a stop() of the glue
    glue = .error_of(trex_screening_selector(d$X, d$y, trex_screening_control(R_boot = 1))),
    # a throw of the library in a function outside the bridge
    metric = .error_of(metric_fdp_dense(c(1, 0), c(1, 0, 1))),
    # a text whose positions R rewrites
    reworded = .error_of(trex_selector(X_nan, d$y, trex_control(K = 4, verbose = FALSE)))
  )
  for (name in names(errors)) {
    expect_s3_class(errors[[name]], "error")
    expect_null(conditionCall(errors[[name]]), info = name)
  }
  # The printed form starts with "Error :" and names no function
  shown <- try(trex_selector(d$X, d$y, trex_control(K = 1, verbose = FALSE)), silent = TRUE)
  expect_match(as.character(shown), "^Error : Number of random experiments K must be >= 2")
})


test_that("the condition of an error names the C++ class of its kind", {
  d <- .class_data()
  kind <- function(code) class(.error_of(code))[1]

  # an argument
  expect_identical(kind(trex_selector(d$X, d$y, trex_control(K = 1, verbose = FALSE))), "std::invalid_argument")
  expect_identical(kind(metric_fdp_dense(c(1, 0), c(1, 0, 1))), "std::invalid_argument")

  # a step outside the path
  solver <- tsolver_lars(d$X + 0, d$D + 0, d$y + 0, tsolver_options(normalize = FALSE, intercept = FALSE))
  solver$execute_step(2)
  expect_identical(kind(solver$get_beta(1e6)), "std::out_of_range")

  # an object in the wrong state: before fit(), and after its run
  expect_identical(kind(ml_ridge_cv()$get_index_min()), "std::logic_error")
  selector <- trex_selector(d$X + 0, d$y, trex_control(K = 4, seed = 7, verbose = FALSE))
  selector$select()
  expect_identical(kind(selector$select()), "std::logic_error")
  spca <- trex_spca_selector(d$X + 0, trex_spca_control(K = 4, lambda2 = 1, seed = 7))
  spca$select()
  expect_identical(kind(spca$select()), "std::logic_error")

  # a failure of the data of a fit: a response without variation leaves the grid without an anchor
  expect_identical(kind(ml_ridge_cv()$fit(d$X, rep(2, d$n))), "std::runtime_error")
})


test_that("an error whose positions R rewrites keeps the C++ class of the library", {
  # Before, the reworded text was raised as a plain error, so a handler for the class passed it by
  d <- .class_data()
  X_nan <- d$X + 0
  X_nan[4, 6] <- NaN
  X_const <- d$X + 0
  X_const[, 3] <- 2.5
  Y_nan <- cbind(d$y, d$y)
  Y_nan[8, 2] <- NaN
  control <- trex_control(K = 4, verbose = FALSE)
  cases <- list(
    list(text = "X[4, 6] is not finite", build = function() trex_selector(X_nan, d$y, control)),
    list(text = "column 3 of X is constant", build = function() trex_selector(X_const, d$y, control)),
    list(text = "column 3 of X is constant", build = function() {
      trex_gvs_selector(X_const, d$y, trex_gvs_control(K = 4, lambda2 = 1, verbose = FALSE))
    }),
    list(text = "column 2 of the response matrix Y contains NaN or Inf values", build = function() {
      trex_biobank_screening_selector(d$X + 0, Y_nan, trex_biobank_screening_control(K = 4))
    })
  )
  for (case in cases) {
    error <- .error_of(case$build())
    expect_identical(class(error), c("std::invalid_argument", "C++Error", "error", "condition"), info = case$text)
    expect_match(conditionMessage(error), case$text, fixed = TRUE)
    expect_null(conditionCall(error), info = case$text)
    # a handler for the class takes it
    taken <- tryCatch(case$build(), "std::invalid_argument" = function(e) "by its class",
                      error = function(e) "as a plain error")
    expect_identical(taken, "by its class", info = case$text)
  }
})
