# =======================================================================================
# The deprecation warning of the package
# =======================================================================================

# setup.R turns an old name into an error for every test file. The tests of this file call
# old names on purpose, so an old name warns from here to the end of the file, as for a user.
.option_of_setup <- options(TRexSelector.old_names = "warn")

# The function is internal, and a test run against the attached package sees exported names alone.
.warn_deprecated <- TRexSelector:::.warn_deprecated

test_that("the deprecation warning carries its class, the old name and the replacement", {
  w <- tryCatch(.warn_deprecated("old_name", "new_name"), warning = function(w) w)
  expect_s3_class(w, "deprecatedWarning")
  expect_identical(conditionMessage(w), "old_name is deprecated. Use new_name.")
  expect_identical(w$old, "old_name")
  expect_identical(w$new, "new_name")
  expect_identical(w$package, "TRexSelector")
  expect_null(conditionCall(w))
})


test_that("the deprecation warning is silenced by its class alone", {
  expect_no_warning(suppressWarnings(.warn_deprecated("old_name", "new_name"),
                                     classes = "deprecatedWarning"))
  expect_warning(suppressWarnings(.warn_deprecated("old_name", "new_name"),
                                  classes = "someOtherWarning"),
                 class = "deprecatedWarning")
})


# =======================================================================================
# The shims of the old names (R/deprecated.R)
# =======================================================================================

.deprecated_function <- TRexSelector:::.deprecated_function
.deprecated_active <- TRexSelector:::.deprecated_active
.deprecated_class <- TRexSelector:::.deprecated_class
.rename_arguments <- TRexSelector:::.rename_arguments
.refuse_arguments <- TRexSelector:::.refuse_arguments
.with_old_arguments <- TRexSelector:::.with_old_arguments
.install_old_names <- TRexSelector:::.install_old_names
.old_names <- TRexSelector:::.old_names

# Run an expression and return its value with the messages of its deprecation warnings.
.with_deprecations <- function(expr) {
  messages <- character(0)
  value <- withCallingHandlers(expr, deprecatedWarning = function(w) {
    messages <<- c(messages, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(value = value, messages = messages)
}

# A small class in the namespace of the package, as the classes of the package are.
.demo_generator <- function() {
  R6::R6Class("Demo",
    public = list(
      value = 1,
      initialize = function(value = 1) self$value <- value,
      double = function() self$value * 2
    ),
    active = list(
      X_means = function(value) {
        if (missing(value)) self$value + 0.5 else self$value <- value - 0.5
      }
    ),
    parent_env = asNamespace("TRexSelector")
  )
}


test_that("a function under an old name warns and gives what the new function gives", {
  env <- new.env()
  env$new_function <- function(x, scale = 2, ...) x * scale
  old_function <- .deprecated_function("old_function", "new_function", env)

  expect_identical(formals(old_function), formals(env$new_function))
  r <- .with_deprecations(old_function(3, scale = 5))
  expect_identical(r$value, 15)
  expect_identical(r$messages, "old_function() is deprecated. Use new_function().")
  expect_identical(.with_deprecations(old_function(3))$value, 6)

  # The arguments are evaluated where the old function was called
  local({
    factor <- 10
    expect_identical(suppressWarnings(old_function(2, scale = factor)), 20)
  })
})


test_that("an old active field warns and reads and writes the new field", {
  Demo <- .demo_generator()
  Demo$set("active", "x_means", .deprecated_active("Demo", "x_means", "X_means"))
  d <- Demo$new(4)

  r <- .with_deprecations(d$x_means)
  expect_identical(r$value, 4.5)
  expect_identical(r$messages, "Demo$x_means is deprecated. Use X_means.")
  r <- .with_deprecations(d$x_means <- 10)
  expect_identical(r$messages, "Demo$x_means is deprecated. Use X_means.")
  expect_identical(d$value, 9.5)
  expect_no_warning(d$X_means)
})


test_that("an old class name builds an object of the same class and warns", {
  Demo <- .demo_generator()
  OldDemo <- .deprecated_class("OldDemo", Demo, "demo")

  r <- .with_deprecations(OldDemo$new(7))
  expect_identical(r$messages, "OldDemo$new() is deprecated. Use demo().")
  expect_identical(class(r$value), class(Demo$new()))
  expect_identical(r$value$double(), 14)

  # A class of a user that inherits from the old name keeps working
  User <- R6::R6Class("User", inherit = OldDemo, public = list(extra = function() "user"))
  r <- .with_deprecations(User$new(2))
  expect_identical(r$messages, "OldDemo$new() is deprecated. Use demo().")
  expect_identical(class(r$value), c("User", "Demo", "R6"))
  expect_identical(r$value$double(), 4)
  expect_identical(r$value$extra(), "user")
})


test_that("an old argument name warns and an argument that is gone stops", {
  given <- list(tree = 1, num_clusters = 3)
  r <- .with_deprecations(.rename_arguments("cut", given, c(num_clusters = "n_clusters")))
  expect_identical(r$value, list(tree = 1, n_clusters = 3))
  expect_identical(r$messages, "The argument num_clusters is deprecated. Use n_clusters.")
  expect_no_warning(.rename_arguments("cut", list(1, n_clusters = 3), c(num_clusters = "n_clusters")))
  expect_error(suppressWarnings(.rename_arguments("cut", list(n_clusters = 3, num_clusters = 3),
                                                  c(num_clusters = "n_clusters"))),
               "cut() got the argument 'n_clusters' and its old name 'num_clusters'.", fixed = TRUE)

  expect_null(.refuse_arguments("selector", list(X = 1, seed = 2), c(control = "the control of the method")))
  expect_error(.refuse_arguments("selector", list(X = 1, control = 2), c(control = "the control of the method")),
               "The argument control of selector() is gone. Use the control of the method.", fixed = TRUE)
})


test_that("a function takes its old argument names through its wrapper", {
  cut <- function(tree, n_clusters = 2) c(tree, n_clusters)
  wrapped <- .with_old_arguments("cut", cut, renamed = c(num_clusters = "n_clusters"),
                                 gone = c(height = "n_clusters"))

  expect_identical(names(formals(wrapped)), c("tree", "n_clusters", "..."))
  expect_no_warning(expect_identical(wrapped(1, 5), c(1, 5)))
  expect_no_warning(expect_identical(wrapped(1, n_clusters = 5), c(1, 5)))
  r <- .with_deprecations(wrapped(1, num_clusters = 7))
  expect_identical(r$value, c(1, 7))
  expect_identical(r$messages, "The argument num_clusters is deprecated. Use n_clusters.")
  expect_error(wrapped(1, height = 3), "The argument height of cut() is gone. Use n_clusters.", fixed = TRUE)
  # An argument that the function does not know is refused by the function itself
  expect_error(wrapped(1, unknown = 3), "unused argument")
  # The arguments are evaluated where the function was called
  local({
    k <- 4
    expect_identical(suppressWarnings(wrapped(1, num_clusters = k)), c(1, 4))
  })
})


test_that("the tables put every kind of old name in place", {
  # Two entries per table: a helper that kept a reference to the loop of the installer would
  # give every shim the last entry.
  env <- new.env()
  env$new_function <- function(x, n_steps = 1) x + n_steps
  env$other_function <- function(x, n_objects = 1) x * n_objects
  env$.Demo <- .demo_generator()
  env$.Other <- R6::R6Class("Other", public = list(value = 0, initialize = function(value = 0) self$value <- -value),
                            active = list(Phi_mat = function() self$value),
                            parent_env = asNamespace("TRexSelector"))
  .install_old_names(env,
                     functions = c(old_function = "new_function", old_other = "other_function"),
                     classes = list(OldDemo = c(class = ".Demo", use = "demo"),
                                    OldOther = c(class = ".Other", use = "other")),
                     fields = list(.Demo = c(x_means = "X_means"), .Other = c(phi_mat = "Phi_mat")),
                     arguments = list(new_function = c(num_steps = "n_steps"),
                                      other_function = c(num_objects = "n_objects")),
                     gone = list(new_function = c(steps = "n_steps"),
                                 other_function = c(objects = "n_objects")))

  # The old function has the wrapper of the new one behind it, so it takes the old argument as well
  r <- .with_deprecations(env$old_function(1, num_steps = 4))
  expect_identical(r$value, 5)
  expect_identical(r$messages, c("old_function() is deprecated. Use new_function().",
                                 "The argument num_steps is deprecated. Use n_steps."))
  r <- .with_deprecations(env$old_other(3, num_objects = 4))
  expect_identical(r$value, 12)
  expect_identical(r$messages, c("old_other() is deprecated. Use other_function().",
                                 "The argument num_objects is deprecated. Use n_objects."))
  expect_no_warning(expect_identical(env$new_function(1, n_steps = 2), 3))
  expect_no_warning(expect_identical(env$other_function(3, n_objects = 2), 6))
  expect_error(env$new_function(1, steps = 2), "The argument steps of new_function() is gone. Use n_steps.",
               fixed = TRUE)
  expect_error(env$other_function(1, objects = 2),
               "The argument objects of other_function() is gone. Use n_objects.", fixed = TRUE)

  r <- .with_deprecations(env$OldDemo$new(3))
  expect_identical(r$messages, "OldDemo$new() is deprecated. Use demo().")
  expect_identical(class(r$value), c("Demo", "R6"))
  r <- .with_deprecations(r$value$x_means)
  expect_identical(r$value, 3.5)
  expect_identical(r$messages, "Demo$x_means is deprecated. Use X_means.")

  r <- .with_deprecations(env$OldOther$new(3))
  expect_identical(r$messages, "OldOther$new() is deprecated. Use other().")
  expect_identical(class(r$value), c("Other", "R6"))
  r <- .with_deprecations(r$value$phi_mat)
  expect_identical(r$value, -3)
  expect_identical(r$messages, "Other$phi_mat is deprecated. Use Phi_mat.")
})


test_that("the package holds its old names in thirteen tables", {
  tables <- .old_names()
  expect_named(tables, c("functions", "classes", "class_names", "methods", "fields", "arguments",
                         "method_arguments", "gone_arguments", "values", "objects", "elements",
                         "constructor_arguments", "call_shapes"))
  # Every constructor of a table is a selector class with its function
  expect_true(all(names(tables$constructor_arguments) %in% names(tables$classes)))
  # Every call shape belongs to an exported function and has its three texts
  exported <- getNamespaceExports("TRexSelector")
  for (owner in names(tables$call_shapes)) {
    expect_true(owner %in% exported, info = owner)
    expect_named(tables$call_shapes[[owner]], c("old", "new", "note"), info = owner)
  }
  # Every old function and class of the tables is exported and warns, and every new name exists
  for (old in names(tables$functions)) {
    expect_true(old %in% exported, info = old)
    expect_true(tables$functions[[old]] %in% exported, info = old)
  }
  for (old in names(tables$classes)) {
    expect_true(old %in% exported, info = old)
    expect_true(tables$classes[[old]][["use"]] %in% exported, info = old)
  }
})


# =======================================================================================
# The option TRexSelector.old_names
# =======================================================================================

test_that("the option TRexSelector.old_names turns an old name into an error", {
  previous <- options(TRexSelector.old_names = "error")
  on.exit(options(previous), add = TRUE)

  e <- tryCatch(.warn_deprecated("old_name", "new_name"), error = function(e) e)
  expect_s3_class(e, "deprecatedError")
  expect_identical(conditionMessage(e), "old_name is deprecated. Use new_name.")
  expect_identical(e$old, "old_name")
  expect_identical(e$new, "new_name")
  expect_identical(e$package, "TRexSelector")
  expect_null(conditionCall(e))

  # An old function of the package stops as well
  expect_error(trex_fdp(1L, 1L), "trex_fdp() is deprecated. Use metric_fdp().",
               fixed = TRUE, class = "deprecatedError")
})


test_that("the option TRexSelector.old_names warns by default and refuses an unknown value", {
  previous <- options(TRexSelector.old_names = NULL)
  on.exit(options(previous), add = TRUE)
  expect_warning(.warn_deprecated("old_name", "new_name"), class = "deprecatedWarning")

  options(TRexSelector.old_names = "warn")
  expect_warning(.warn_deprecated("old_name", "new_name"), class = "deprecatedWarning")

  options(TRexSelector.old_names = "eror")
  expect_error(.warn_deprecated("old_name", "new_name"),
               "The option TRexSelector.old_names is \"warn\" or \"error\".", fixed = TRUE)
})


test_that("with_old_names() lets an old name warn under the option of the tests", {
  previous <- options(TRexSelector.old_names = "error")
  on.exit(options(previous), add = TRUE)

  expect_warning(value <- with_old_names(trex_fdp(c(1L, 2L), 1L)), class = "deprecatedWarning")
  expect_identical(value, 0.5)
  expect_identical(getOption("TRexSelector.old_names"), "error")
})


# =======================================================================================
# The old names of the metrics
# =======================================================================================

test_that("the six old metric names warn and give what the new names give", {
  metrics <- c(trex_fdp = "metric_fdp", trex_tpp = "metric_tpp", trex_precision = "metric_precision",
               trex_recall = "metric_recall", trex_fdp_dense = "metric_fdp_dense",
               trex_tpp_dense = "metric_tpp_dense")
  functions <- .old_names()$functions
  expect_identical(functions[names(metrics)], metrics)

  sets <- list(c(1L, 3L, 5L), c(1L, 2L, 3L))
  vectors <- list(c(1.5, 0, 0.8, 0, 0.1), c(2.0, 0, 1.0, 0, 0))
  for (old in names(metrics)) {
    new <- metrics[[old]]
    arguments <- if (endsWith(old, "_dense")) vectors else sets
    result <- .with_deprecations(do.call(old, arguments))
    expect_identical(result$messages, paste0(old, "() is deprecated. Use ", new, "()."))
    expect_identical(result$value, do.call(new, arguments))
    expect_identical(formals(get(old)), formals(get(new)))
  }

  # The old name passes a named argument and the default on
  expect_identical(suppressWarnings(trex_fdp_dense(beta = vectors[[2]], beta_hat = vectors[[1]], eps = 0.5)),
                   metric_fdp_dense(vectors[[1]], vectors[[2]], eps = 0.5))
})


test_that("the help of an old function name is the page of the new function", {
  functions <- .old_names()$functions
  for (old in names(functions)) {
    page_old <- basename(as.character(utils::help(old, package = "TRexSelector")))
    page_new <- basename(as.character(utils::help(functions[[old]], package = "TRexSelector")))
    expect_length(page_old, 1L)
    expect_identical(page_old, page_new, info = old)
  }
})


test_that("the examples use no old name, and the page of a function names the old way", {
  db <- tools::Rd_db("TRexSelector")
  skip_if(length(db) == 0L, "the help of the installed package is not available")
  tables <- .old_names()
  # An old name that follows no letter, digit, dot or $
  start <- "(?<![\\w.$])"
  patterns <- c(paste0(start, names(tables$functions), "\\("),
                paste0(start, names(tables$classes), "\\$new\\("),
                paste0("\\$", unique(unlist(lapply(tables$methods, names), use.names = FALSE)), "\\("))
  hits <- character()
  for (page in names(db)) {
    file <- tempfile(fileext = ".R")
    tools::Rd2ex(db[[page]], file)
    code <- if (file.exists(file)) readLines(file) else character()
    unlink(file)
    for (pattern in patterns) {
      if (any(grepl(pattern, code, perl = TRUE))) hits <- c(hits, paste(page, pattern))
    }
  }
  expect_identical(hits, character(), info = paste(hits, collapse = ", "))

  missing <- character()
  for (old in names(tables$classes)) {
    use <- tables$classes[[old]][["use"]]
    text <- gsub("\\s+", " ", paste(as.character(db[[paste0(use, ".Rd")]]), collapse = ""))
    if (!grepl(paste0("\\code{", old, "$new()} is deprecated"), text, fixed = TRUE)) missing <- c(missing, use)
  }
  expect_identical(missing, character(), info = paste(missing, collapse = ", "))
})


# =======================================================================================
# The old argument name of mem_matrix_from
# =======================================================================================

test_that("mem_matrix_from takes its old argument name mat with a warning", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  X <- matrix(as.double(1:6), 2, 3)
  expect_identical(.old_names()$arguments$mem_matrix_from, c(mat = "data"))

  result <- .with_deprecations(mem_matrix_from(mat = X, filename = f))
  expect_identical(result$messages, "The argument mat is deprecated. Use data.")
  expect_identical(as.matrix(result$value), X)
  mem_close(result$value)

  # The new name and a call by position raise no warning
  expect_no_warning(by_name <- mem_matrix_from(data = X, filename = f))
  mem_close(by_name)
  expect_no_warning(by_position <- mem_matrix_from(X, f))
  expect_identical(as.matrix(by_position), X)
  mem_close(by_position)

  expect_error(suppressWarnings(mem_matrix_from(data = X, mat = X, filename = f)),
               "mem_matrix_from() got the argument 'data' and its old name 'mat'.", fixed = TRUE)
  expect_error(mem_matrix_from(X, f, unknown = 1), "unused argument")
})


test_that("an error behind a shim shows the name of the function and not its code", {
  env <- new.env()
  env$new_function <- function(x) stop("x is refused")
  shim <- .deprecated_function("old_function", "new_function", env)
  e <- tryCatch(suppressWarnings(shim(1)), error = function(e) e)
  expect_identical(deparse(conditionCall(e)), "new_function(x = 1)")

  wrapped <- .with_old_arguments("cut", function(x, n_clusters) stop("x is refused"),
                                 renamed = c(num_clusters = "n_clusters"))
  e <- tryCatch(wrapped(1, 2), error = function(e) e)
  expect_identical(deparse(conditionCall(e)), "cut(1, 2)")

  # The function of the package behind its wrapper
  e <- tryCatch(mem_matrix_from("text", tempfile()), error = function(e) e)
  expect_identical(conditionMessage(e), "mem_matrix_from: data must be a numeric matrix. Got: a string")
  expect_null(conditionCall(e))
})


test_that("a shim hands the variables of its caller to the function", {
  env <- new.env()
  env$new_function <- function(x, y = 2) x + y
  shim <- .deprecated_function("old_function", "new_function", env)
  caller <- function() {
    local_value <- 40
    suppressWarnings(shim(local_value))
  }
  expect_identical(caller(), 42)

  wrapped <- .with_old_arguments("add", function(x, y = 2) x + y, renamed = c(z = "y"))
  caller <- function() {
    local_value <- 40
    add <- "a variable of the caller with the name of the function"
    suppressWarnings(wrapped(local_value, z = local_value))
  }
  expect_identical(caller(), 80)
})


# =======================================================================================
# The strings of an enumerator, and the old strings of the access mode
# =======================================================================================

.match_enum <- TRexSelector:::.match_enum

test_that("an enumerator is matched in any case, and an old string warns", {
  choices <- c("READ_WRITE", "READ_ONLY")
  old <- c(readonly = "READ_ONLY", readwrite = "READ_WRITE")
  expect_identical(.match_enum("READ_ONLY", choices, "mode", old), "READ_ONLY")
  expect_identical(.match_enum("read_only", choices, "mode", old), "READ_ONLY")
  expect_no_warning(expect_identical(.match_enum("Read_Write", choices, "mode", old), "READ_WRITE"))

  result <- .with_deprecations(.match_enum("readonly", choices, "mode", old))
  expect_identical(result$value, "READ_ONLY")
  expect_identical(result$messages, "mode = \"readonly\" is deprecated. Use \"READ_ONLY\".")

  # An old string is matched in any case as well
  result <- .with_deprecations(.match_enum("ReadWrite", choices, "mode", old))
  expect_identical(result$value, "READ_WRITE")
  expect_identical(result$messages, "mode = \"ReadWrite\" is deprecated. Use \"READ_WRITE\".")

  # Without a table of old strings an old string names nothing
  expect_error(.match_enum("readonly", choices, "mode"), "mode must be one of")
  for (bad in list("read", "", NA_character_, 1, c("READ_ONLY", "READ_ONLY"), NULL)) {
    expect_error(.match_enum(bad, choices, "mode", old),
                 "mode must be one of \"READ_WRITE\", \"READ_ONLY\", in any case.", fixed = TRUE)
  }
})


test_that("the old strings of the access mode warn and open the file in their mode", {
  f <- tempfile(fileext = ".bin")
  on.exit(unlink(f), add = TRUE)
  X <- matrix(as.double(1:6), 2, 3)
  mem_close(mem_matrix_from(X, f))
  expect_identical(.old_names()$values$mem_matrix$mode, c(readonly = "READ_ONLY", readwrite = "READ_WRITE"))

  result <- .with_deprecations(mem_matrix(f, 2, 3, mode = "readonly"))
  expect_identical(result$messages, "mode = \"readonly\" is deprecated. Use \"READ_ONLY\".")
  ro <- result$value
  expect_identical(mem_info(ro)$mode, "READ_ONLY")
  # The library has no write access either
  scaler <- ml_zscore_scaler()
  scaler$fit(ro)
  expect_error(scaler$transform_inplace(ro), "READ_ONLY")
  expect_identical(as.matrix(ro), X)

  # A spelling that mapped the file for writing in the versions before opens it read-only
  result <- .with_deprecations(mem_matrix(f, 2, 3, mode = "readOnly"))
  expect_identical(result$messages, "mode = \"readOnly\" is deprecated. Use \"READ_ONLY\".")
  expect_identical(mem_info(result$value)$mode, "READ_ONLY")

  result <- .with_deprecations(mem_matrix(f, 2, 3, mode = "readwrite"))
  expect_identical(result$messages, "mode = \"readwrite\" is deprecated. Use \"READ_WRITE\".")
  expect_identical(mem_info(result$value)$mode, "READ_WRITE")
})


# =======================================================================================
# The ML methods: functions, class shims and old methods
# =======================================================================================

.ml_functions <- c(MLZScoreScaler = "ml_zscore_scaler", MLLpNormScaler = "ml_lp_norm_scaler",
                   MLRidgeCV = "ml_ridge_cv", MLElasticNet = "ml_elastic_net",
                   MLElasticNetCV = "ml_elastic_net_cv", MLSVD = "ml_svd", MLPCA = "ml_pca",
                   MLRidge = "ml_ridge")

test_that("every ML class has its function, and the class name warns at $new()", {
  classes <- .old_names()$classes
  for (cls in names(.ml_functions)) {
    fn <- .ml_functions[[cls]]
    expect_identical(classes[[cls]][["use"]], fn)
    by_function <- do.call(fn, list())
    expect_identical(class(by_function), c(cls, "R6"), info = cls)

    result <- .with_deprecations(do.call(get(cls)$new, list()))
    expect_identical(result$messages, paste0(cls, "$new() is deprecated. Use ", fn, "()."), info = cls)
    expect_identical(class(result$value), c(cls, "R6"), info = cls)
  }
})


test_that("the function of an ML class has the arguments of its constructor", {
  for (cls in names(.ml_functions)) {
    generator <- get(paste0(".", cls), envir = asNamespace("TRexSelector"))
    constructor <- generator$public_methods$initialize
    expected <- if (is.null(constructor)) NULL else formals(constructor)
    expect_identical(formals(get(.ml_functions[[cls]])), expected, info = cls)
  }
})


test_that("the old call shape of the PCA warns and gives the values of the new one", {
  set.seed(31)
  X0 <- matrix(rnorm(30 * 6), 30, 6)
  expected_pca <- ml_pca()
  expected <- expected_pca$fit(X0 + 0, M = 2)
  text <- "ml_pca(X, M) is deprecated. Use ml_pca() and $fit(X, M)."

  X <- X0 + 0
  result <- .with_deprecations(ml_pca(X, M = 2))
  expect_identical(result$messages, text)
  pca <- result$value
  # The old shape preprocesses X at construction, and the means stand before fit()
  expect_false(isTRUE(all.equal(X, X0)))
  expect_identical(pca$get_means(), expected_pca$get_means())
  # Before fit() the getters of the old shape give NULL, as they did
  expect_null(pca$get_scores())
  expect_null(pca$get_loadings())
  expect_null(pca$get_explained_variance())
  expect_error(pca$transform(X0), "PCA: transform() called before fit().", fixed = TRUE)
  fitted <- .with_deprecations(withVisible(pca$fit()))
  expect_identical(fitted$messages, character(0))
  expect_false(fitted$value$visible)
  expect_identical(fitted$value$value, pca)
  expect_identical(pca$get_scores(), expected$Z)
  expect_identical(pca$get_loadings(), expected$V)
  expect_identical(pca$get_explained_variance(), expected$explained_variance)
  expect_error(pca$fit(), "PCA: fit() called on an already-fitted instance.", fixed = TRUE)
  pca$restore()
  expect_equal(X, X0, tolerance = 1e-12)

  # An object of the old shape takes fit(X, M) of the new one as well
  Y <- X0[, 1:4] + 0
  expect_identical(pca$fit(Y, M = 2)$V, ml_pca()$fit(X0[, 1:4] + 0, M = 2)$V)
  pca$restore()

  # Every way to write the old call
  loadings <- function(pca) suppressWarnings(pca)$fit()$get_loadings()
  plain <- ml_pca(center = FALSE, normalize = FALSE)$fit(X0 + 0, M = 2)$V
  centered <- ml_pca(normalize = FALSE)$fit(X0 + 0, M = 2)$V
  expect_identical(loadings(ml_pca(X0 + 0, 2)), expected$V)
  expect_identical(loadings(ml_pca(X = X0 + 0, M = 2)), expected$V)
  expect_identical(loadings(ml_pca(M = 2, X = X0 + 0)), expected$V)
  expect_identical(loadings(ml_pca(X0 + 0, 2, FALSE, FALSE)), plain)
  expect_identical(loadings(ml_pca(X0 + 0, 2, center = FALSE, normalize = FALSE)), plain)
  expect_identical(loadings(ml_pca(X0 + 0, M = 2, normalize = FALSE)), centered)
  expect_identical(loadings(ml_pca(X0 + 0, 2, TRUE, FALSE, 2)), centered)
  expect_identical(suppressWarnings(ml_pca(X0 + 0, 2, n_threads = 2))$get_num_threads(), 2L)

  # The class name with the old shape warns for the name and for the shape
  result <- .with_deprecations(MLPCA$new(X0 + 0, M = 2))
  expect_identical(result$messages, c("MLPCA$new() is deprecated. Use ml_pca().", text))
  expect_identical(result$value$fit()$get_loadings(), expected$V)

  # An argument is evaluated once
  count <- 0
  data <- function() {
    count <<- count + 1
    X0 + 0
  }
  suppressWarnings(ml_pca(data(), 2))
  expect_identical(count, 1)

  expect_error(suppressWarnings(ml_pca(X0 + 0)), "ml_pca(X, M) needs the two arguments X and M.", fixed = TRUE)
  expect_error(suppressWarnings(ml_pca(X0 + 0, 2, TRUE, TRUE, 1, 5)), "ml_pca() got an unused argument.",
               fixed = TRUE)
  expect_error(suppressWarnings(ml_pca(X0 + 0, M = 7)))
  old <- options(TRexSelector.old_names = "error")
  on.exit(options(old), add = TRUE)
  expect_error(ml_pca(X0 + 0, M = 2), text, fixed = TRUE, class = "deprecatedError")
})


test_that("a class without initialize can be built and inherited through its old name", {
  result <- .with_deprecations(MLRidge$new())
  expect_identical(result$messages, "MLRidge$new() is deprecated. Use ml_ridge().")
  expect_s3_class(result$value, "MLRidge")
  expect_error(suppressWarnings(MLRidge$new(1)), "Called new() with arguments, but there is no initialize method.",
               fixed = TRUE)

  # A class of a user on top of the old name keeps working
  Mine <- R6::R6Class("Mine", inherit = MLRidge, public = list(twice = function() 2))
  mine <- suppressWarnings(Mine$new())
  expect_identical(class(mine), c("Mine", "MLRidge", "R6"))
  expect_identical(mine$twice(), 2)
})


test_that("every old method of an ML class warns and gives what its new method gives", {
  methods <- .old_names()$methods[c("MLRidgeCV", "MLElasticNet", "MLElasticNetCV")]
  expect_identical(lengths(methods), c(MLRidgeCV = 8L, MLElasticNet = 2L, MLElasticNetCV = 6L))
  set.seed(5)
  X <- matrix(rnorm(80 * 6), 80, 6)
  y <- as.numeric(X[, 1] * 2 - X[, 4] + rnorm(80))
  fitted <- list(
    MLRidgeCV = ml_ridge_cv()$fit(X, y, n_folds = 5),
    MLElasticNet = ml_elastic_net()$fit(X, y),
    MLElasticNetCV = ml_elastic_net_cv()$fit(X, y, n_folds = 5)
  )
  for (cls in names(methods)) {
    object <- fitted[[cls]]
    for (old in names(methods[[cls]])) {
      new <- methods[[cls]][[old]]
      result <- .with_deprecations(object[[old]]())
      expect_identical(result$messages, paste0(cls, "$", old, "() is deprecated. Use ", new, "()."))
      expect_identical(result$value, object[[new]]())
    }
  }
})


# =======================================================================================
# The clustering: strings, the old lists, the integer codes and the old arguments
# =======================================================================================

.data_fix <- matrix(c(0, 0, 2, 0, 5, 0, 10, 0, 16, 0), nrow = 5L, ncol = 2L, byrow = TRUE)

test_that("the clustering takes its linkage and its metric as strings in any case", {
  reference <- ml_agglomerative_cluster(.data_fix, method = "SINGLE", metric = "EUCLIDEAN")
  expect_identical(ml_agglomerative_cluster(.data_fix, method = "single", metric = "Euclidean"), reference)
  expect_error(ml_agglomerative_cluster(.data_fix, method = "SINGL"),
               "method must be one of \"WARD\", \"AVERAGE\"", fixed = TRUE)
  expect_error(ml_agglomerative_cluster(.data_fix, method = "WARD", metric = "COSINE"), "metric must be one of")
  expect_error(ml_agglomerative_cluster(.data_fix, method = "WARD", metric = "CORRELATION"),
               "agglomerative_cluster: the linkage WARD needs the metric EUCLIDEAN or CORRELATION_LSH_APPROX",
               fixed = TRUE)
  expect_no_error(ml_agglomerative_cluster(.data_fix, method = "WARD", metric = "CORRELATION_LSH_APPROX"))
})


test_that("an integer code of the versions before warns and names its string", {
  methods <- c("WARD", "AVERAGE", "COMPLETE", "SINGLE", "WPGMA", "MEDIAN", "CENTROID")
  for (code in 0:6) {
    result <- .with_deprecations(ml_agglomerative_cluster(.data_fix, method = code))
    expect_identical(result$messages, paste0("method = ", code, " is deprecated. Use \"", methods[code + 1L], "\"."))
    expect_identical(result$value, ml_agglomerative_cluster(.data_fix, method = methods[code + 1L]))
  }
  result <- .with_deprecations(ml_agglomerative_cluster(.data_fix, method = "AVERAGE", metric = 2))
  expect_identical(result$messages, "metric = 2 is deprecated. Use \"MANHATTAN\".")
  expect_error(ml_agglomerative_cluster(.data_fix, method = 7), "method must be one of")
})


test_that("the two old lists warn on each use of an entry and give its string", {
  expect_identical(.old_names()$objects[["ml_linkage_method"]], "the strings of method, such as \"WARD\"")
  expect_identical(names(ml_linkage_method),
                   c("Ward", "Average", "Complete", "Single", "WPGMA", "Median", "Centroid"))
  result <- .with_deprecations(ml_linkage_method$Ward)
  expect_identical(result$value, "WARD")
  expect_identical(result$messages, "ml_linkage_method$Ward is deprecated. Use \"WARD\".")
  result <- .with_deprecations(ml_distance_metric[["Correlation_LSH_Approx"]])
  expect_identical(result$value, "CORRELATION_LSH_APPROX")
  expect_identical(result$messages,
                   "ml_distance_metric$Correlation_LSH_Approx is deprecated. Use \"CORRELATION_LSH_APPROX\".")
  expect_null(suppressWarnings(ml_linkage_method$Unknown))

  # An old call warns once, for the list, and gives the result of the new call
  result <- .with_deprecations(ml_agglomerative_cluster(.data_fix, method = ml_linkage_method$Single))
  expect_identical(result$messages, "ml_linkage_method$Single is deprecated. Use \"SINGLE\".")
  expect_identical(result$value, ml_agglomerative_cluster(.data_fix, method = "SINGLE"))

  printed <- .with_deprecations(capture.output(print(ml_distance_metric)))
  expect_identical(printed$messages,
                   "ml_distance_metric is deprecated. Use the strings of metric, such as \"EUCLIDEAN\".")
  expect_true(any(grepl("MANHATTAN", printed$value)))
})


test_that("a clustering without method warns and uses WARD", {
  result <- .with_deprecations(ml_agglomerative_cluster(.data_fix))
  expect_identical(result$messages, "ml_agglomerative_cluster() without method is deprecated. Use method = \"WARD\".")
  expect_identical(result$value, ml_agglomerative_cluster(.data_fix, method = "WARD"))
})


test_that("the clustering takes its old argument names with a warning", {
  arguments <- .old_names()$arguments
  expect_identical(arguments$ml_agglomerative_cluster, c(use_mmap = "use_memory_mapping"))
  expect_identical(arguments$ml_cut_tree, c(num_orig_objs = "n_objects", num_clusters = "n_clusters"))

  result <- .with_deprecations(ml_agglomerative_cluster(.data_fix, method = "SINGLE", use_mmap = TRUE))
  expect_identical(result$messages, "The argument use_mmap is deprecated. Use use_memory_mapping.")
  linkage <- ml_agglomerative_cluster(.data_fix, method = "SINGLE", use_memory_mapping = TRUE)
  expect_identical(result$value, linkage)

  result <- .with_deprecations(ml_cut_tree(linkage, num_orig_objs = 5L, num_clusters = 2L))
  expect_identical(result$messages, c("The argument num_orig_objs is deprecated. Use n_objects.",
                                      "The argument num_clusters is deprecated. Use n_clusters."))
  expect_identical(result$value, ml_cut_tree(linkage, n_objects = 5L, n_clusters = 2L))
  expect_error(ml_cut_tree(linkage, 5L, 0L),
               "cut_tree: n_clusters must be in [1, n_objects]. Got: n_clusters = 0, n_objects = 5", fixed = TRUE)
})


test_that("the scalers take their old argument names with a warning", {
  arguments <- .old_names()$method_arguments
  expect_identical(arguments[["MLZScoreScaler$fit"]], c(threshold = "thresh"))
  expect_identical(arguments[["MLLpNormScaler$inverse_transform_inplace"]], c(X = "X_scaled"))
  # the second column is nearly constant: a large threshold drops it and the default keeps it
  X <- cbind(c(1, 2, 4, 8, 16), 1 + 1e-6 * c(1, 2, 3, 4, 5), c(3, 1, 4, 1, 5))
  message <- "The argument threshold is deprecated. Use thresh."
  for (make in list(ml_zscore_scaler, ml_lp_norm_scaler)) {
    new <- make()$fit(X, thresh = 1e-3)
    expect_length(new$get_dropped_indices(), 1L)
    expect_length(make()$fit(X)$get_dropped_indices(), 0L)
    old <- make()
    result <- .with_deprecations(old$fit(X, threshold = 1e-3))
    expect_identical(result$messages, message)
    expect_identical(old$get_dropped_indices(), new$get_dropped_indices())

    result <- .with_deprecations(make()$fit_transform(X, threshold = 1e-3))
    expect_identical(result$messages, message)
    expect_identical(result$value, make()$fit_transform(X, thresh = 1e-3))
    by_old <- X + 0
    by_new <- X + 0
    result <- .with_deprecations(make()$fit_transform_inplace(by_old, threshold = 1e-3))
    expect_identical(result$messages, message)
    make()$fit_transform_inplace(by_new, thresh = 1e-3)
    expect_identical(by_old, by_new)

    expect_error(make()$fit(X, thresh = 1e-3, threshold = 1e-3),
                 "got the argument 'thresh' and its old name 'threshold'")
    expect_error(make()$fit(X, 1e-3, limit = 1), "got an unused argument: limit")
    expect_error(make()$fit(X, 1e-3, 5), "got an unused argument")

    # R completes X to X_scaled, so the old name is read from the call
    scaler <- make()$fit(X)
    Z <- scaler$transform(X)
    by_old <- Z + 0
    result <- .with_deprecations(scaler$inverse_transform_inplace(X = by_old))
    expect_identical(result$messages, "The argument X is deprecated. Use X_scaled.")
    expect_equal(by_old, X)
    expect_length(.with_deprecations(scaler$inverse_transform_inplace(Z + 0))$messages, 0L)
    by_new <- Z + 0
    scaler$inverse_transform_inplace(X_scaled = by_new)
    expect_equal(by_new, X)
    expect_equal(scaler$inverse_transform(X_scaled = Z), X)
  }
})


test_that("the thread budget takes its old argument name with a warning", {
  expect_identical(.old_names()$arguments$trex_set_num_threads, c(n = "n_threads"))
  expect_identical(names(formals(trex_set_num_threads))[1L], "n_threads")
  budget <- trex_get_num_threads()
  on.exit(trex_set_num_threads(budget))
  result <- .with_deprecations(trex_set_num_threads(n = 1L))
  expect_identical(result$messages, "The argument n is deprecated. Use n_threads.")
  expect_identical(result$value, budget)
  expect_identical(trex_set_num_threads(n_threads = budget), 1L)
  expect_error(trex_set_num_threads(n = 1L, n_threads = 1L), "got the argument 'n_threads' and its old name 'n'")
})


test_that("the Lp-norm scaler takes the numbers of its norm with a warning", {
  expect_identical(.old_names()$values$ml_lp_norm_scaler$norm_type, c("1" = "L1", "2" = "L2"))
  result <- .with_deprecations(ml_lp_norm_scaler(norm_type = 1))
  expect_identical(result$messages, "norm_type = 1 is deprecated. Use \"L1\".")
  expect_identical(result$value$get_norm_type(), "L1")
  result <- .with_deprecations(ml_lp_norm_scaler(norm_type = 2L))
  expect_identical(result$messages, "norm_type = 2 is deprecated. Use \"L2\".")
  expect_identical(result$value$get_norm_type(), "L2")
  expect_error(ml_lp_norm_scaler(norm_type = 3), "norm_type must be one of")
})


test_that("the old numbers of an enumerator are matched as their strings", {
  old <- c("0" = "WARD", "1" = "AVERAGE")
  expect_identical(suppressWarnings(.match_enum(0L, c("WARD", "AVERAGE"), "method", old)), "WARD")
  expect_identical(suppressWarnings(.match_enum(1, c("WARD", "AVERAGE"), "method", old)), "AVERAGE")
  expect_error(.match_enum(0.5, c("WARD", "AVERAGE"), "method", old), "method must be one of")
  expect_error(.match_enum(0L, c("WARD", "AVERAGE"), "method"), "method must be one of")
})


# =======================================================================================
# The T-solvers: functions, class shims, old class names and old methods
# =======================================================================================

.tsolver_functions <- c(
  TSolverLARS = "tsolver_lars", TSolverLASSO = "tsolver_lasso", TSolverStepwise = "tsolver_stepwise",
  TSolverENET = "tsolver_enet", TSolverENETAug = "tsolver_enet_aug", TSolverIENETAug = "tsolver_ienet_aug",
  TSolverStagewise = "tsolver_stagewise", TSolverOMP = "tsolver_omp", TSolverGP = "tsolver_gp",
  TSolverACGP = "tsolver_acgp", TSolverMP = "tsolver_mp", TSolverOOLS = "tsolver_ools",
  TSolverNCGMP = "tsolver_ncgmp", TSolverAFS = "tsolver_afs", TSolverIENET = "tsolver_ienet",
  TSolverTIKNET = "tsolver_tiknet"
)
.tsolver_old <- c(
  TSolverLARS = "TLARS_Solver", TSolverLASSO = "TLASSO_Solver", TSolverStepwise = "TSTEPWISE_Solver",
  TSolverENET = "TENET_Solver", TSolverENETAug = "TENETAug_Solver", TSolverIENETAug = "TIENETAug_Solver",
  TSolverStagewise = "TSTAGEWISE_Solver", TSolverOMP = "TOMP_Solver", TSolverGP = "TGP_Solver",
  TSolverACGP = "TACGP_Solver", TSolverMP = "TMP_Solver", TSolverOOLS = "TOOLS_Solver",
  TSolverNCGMP = "TNCGMP_Solver", TSolverAFS = "TAFS_Solver", TSolverIENET = "TIENET_Solver",
  TSolverTIKNET = "TIKNET_Solver"
)

# Fresh data for a writer, and the extra argument of the informed and the Tikhonov solvers
.tsolver_arguments <- function(cls) {
  set.seed(11)
  X <- matrix(rnorm(40 * 8), 40, 8)
  arguments <- list(X = X, D = matrix(rnorm(40 * 8), 40, 8), y = as.numeric(X[, 1] * 2 + rnorm(40)))
  extra <- switch(cls,
                  TSolverIENET = , TSolverIENETAug = list(groups = rep(1:4, each = 2)),
                  TSolverTIKNET = list(tikhonov_K = diag(8)),
                  list())
  c(arguments, extra)
}

test_that("every T-solver has its function, and the old class name warns at $new()", {
  tables <- .old_names()
  expect_identical(tables$class_names[["TSolverBase"]], "TSolver_Base")
  for (cls in names(.tsolver_functions)) {
    fn <- .tsolver_functions[[cls]]
    old <- .tsolver_old[[cls]]
    expect_identical(tables$classes[[old]], c(class = paste0(".", cls), use = fn), info = cls)
    expect_identical(tables$class_names[[cls]], old, info = cls)
    expected <- c(cls, old, "TSolverBase", "TSolver_Base", "R6")

    by_function <- do.call(fn, .tsolver_arguments(cls))
    expect_identical(class(by_function), expected, info = cls)

    result <- .with_deprecations(do.call(get(old)$new, .tsolver_arguments(cls)))
    expect_identical(result$messages, paste0(old, "$new() is deprecated. Use ", fn, "()."), info = cls)
    expect_identical(class(result$value), expected, info = cls)
  }
})


test_that("the function of a T-solver has the arguments of its constructor", {
  for (cls in names(.tsolver_functions)) {
    generator <- get(paste0(".", cls), envir = asNamespace("TRexSelector"))
    expect_identical(formals(get(.tsolver_functions[[cls]])), formals(generator$public_methods$initialize),
                     info = cls)
  }
})


test_that("a T-solver answers to its old class names in inherits(), S3 methods and a class of a user", {
  solver <- do.call(tsolver_lars, .tsolver_arguments("TSolverLARS"))
  expect_true(inherits(solver, "TLARS_Solver"))
  expect_true(inherits(solver, "TSolver_Base"))
  describe <- function(x) UseMethod("describe")
  describe.TLARS_Solver <- function(x) "an S3 method of the old name"
  expect_identical(describe(solver), "an S3 method of the old name")
  expect_identical(class(solver$clone()), class(solver))

  # A class of a user on top of the old name keeps working
  Mine <- R6::R6Class("Mine", inherit = TLARS_Solver, public = list(twice = function() 2))
  result <- .with_deprecations(do.call(Mine$new, .tsolver_arguments("TSolverLARS")))
  expect_identical(result$messages, "TLARS_Solver$new() is deprecated. Use tsolver_lars().")
  expect_identical(class(result$value),
                   c("Mine", "TSolverLARS", "TLARS_Solver", "TSolverBase", "TSolver_Base", "R6"))
  expect_identical(result$value$twice(), 2)
})


test_that("the old methods of the T-solvers warn and give what the new methods give", {
  methods <- .old_names()$methods
  expect_identical(methods$TSolverBase, c(get_cp_with_sigma = "get_cp"))
  expect_identical(methods$TSolverTIKNET, c(get_tikhonov_k = "get_tikhonov_K"))
  solver <- do.call(tsolver_lars, .tsolver_arguments("TSolverLARS"))
  solver$execute_step(T_stop = 3)
  result <- .with_deprecations(solver$get_cp_with_sigma(0.5))
  expect_identical(result$messages, "TSolverBase$get_cp_with_sigma() is deprecated. Use get_cp().")
  expect_identical(result$value, solver$get_cp(0.5))

  skip_if_not_installed("Matrix")
  tiknet <- do.call(tsolver_tiknet, .tsolver_arguments("TSolverTIKNET"))
  result <- .with_deprecations(tiknet$get_tikhonov_k())
  expect_identical(result$messages, "TSolverTIKNET$get_tikhonov_k() is deprecated. Use get_tikhonov_K().")
  expect_identical(result$value, tiknet$get_tikhonov_K())
})

test_that("a negative T_stop of a T-solver warns and computes the full path, as the default 0 does", {
  # The default of 2.0.3 was -1. Every call builds fresh matrices, so the solvers see the same bits
  full <- do.call(tsolver_lars, .tsolver_arguments("TSolverLARS"))
  full$execute_step()
  expect_identical(full$get_num_steps(), 16L)
  for (negative in c(-1, -5L)) {
    solver <- do.call(tsolver_lars, .tsolver_arguments("TSolverLARS"))
    result <- .with_deprecations(solver$execute_step(T_stop = negative))
    expect_identical(result$messages, "A negative T_stop is deprecated. Use T_stop = 0 for the full path.")
    expect_identical(result$value, solver)
    expect_identical(solver$get_beta_path(), full$get_beta_path())
  }
  # A count gives no warning
  solver <- do.call(tsolver_lars, .tsolver_arguments("TSolverLARS"))
  expect_identical(.with_deprecations(solver$execute_step(T_stop = 2))$messages, character(0))
})


# =======================================================================================
# The controls: renamed functions, renamed arguments and old values
# =======================================================================================

test_that("the two renamed control functions warn and give what the new ones give", {
  result <- .with_deprecations(trex_screen_control(R_boot = 50))
  expect_identical(result$messages, "trex_screen_control() is deprecated. Use trex_screening_control().")
  expect_identical(result$value, trex_screening_control(R_boot = 50))
  # The order and the argument names of 2.0.3, as trex_biobank_control() keeps them
  result <- .with_deprecations(trex_screen_control(TRUE, 500, 0.01, "TREX", -2, 0.05, 4))
  expect_identical(result$messages, "trex_screen_control() is deprecated. Use trex_screening_control().")
  expect_identical(result$value, trex_screening_control(use_bootstrap_ci = TRUE, R_boot = 500, ci_grid_step = 0.01,
                                                        screening_method = "TREX", corr_coef = -2,
                                                        rho_thresh_da = 0.05, n_blocks = 4))
  result <- .with_deprecations(trex_screen_control(use_bootstrap_CI = TRUE, tFDR = 0.2))
  expect_identical(result$value, trex_screening_control(use_bootstrap_ci = TRUE, tFDR = 0.2))
  result <- .with_deprecations(trex_biobank_control(lower_bound_FDR = 0.02))
  expect_identical(result$messages,
                   "trex_biobank_control() is deprecated. Use trex_biobank_screening_control().")
  expect_identical(result$value, trex_biobank_screening_control(lower_bound_FDR = 0.02))
})


test_that("every old argument of a control function warns and gives what the new one gives", {
  old_arguments <- .old_names()$arguments
  calls <- list(
    trex_control = list(solver = "TLASSO", opt_threshold = 0.5),
    trex_da_control = list(cor_coef = 0.3, rho_thr_DA = 0.1),
    trex_gvs_control = list(lambda_2 = 0.5, en_solver = "TENET_AUG", groups = c(1, 1, 2)),
    trex_screening_control = list(cor_coef = 0.3, rho_thr_DA = 0.1, trex_method = "TREX_DA_AR1",
                                  use_bootstrap_CI = TRUE),
    trex_spca_control = list(lambda_2 = 0.5, en_solver = "TENET", mode = "THRESHOLDED"),
    trex_tikhonov_control = list(tikhonov_K = diag(3), lambda_2 = 0.5, pilot_L_multiplier = 2)
  )
  expect_identical(lengths(old_arguments[names(calls)]),
                   c(trex_control = 2L, trex_da_control = 2L, trex_gvs_control = 3L, trex_screening_control = 4L,
                     trex_spca_control = 3L, trex_tikhonov_control = 2L))
  for (fn in names(calls)) {
    renamed <- old_arguments[[fn]]
    given <- calls[[fn]]
    olds <- intersect(names(given), names(renamed))
    new_names <- names(given)
    new_names[new_names %in% olds] <- renamed[new_names[new_names %in% olds]]
    result <- .with_deprecations(do.call(fn, given))
    expect_setequal(result$messages, paste0("The argument ", olds, " is deprecated. Use ", renamed[olds], "."))
    expect_identical(result$value, do.call(fn, stats::setNames(given, new_names)), info = fn)
  }
})


test_that("the old values of the controls warn, and another case of an enumerator is the enumerator", {
  olds <- c(StudentT = "STUDENT_T", UniformSphere = "UNIFORM_SPHERE",
            ConstrainedSparseRademacher = "CONSTRAINED_SPARSE_RADEMACHER")
  for (old in names(olds)) {
    result <- .with_deprecations(trex_dummy_distribution(old))
    expect_identical(result$messages, paste0("type = \"", old, "\" is deprecated. Use \"", olds[[old]], "\"."))
    expect_identical(result$value, trex_dummy_distribution(olds[[old]]))
  }
  result <- .with_deprecations(trex_spca_control(spca_mode = "ActiveSet"))
  expect_identical(result$messages, "spca_mode = \"ActiveSet\" is deprecated. Use \"ACTIVE_SET\".")
  expect_identical(result$value, trex_spca_control())

  expect_no_warning(control <- trex_control(solver_type = "tlasso", scaling_mode = "zscore",
                                            lloop_strategy = "seeded"))
  expect_identical(control[c("solver_type", "scaling_mode", "lloop_strategy")],
                   list(solver_type = "TLASSO", scaling_mode = "ZSCORE", lloop_strategy = "SEEDED"))
  expect_identical(trex_dummy_distribution("normal")$type, "NORMAL")
  expect_identical(trex_da_control(hc_linkage = "Single")$hc_linkage, "SINGLE")
  expect_identical(trex_spca_control(spca_mode = "thresholded")$spca_mode, "THRESHOLDED")
  expect_error(trex_control(solver_type = "TLAR"), "solver_type must be one of", fixed = TRUE)
  expect_error(trex_gvs_control(hc_linkage = "MEDIUM"), "hc_linkage must be one of", fixed = TRUE)
})


# =======================================================================================
# One control per selector: the base settings sit on the control of the method
# =======================================================================================

.small_problem <- function() {
  set.seed(5)
  X <- matrix(rnorm(40 * 8), 40, 8)
  list(X = X, y = X[, 1] * 3 + rnorm(40))
}

# The function of each selector class
.selector_functions <- c(
  TRexSelector = "trex_selector", TRexDASelector = "trex_da_selector", TRexGVSSelector = "trex_gvs_selector",
  TRexScreeningSelector = "trex_screening_selector", TRexBiobankScreeningSelector = "trex_biobank_screening_selector",
  TRexSPCASelector = "trex_spca_selector", TRexTikhonovSelector = "trex_tikhonov_selector"
)

# A call of $new() of a selector warns before its own check, which these tests are about
.quiet <- function(expr) suppressWarnings(expr, classes = "deprecatedWarning")


test_that("every method control carries the base settings of trex_control()", {
  base <- trex_control()
  controls <- list(da = trex_da_control(), gvs = trex_gvs_control(), screening = trex_screening_control(),
                   tikhonov = trex_tikhonov_control(tikhonov_K = diag(3)), biobank = trex_biobank_screening_control(),
                   spca = trex_spca_control())
  # solver_type and lambda2 have the defaults of the method where it has its own, and the biobank screening
  # and T-Rex+SPCA are quiet by default
  shared <- setdiff(names(base), c("solver_type", "lambda2", "verbose"))
  for (name in names(controls)) {
    expect_true(all(names(base) %in% names(controls[[name]])), info = name)
    expect_identical(controls[[name]][shared], base[shared], info = name)
  }
  expect_identical(vapply(controls, `[[`, TRUE, "verbose"),
                   c(da = TRUE, gvs = TRUE, screening = TRUE, tikhonov = TRUE, biobank = FALSE, spca = FALSE))
  expect_identical(vapply(controls, `[[`, "", "solver_type"),
                   c(da = "TLARS", gvs = "TENET", screening = "TLARS", tikhonov = "TIKNET", biobank = "TLARS",
                     spca = "TENET_AUG"))
  for (fn in list(trex_da_control, trex_gvs_control, trex_screening_control, trex_biobank_screening_control,
                  trex_spca_control)) {
    expect_identical(fn(K = 7, scaling_mode = "zscore")[c("K", "scaling_mode")],
                     trex_control(K = 7, scaling_mode = "zscore")[c("K", "scaling_mode")])
  }
})


test_that("the old keywords of the controls warn and give what the new ones give", {
  d <- .small_problem()
  tik <- trex_tikhonov_control(tikhonov_K = diag(8), lambda2 = 1, K = 3)
  cases <- list(
    list("TRexSelector", "control", list(trex_control = trex_control(K = 3))),
    list("TRexScreeningSelector", "screen_control", list(screening_control = trex_screening_control(K = 3))),
    list("TRexTikhonovSelector", "tik_control", list(tikhonov_control = tik)),
    list("TRexBiobankScreeningSelector", "biobank_control",
         list(biobank_screening_control = trex_biobank_screening_control(K = 3)))
  )
  for (case in cases) {
    cls <- case[[1]]
    old <- case[[2]]
    # $new() takes seed and verbose as arguments, as in 2.0.3, the function of today in the control
    run <- function(build, control, released) {
      arguments <- if (released) {
        c(list(d$X + 0, d$y, seed = 2, verbose = FALSE), control)
      } else {
        c(list(d$X + 0, d$y), lapply(control, modifyList, list(seed = 2, verbose = FALSE)))
      }
      selector <- do.call(build, arguments)
      selector$select()
      selector$selected_indices
    }
    result <- .with_deprecations(run(get(cls)$new, stats::setNames(case[[3]], old), TRUE))
    expect_identical(result$messages,
                     c(paste0(cls, "$new() is deprecated. Use ", .selector_functions[[cls]], "()."),
                       paste0("The argument ", old, " is deprecated. Use ", names(case[[3]]), ".")))
    expect_identical(result$value, run(.selector_functions[[cls]], case[[3]], FALSE), info = old)
  }

  spca <- trex_spca_control(K = 3, max_dummy_multiplier = 2)
  loadings <- function(selector) list(selector$select()$V, selector$active_sets)
  result <- .with_deprecations(loadings(TRexSPCASelector$new(d$X + 0, M = 1, tFDR = 0.2, seed = 2, control = spca)))
  expect_identical(result$messages, c("TRexSPCASelector$new() is deprecated. Use trex_spca_selector().",
                                      "The argument control is deprecated. Use spca_control."))
  expect_identical(result$value, loadings(trex_spca_selector(d$X + 0,
                                                             spca_control = modifyList(spca,
                                                                                       list(tFDR = 0.2, M = 1,
                                                                                            seed = 2)))))

  fields <- c("counts", "selection")
  result <- .with_deprecations(trex_tikhonov_lambda2_power_rule(d$X + 0, d$y, tik_control = tik, seed = 2,
                                                                grid = c(0, 1))[fields])
  shape <- .old_names()$call_shapes$trex_tikhonov_lambda2_power_rule
  # tik_control is the name of 2.0.3 in the rule, so the call warns once, for its shape
  expect_identical(result$messages, paste0(shape[["old"]], " is deprecated. Use ", shape[["new"]], "."))
  expect_identical(result$value,
                   trex_tikhonov_lambda2_power_rule(d$X + 0, d$y, modifyList(tik, list(seed = 2, verbose = FALSE)),
                                                    trex_lambda2_power_rule_control(grid = c(0, 1)))[fields])
})


test_that("a control that is gone stops with an error that names the new way", {
  d <- .small_problem()
  X0 <- d$X + 0
  base <- trex_control(K = 3)
  tik <- trex_tikhonov_control(tikhonov_K = diag(8))
  gone <- function(owner, old, use) paste0("The argument ", old, " of ", owner, " is gone. Use ", use, ".")
  settings <- function(control) paste0("the base settings of ", control, ", such as trex_", control, "(K = 50)")
  biobank <- "the settings of biobank_screening_control, such as trex_biobank_screening_control(K = 50, n_blocks = 10)"

  expect_error(.quiet(TRexDASelector$new(d$X, d$y, control = base)),
               gone("TRexDASelector$new()", "control", settings("da_control")), fixed = TRUE)
  expect_error(.quiet(TRexGVSSelector$new(d$X, d$y, control = base)),
               gone("TRexGVSSelector$new()", "control", settings("gvs_control")), fixed = TRUE)
  expect_error(.quiet(TRexScreeningSelector$new(d$X, d$y, control = base)),
               gone("TRexScreeningSelector$new()", "control", settings("screening_control")), fixed = TRUE)
  expect_error(.quiet(TRexTikhonovSelector$new(d$X, d$y, tikhonov_control = tik, control = base)),
               gone("TRexTikhonovSelector$new()", "control", settings("tikhonov_control")), fixed = TRUE)
  for (old in c("control", "screen_control")) {
    arguments <- stats::setNames(list(d$X, d$y, if (old == "control") base else trex_screening_control()),
                                 c("X", "Y", old))
    expect_error(.quiet(do.call(TRexBiobankScreeningSelector$new, arguments)),
                 gone("TRexBiobankScreeningSelector$new()", old, biobank), fixed = TRUE)
  }
  expect_error(trex_gvs_lambda2_power_rule(d$X, d$y, control = base, grid = c(0, 1)),
               gone("trex_gvs_lambda2_power_rule()", "control", settings("gvs_control")), fixed = TRUE)
  expect_error(trex_tikhonov_lambda2_power_rule(d$X, d$y, tikhonov_control = tik, control = base, grid = c(0, 1)),
               gone("trex_tikhonov_lambda2_power_rule()", "control", settings("tikhonov_control")), fixed = TRUE)

  # A call by position of 2.0.3 puts the base control in its place, and NULL, the default of GVS and
  # Tikhonov in 2.0.3, passes
  expect_error(.quiet(TRexDASelector$new(d$X, d$y, 0.1, 1, FALSE, trex_da_control(), base)),
               gone("TRexDASelector$new()", "control", settings("da_control")), fixed = TRUE)
  expect_s3_class(.quiet(TRexGVSSelector$new(d$X + 0, d$y, 0.1, 1, FALSE, trex_gvs_control(K = 3), NULL)),
                  "TRexGVSSelector")
  expect_error(.quiet(TRexDASelector$new(d$X, d$y, 0.1, 1, FALSE, trex_da_control(), NULL, 7)),
               "TRexDASelector$new() got an argument without a name after its last argument.", fixed = TRUE)
  # An old name beside its new name, and a name that the constructor does not know
  expect_error(.quiet(TRexScreeningSelector$new(d$X, d$y, screening_control = trex_screening_control(),
                                                screen_control = trex_screening_control())),
               "TRexScreeningSelector$new() got the argument 'screening_control' and its old name 'screen_control'.",
               fixed = TRUE)
  expect_error(.quiet(TRexDASelector$new(d$X, d$y, method = "AR1")),
               "TRexDASelector$new() got an unused argument: method", fixed = TRUE)
  # No selector was built, so the design is untouched
  expect_identical(d$X, X0)
})


# =======================================================================================
# The selectors: a function each, and the class name warns at $new()
# =======================================================================================

# Fresh data, a short run and the seed for each selector
.selector_arguments <- function(cls, released = FALSE) {
  d <- .small_problem()
  # tFDR, seed and verbose: in the control of today, as arguments of $new() of 2.0.3
  run <- list(tFDR = 0.2, seed = 2, verbose = FALSE)
  control <- switch(
    cls,
    TRexSelector = list(trex_control = trex_control(K = 3)),
    TRexDASelector = list(da_control = trex_da_control(K = 3)),
    TRexGVSSelector = list(gvs_control = trex_gvs_control(K = 3)),
    TRexScreeningSelector = list(screening_control = trex_screening_control(K = 3)),
    TRexBiobankScreeningSelector = list(biobank_screening_control = trex_biobank_screening_control(K = 3)),
    TRexSPCASelector = list(spca_control = trex_spca_control(K = 3, max_dummy_multiplier = 2)),
    TRexTikhonovSelector = list(tikhonov_control = trex_tikhonov_control(tikhonov_K = diag(8), lambda2 = 1, K = 3))
  )
  data <- if (cls == "TRexSPCASelector") list(d$X) else list(d$X, d$y)
  if (cls == "TRexScreeningSelector") run$tFDR <- NULL
  if (cls == "TRexSPCASelector") run <- list(M = 1, tFDR = 0.2, seed = 2)
  if (released) {
    return(c(data, run, control))
  }
  c(data, lapply(control, modifyList, run))
}

# What a run selects: the biobank selector returns its record, the SPCA selector its loadings
.selection <- function(selector) {
  out <- selector$select()
  if (inherits(selector, "TRexBiobankScreeningSelector")) {
    return(out$selected_indices)
  }
  if (inherits(selector, "TRexSPCASelector")) {
    return(selector$V)
  }
  selector$selected_indices
}


test_that("every selector has its function, and the class name warns at $new()", {
  classes <- .old_names()$classes
  for (cls in names(.selector_functions)) {
    fn <- .selector_functions[[cls]]
    expect_identical(classes[[cls]], c(class = paste0(".", cls), use = fn), info = cls)

    by_function <- do.call(fn, .selector_arguments(cls))
    expect_identical(class(by_function)[1], cls, info = cls)

    result <- .with_deprecations(do.call(get(cls)$new, .selector_arguments(cls, released = TRUE)))
    expect_identical(result$messages, paste0(cls, "$new() is deprecated. Use ", fn, "()."), info = cls)
    expect_identical(class(result$value), class(by_function), info = cls)
    expect_identical(.selection(result$value), .selection(by_function), info = cls)
  }
})


test_that("the function of a selector takes the data and one control, as in C++ and Python", {
  expected <- list(
    trex_selector = c("X", "y", "trex_control"),
    trex_da_selector = c("X", "y", "da_control"),
    trex_gvs_selector = c("X", "y", "gvs_control"),
    trex_screening_selector = c("X", "y", "screening_control"),
    trex_biobank_screening_selector = c("X", "Y", "biobank_screening_control"),
    trex_spca_selector = c("X", "spca_control"),
    trex_tikhonov_selector = c("X", "y", "tikhonov_control")
  )
  for (fn in names(expected)) {
    arguments <- formals(get(fn))
    expect_identical(names(arguments), expected[[fn]], info = fn)
    control <- expected[[fn]][grepl("_control$", expected[[fn]])]
    if (fn == "trex_tikhonov_selector") {
      expect_identical(arguments[[control]], quote(expr = ), info = fn)
    } else {
      expect_null(arguments[[control]], info = fn)
    }
  }
})


test_that("a NULL control takes the default control", {
  d <- .small_problem()
  pairs <- list(
    list(trex_selector, list(trex_control = trex_control())),
    list(trex_da_selector, list(da_control = trex_da_control())),
    list(trex_gvs_selector, list(gvs_control = trex_gvs_control())),
    list(trex_screening_selector, list(screening_control = trex_screening_control()))
  )
  # The default control draws its seed, so the settings of the two selectors are compared
  settings <- function(selector) {
    list(tFDR = selector$tFDR, K = selector$K, max_dummy_multiplier = selector$max_dummy_multiplier,
         use_max_T_stop = selector$use_max_T_stop, tloop_stagnation_stop = selector$tloop_stagnation_stop)
  }
  for (pair in pairs) {
    run <- function(control) settings(do.call(pair[[1]], c(list(d$X + 0, d$y), control)))
    expect_identical(run(list()), run(pair[[2]]), info = names(pair[[2]]))
  }
  expect_error(trex_tikhonov_selector(d$X, d$y), "tikhonov_control is required")
})


test_that("a class of a user that inherits from a selector class keeps working with a warning", {
  d <- .small_problem()
  MySelector <- R6::R6Class("MySelector", inherit = TRexSelector, public = list(mine = function() "mine"))
  result <- .with_deprecations(MySelector$new(d$X + 0, d$y, tFDR = 0.2, seed = 2, verbose = FALSE,
                                              trex_control = trex_control(K = 3)))
  expect_identical(result$messages, "TRexSelector$new() is deprecated. Use trex_selector().")
  expect_identical(class(result$value), c("MySelector", "TRexSelector", "R6"))
  expect_identical(result$value$mine(), "mine")
  expect_identical(.selection(result$value),
                   .selection(trex_selector(d$X + 0, d$y,
                                            trex_control = trex_control(tFDR = 0.2, K = 3, seed = 2, verbose = FALSE))))
})


test_that("the two functions of K take the K of the papers, and the old names warn", {
  renamed <- c(trex_gamma_to_k = "trex_gamma_to_K", trex_build_group_centering_k = "trex_build_group_centering_K")
  expect_identical(.old_names()$functions[names(renamed)], renamed)
  skip_if_not_installed("Matrix")
  arguments <- list(trex_gamma_to_k = list(diff(diag(5))), trex_build_group_centering_k = list(rep(1:2, each = 3)))
  for (old in names(renamed)) {
    result <- .with_deprecations(do.call(old, arguments[[old]]))
    expect_identical(result$messages, paste0(old, "() is deprecated. Use ", renamed[[old]], "()."))
    expect_identical(result$value, do.call(renamed[[old]], arguments[[old]]))
  }
})


# =======================================================================================
# The state of the selectors: renamed fields, T_star and the records
# =======================================================================================

test_that("every old field of a selector warns and gives its new field", {
  fields <- .old_names()$fields
  expect_identical(lengths(fields),
                   c(.TRexSelector = 10L, .TRexDASelector = 4L, .TRexGVSSelector = 3L, .TRexScreeningSelector = 3L,
                     .TRexSPCASelector = 2L))
  selectors <- c(.TRexSelector = "TRexSelector", .TRexDASelector = "TRexDASelector",
                 .TRexGVSSelector = "TRexGVSSelector", .TRexScreeningSelector = "TRexScreeningSelector",
                 .TRexSPCASelector = "TRexSPCASelector")
  for (generator in names(fields)) {
    cls <- selectors[[generator]]
    selector <- do.call(.selector_functions[[cls]], .selector_arguments(cls))
    .selection(selector)
    for (old in names(fields[[generator]])) {
      new <- fields[[generator]][[old]]
      result <- .with_deprecations(selector[[old]])
      expect_identical(result$messages, paste0(cls, "$", old, " is deprecated. Use ", new, "."), info = old)
      expect_identical(result$value, selector[[new]], info = old)
    }
  }
})


test_that("T_star is the stopping time of the selection", {
  selector <- do.call(trex_selector, .selector_arguments("TRexSelector"))
  expect_identical(selector$T_star, 0L)
  selector$select()
  expect_type(selector$T_star, "integer")
  expect_gte(selector$T_star, 1L)
  expect_lte(selector$T_star, max(selector$T_stop - 1L, 1L))
  expect_identical(which(selector$Phi_mat[selector$T_star, ] > selector$v_thresh), selector$selected_indices)
})


test_that("the records have the class, the names and the shape of C++ and Python", {
  d <- .small_problem()
  rule <- trex_gvs_lambda2_power_rule(d$X + 0, d$y,
                                      gvs_control = trex_gvs_control(K = 3, max_dummy_multiplier = 2, seed = 2,
                                                                     verbose = FALSE),
                                      trex_lambda2_power_rule_control(grid = c(0, 1)))
  expect_identical(class(rule), c("Lambda2PowerRuleResult", "trex_record"))
  expect_named(rule, c("lambda2", "index", "selection", "grid_scale", "seed", "counts", "probes", "pick",
                       "at_lower_end", "at_upper_end", "seconds"))
  expect_identical(class(rule$pick), c("Lambda2PickInfo", "trex_record"))
  expect_named(rule$pick, c("index", "max_num_selected", "num_ties"))
  expect_identical(rule$pick$index, rule$index)
  expect_identical(class(rule$probes[[1]]), c("Lambda2Probe", "trex_record"))
  expect_named(rule$probes[[1]], c("lambda2", "selected_indices", "T_stop", "seconds"))
  expect_identical(rule$selection, rule$probes[[rule$index]]$selected_indices)

  tikhonov <- trex_tikhonov_selector(d$X + 0, d$y,
                                     tikhonov_control = trex_tikhonov_control(tFDR = 0.2, tikhonov_K = diag(8), K = 3,
                                                                              pilot_grid = c(0, 1), pilot_K = 2,
                                                                              seed = 2, verbose = FALSE))
  tikhonov$select()
  expect_identical(class(tikhonov$lambda2_pilot), c("Lambda2PilotResult", "trex_record"))
  expect_identical(class(tikhonov$lambda2_pilot$pick), c("Lambda2PickInfo", "trex_record"))
  expect_false("max_selected" %in% names(tikhonov$lambda2_pilot))
  expect_identical(class(tikhonov$lambda2_cv_diagnostics), c("Lambda2CVDiagnostics", "trex_record"))
  expect_true("num_profile_at_edge" %in% names(tikhonov$lambda2_cv_diagnostics))
  expect_identical(class(tikhonov$dummy_clusters), c("DummyClusters", "trex_record"))
  expect_named(tikhonov$dummy_clusters, c("assigned_groups", "num_groups", "hc_linkage_used"))

  record <- trex_biobank_screening_selector(d$X + 0, d$y, trex_biobank_screening_control(K = 3, seed = 2))$select()
  expect_identical(class(record), c("TRexBiobankScreeningResult", "trex_record"))
  expect_named(record, c("phenotype_index", "selected_indices", "estimated_FDR", "method_used",
                         "estimated_FDR_ordinary", "estimated_FDR_bootstrap", "selected_indices_ordinary",
                         "selected_indices_bootstrap", "fallback_used"))
})


test_that("an old element name of a record warns and gives its value at the new place", {
  d <- .small_problem()
  rule <- trex_gvs_lambda2_power_rule(d$X + 0, d$y,
                                      gvs_control = trex_gvs_control(K = 3, max_dummy_multiplier = 2, seed = 2,
                                                                     verbose = FALSE),
                                      trex_lambda2_power_rule_control(grid = c(0, 1)))
  old <- function(record, name) .with_deprecations(record[[name]])
  checks <- list(
    list(rule, "selected", "selection", rule$selection),
    list(rule, "max_selected", "pick$max_num_selected", rule$pick$max_num_selected),
    list(rule, "n_ties", "pick$num_ties", rule$pick$num_ties),
    list(rule, "grid", "probes[[k]]$lambda2", vapply(rule$probes, function(probe) probe$lambda2, 1)),
    list(rule$probes[[1]], "selected", "selected_indices", rule$probes[[1]]$selected_indices)
  )
  tikhonov <- trex_tikhonov_selector(d$X + 0, d$y,
                                     tikhonov_control = trex_tikhonov_control(tFDR = 0.2, tikhonov_K = diag(8), K = 3,
                                                                              pilot_grid = c(0, 1), pilot_K = 2,
                                                                              seed = 2, verbose = FALSE))
  tikhonov$select()
  pilot <- tikhonov$lambda2_pilot
  clusters <- tikhonov$dummy_clusters
  diagnostics <- tikhonov$lambda2_cv_diagnostics
  record <- trex_biobank_screening_selector(d$X + 0, d$y, trex_biobank_screening_control(K = 3, seed = 2))$select()
  checks <- c(checks, list(
    list(pilot, "max_selected", "pick$max_num_selected", pilot$pick$max_num_selected),
    list(pilot, "n_ties", "pick$num_ties", pilot$pick$num_ties),
    list(diagnostics, "n_profile_at_edge", "num_profile_at_edge", diagnostics$num_profile_at_edge),
    list(clusters, "groups", "assigned_groups", clusters$assigned_groups),
    list(clusters, "max_clusters", "num_groups", clusters$num_groups),
    list(clusters, "hc_method_used", "hc_linkage_used", clusters$hc_linkage_used),
    list(record, "used_fallback_trex", "fallback_used", record$fallback_used),
    list(record, "estimated_FDR_screen_ordinary", "estimated_FDR_ordinary", record$estimated_FDR_ordinary),
    list(record, "estimated_FDR_screen_bootstrap", "estimated_FDR_bootstrap", record$estimated_FDR_bootstrap),
    list(record, "selected_indices_screen_ordinary", "selected_indices_ordinary", record$selected_indices_ordinary),
    list(record, "selected_indices_screen_bootstrap", "selected_indices_bootstrap",
         record$selected_indices_bootstrap)
  ))
  design <- trex_normalize_design(d$X, d$y)
  checks <- c(checks, list(
    list(design, "X_means", "params$X_means", design$params$X_means),
    list(design, "X_scales", "params$X_scales", design$params$X_scales),
    list(design, "y_mean", "params$y_mean", design$params$y_mean)
  ))
  for (check in checks) {
    by_brackets <- old(check[[1]], check[[2]])
    expect_identical(by_brackets$messages, paste0("The element ", check[[2]], " is deprecated. Use ", check[[3]], "."),
                     info = check[[2]])
    expect_identical(by_brackets$value, check[[4]], info = check[[2]])
    by_dollar <- .with_deprecations(eval(call("$", check[[1]], as.name(check[[2]]))))
    expect_identical(by_dollar$value, check[[4]], info = check[[2]])
    expect_length(by_dollar$messages, 1L)
  }
  # The names show the new elements alone, and a name that never was one gives NULL without a word
  expect_false(any(c("selected", "grid", "max_selected", "n_ties") %in% names(rule)))
  expect_no_warning(expect_null(rule$no_such_element))
  expect_identical(.old_names()$elements$Lambda2Probe, c(selected = "selected_indices"))
})


# The option of setup.R holds again for the test files that follow
options(.option_of_setup)
