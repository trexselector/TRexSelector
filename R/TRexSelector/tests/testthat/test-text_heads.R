# =============================================================================
# The head of a text that the R package raises itself
# =============================================================================
# A text of R's own reads "<head>: <sentence>" and carries no call, as a text of the C++ library arrives.
# The head is the name the library uses for the object, and the R function where only R has it.

local_data <- function() {
  set.seed(11)
  n <- 30L
  p <- 8L
  X <- matrix(rnorm(n * p), n, p)
  list(X = X, y = as.numeric(X[, 1] * 2 + rnorm(n)), n = n, p = p)
}

test_that("a text of the package starts with the name of its owner and carries no call", {
  e <- tryCatch(trex_control(max_dummy_multiplier = 0), error = identity)
  expect_identical(conditionMessage(e), "trex_control: max_dummy_multiplier must be >= 1. Got: 0")
  expect_null(conditionCall(e))
  # NA and a vector get the text of the package and not one of R
  expect_error(trex_control(max_dummy_multiplier = NA),
               "trex_control: max_dummy_multiplier must be >= 1. Got: NA", fixed = TRUE)
  expect_error(trex_control(max_outer_threads = c(1, 2)),
               "trex_control: max_outer_threads must be >= 1. Got: a numeric vector of length 2", fixed = TRUE)
  expect_error(trex_control(precentered = 1), "trex_control: precentered must be TRUE or FALSE.", fixed = TRUE)
  expect_error(trex_control(solver_type = "FOO"), "in any case. Got: \"FOO\"", fixed = TRUE)
})

test_that("a control function that builds on another one keeps its own name in front", {
  expect_error(trex_da_control(max_dummy_multiplier = 0),
               "trex_da_control: max_dummy_multiplier must be >= 1. Got: 0", fixed = TRUE)
  expect_error(trex_spca_control(solver_type = "FOO"), "^trex_spca_control: solver_type must be one of ")
  expect_error(trex_tikhonov_control(tikhonov_K = diag(2), tFDR = "a"),
               "trex_tikhonov_control: tFDR must be in [0, 1]. Got: a", fixed = TRUE)
  expect_error(trex_gvs_control(gvs_type = "EN", lambda2_method = "CV_1SE_IEN_CCD"),
               "^trex_gvs_control: lambda2_method must be ")
})

test_that("a control function that is called in the argument of another function names itself", {
  d <- local_data()
  # R evaluates the argument while the selector function runs, and the text still names the control function
  expect_error(trex_da_selector(d$X + 0, d$y, trex_da_control(tFDR = "a")),
               "trex_da_control: tFDR must be in [0, 1]. Got: a", fixed = TRUE)
  expect_error(trex_control(dummy_distribution = trex_dummy_distribution(type = "FOO")),
               "^trex_dummy_distribution: type must be one of ")
})

test_that("a selector, a method and a field name the class", {
  d <- local_data()
  expect_error(trex_da_selector(d$X + 0, d$y, 5),
               "TRexDASelector: da_control must be a list from trex_da_control() or NULL. Got: 5.", fixed = TRUE)
  selector <- trex_da_selector(d$X + 0, d$y, trex_da_control(K = 3, seed = 1, verbose = FALSE))
  e <- tryCatch(selector$tFDR <- 0.2, error = identity)
  expect_identical(conditionMessage(e), "TRexDASelector: tFDR is read-only.")
  expect_null(conditionCall(e))
  expect_error(selector$rho_thresh <- 1, "TRexDASelector: rho_thresh is read-only.", fixed = TRUE)
  base <- trex_selector(d$X + 0, d$y, trex_control(K = 3, seed = 1, verbose = FALSE))
  expect_error(base$selected_var <- 1, "TRexSelector: selected_var is read-only.", fixed = TRUE)
  expect_error(base$.ptr_X <- 1, "TRexSelector: .ptr_X is read-only.", fixed = TRUE)
  fit <- ml_ridge_cv()
  expect_error(fit$fit(d$X, rep("a", d$n)),
               "RidgeCV: fit(): y must be numeric. Got: a character vector of length 30", fixed = TRUE)
  expect_error(fit$fit(d$X, d$y, n_folds = 1.5),
               "RidgeCV: fit(): n_folds must be a single whole number. Got: 1.5", fixed = TRUE)
  expect_error(fit$set_low_memory(1), "RidgeCV: low_memory must be TRUE or FALSE.", fixed = TRUE)
  expect_error(ml_zscore_scaler()$save(5),
               "ZScoreScaler: save(): filename must be a single string. Got: a number", fixed = TRUE)
})

test_that("a text of the glue on a control list names the control function of the field", {
  d <- local_data()
  by_hand <- trex_da_control(seed = 1, verbose = FALSE)
  by_hand$da_method <- "FOO"
  expect_error(trex_da_selector(d$X + 0, d$y, by_hand),
               paste("trex_da_control: da_method must be one of \"BT\", \"AR1\", \"EQUI\", \"NN\", \"PRIOR_GROUPS\".",
                     "Got: \"FOO\""), fixed = TRUE)
  # The string as it was written, and not its upper-case copy that the glue compares
  by_hand <- trex_da_control(seed = 1, verbose = FALSE)
  by_hand$hc_linkage <- "foo"
  expect_error(trex_da_selector(d$X + 0, d$y, by_hand), "hc_linkage must be one of ", fixed = TRUE)
  expect_error(trex_da_selector(d$X + 0, d$y, by_hand), "Got: \"foo\"", fixed = TRUE)
  by_hand <- trex_da_control(seed = 1, verbose = FALSE)
  by_hand$lloop_strategy <- "FOO"
  expect_error(trex_da_selector(d$X + 0, d$y, by_hand), "trex_control: lloop_strategy must be one of ", fixed = TRUE)
  by_hand <- trex_screening_control(seed = 1, verbose = FALSE)
  by_hand$R_boot <- 1
  expect_error(trex_screening_selector(d$X + 0, d$y, by_hand), "trex_screening_control: R_boot must be >= 2. Got: 1",
               fixed = TRUE)
  expect_error(trex_selector(d$X + 0, d$y, trex_control(K = 1.5)),
               "trex_control: K must be a whole number >= 0. Got: 1.5", fixed = TRUE)
})

test_that("a logical at a count, a fraction at T_stop and the sizes of an SVD are refused", {
  d <- local_data()
  expect_error(trex_control(K = TRUE), "trex_control: K must be numeric. Got: a logical value", fixed = TRUE)
  expect_error(trex_selector(d$X + 0, d$y, list()), "Got: an empty list.", fixed = TRUE)
  expect_error(metric_fdp(c(TRUE, TRUE), 1),
               "metric_fdp: selected_indices must be numeric. Got: a logical vector of length 2", fixed = TRUE)
  solver <- tsolver_lars(d$X + 0, d$X[, rev(seq_len(d$p))] + 0, d$y + 0)
  expect_error(solver$execute_step(-0.5), "TLARS: execute_step(): T_stop must be a whole number >= 0. Got: -0.5",
               fixed = TRUE)
  expect_error(ml_svd(min_dim_thresh = -1), "SVD: min_dim_thresh must be >= 0. Got: -1", fixed = TRUE)
  expect_error(ml_svd(min_dim_thresh = NA), "SVD: min_dim_thresh must be a single whole number. Got: NA",
               fixed = TRUE)
  expect_error(ml_svd(block_size = 1.5), "SVD: block_size must be a single whole number. Got: 1.5", fixed = TRUE)
})

test_that("every control function refuses a logical at each argument whose default is a number", {
  controls <- list(trex_control = trex_control, trex_da_control = trex_da_control,
                   trex_gvs_control = trex_gvs_control, trex_screening_control = trex_screening_control,
                   trex_biobank_screening_control = trex_biobank_screening_control,
                   trex_tikhonov_control = trex_tikhonov_control, trex_spca_control = trex_spca_control,
                   tsolver_options = tsolver_options)
  checked <- 0L
  for (name in names(controls)) {
    defaults <- formals(controls[[name]])
    for (arg in setdiff(names(defaults), "...")) {
      if (!(is.numeric(defaults[[arg]]) || is.call(defaults[[arg]]))) next
      number <- tryCatch(eval(defaults[[arg]], baseenv()), error = function(e) NULL)
      if (!(is.numeric(number) && length(number) == 1L)) next
      # tFDR and seed keep the texts of their own check, which runs first
      text <- if (arg %in% c("tFDR", "seed")) paste0(name, ": ", arg) else
        paste0(name, ": ", arg, " must be numeric. Got: a logical value")
      expect_error(do.call(controls[[name]], stats::setNames(list(TRUE), arg)), text, fixed = TRUE)
      checked <- checked + 1L
    }
  }
  expect_gt(checked, 100L)
})

test_that("the fits, the scalers and the T-solver methods refuse a logical where a number belongs", {
  d <- local_data()
  flag <- function(head, arg) paste0(head, ": ", arg, " must be numeric. Got: a logical value")
  expect_error(ml_elastic_net()$fit(d$X, d$y, alpha = TRUE), flag("ElasticNet: fit()", "alpha"), fixed = TRUE)
  expect_error(ml_elastic_net()$fit_grid(d$X, d$y, c(1, 0.1), tol = TRUE), flag("ElasticNet: fit_grid()", "tol"),
               fixed = TRUE)
  expect_error(ml_elastic_net_cv()$fit(d$X, d$y, seed = TRUE), flag("ElasticNetCV: fit()", "seed"), fixed = TRUE)
  expect_error(ml_ridge_cv()$fit(d$X, d$y, lambda_ratio = TRUE), flag("RidgeCV: fit()", "lambda_ratio"),
               fixed = TRUE)
  expect_error(ml_zscore_scaler()$fit(d$X, thresh = TRUE), flag("ZScoreScaler: fit()", "thresh"), fixed = TRUE)
  expect_error(ml_lp_norm_scaler()$fit_transform(d$X, thresh = TRUE), flag("LpNormScaler: fit_transform()", "thresh"),
               fixed = TRUE)
  set.seed(12)
  D <- matrix(stats::rnorm(d$n * d$p), d$n, d$p)
  solver <- tsolver_lars(d$X + 0, D + 0, d$y + 0)
  expect_error(solver$execute_step(TRUE), flag("TLARS: execute_step()", "T_stop"), fixed = TRUE)
  expect_error(solver$execute_step(FALSE), flag("TLARS: execute_step()", "T_stop"), fixed = TRUE)
  expect_identical(solver$get_num_steps(), 0L)
  expect_error(solver$set_tolerance(TRUE), flag("TLARS: set_tolerance()", "tol"), fixed = TRUE)
  expect_error(solver$set_tie_seed(TRUE), flag("TLARS: set_tie_seed()", "seed"), fixed = TRUE)
  expect_error(solver$set_exchangeable_tie(0.5, floor = TRUE), flag("TLARS: set_exchangeable_tie()", "floor"),
               fixed = TRUE)
  expect_error(solver$set_kahan_refresh_interval(TRUE), flag("TLARS: set_kahan_refresh_interval()", "interval"),
               fixed = TRUE)
  solver$execute_step(2)
  expect_error(solver$get_cp(TRUE), flag("TLARS: get_cp()", "sigma_hat_sq"), fixed = TRUE)
})

test_that("a logical response counts as 0 and 1, and the sizes of an SVD are whole numbers up to 2^53", {
  d <- local_data()
  yl <- d$y > 0
  set.seed(12)
  D <- matrix(stats::rnorm(d$n * d$p), d$n, d$p)
  from_flags <- tsolver_lars(d$X + 0, D + 0, yl)$execute_step(3)
  from_numbers <- tsolver_lars(d$X + 0, D + 0, as.numeric(yl))$execute_step(3)
  expect_identical(from_flags$get_beta(), from_numbers$get_beta())
  control <- trex_biobank_screening_control(K = 2, seed = 1, verbose = FALSE)
  expect_identical(trex_biobank_screening_selector(d$X + 0, yl, control)$select(),
                   trex_biobank_screening_selector(d$X + 0, as.numeric(yl), control)$select())
  # Eigen::Index in C++ and Python, so R takes a threshold beyond its integer range as well
  expect_identical(ml_svd(min_dim_thresh = 1e12)$compute(d$X, M = 2)$U, ml_svd()$compute(d$X, M = 2)$U)
  expect_error(ml_svd(min_dim_thresh = 2^60), "SVD: min_dim_thresh must be a single whole number. Got: ",
               fixed = TRUE)
})

test_that("T-Rex+SPCA: the library refuses the bounds of M and tFDR, and R a value that is no whole number", {
  d <- local_data()
  new_spca <- function(...) trex_spca_selector(d$X + 0, trex_spca_control(..., verbose = FALSE))
  e <- tryCatch(new_spca(M = 0), error = identity)
  expect_identical(conditionMessage(e), "TRexSPCASelector: M must be >= 1. Got: 0")
  expect_s3_class(e, "std::invalid_argument")
  expect_error(new_spca(M = d$p + 1L), "TRexSPCASelector: M must be <= min(n, p). Got: M = 9, n = 30, p = 8",
               fixed = TRUE)
  expect_error(new_spca(M = 2, tFDR = 2), "TRexSPCASelector: tFDR must be in [0, 1]. Got: 2", fixed = TRUE)
  expect_error(trex_spca_control(M = 1.5), "trex_spca_control: M must be a single whole number. Got: 1.5",
               fixed = TRUE)
  by_hand <- trex_spca_control(M = 2, verbose = FALSE)
  by_hand$M <- NA_real_
  expect_error(trex_spca_selector(d$X + 0, by_hand), "TRexSPCASelector: M must be a single whole number. Got: NA",
               fixed = TRUE)
})

test_that("the texts of a memory-mapped matrix, a T-solver, a metric and a utility carry their head", {
  d <- local_data()
  path <- tempfile(fileext = ".bin")
  m <- mem_create(path, 3, 2)
  on.exit({
    mem_close(m)
    unlink(path)
  })
  expect_error(m[4, 1], "MemoryMappedMatrix: the row index 4 is out of bounds of the 3 x 2 matrix.", fixed = TRUE)
  expect_error(m[1, 3], "MemoryMappedMatrix: the column index 3 is out of bounds of the 3 x 2 matrix.", fixed = TRUE)
  expect_error(m[c(1, 3), 1], "MemoryMappedMatrix: the row indices must be consecutive and ascending, as 3:7 is.",
               fixed = TRUE)
  expect_error(m[NA, 1], "MemoryMappedMatrix: the row index NA is out of bounds of the 3 x 2 matrix.", fixed = TRUE)
  expect_error(m[4, 1] <- 1, "MemoryMappedMatrix: the row index 4 is out of bounds of the 3 x 2 matrix.", fixed = TRUE)
  expect_error(mem_create(path, 3, 2), "mem_create: the file '", fixed = TRUE)
  expect_error(mem_matrix(tempfile(), 3, 2, mode = "READ_ONLY"), "and mode = \"READ_ONLY\" needs an existing file.",
               fixed = TRUE)
  expect_error(tsolver_lars(list(1), d$X + 0, d$y),
               "T-solver: X must be a numeric matrix or a memory-mapped matrix. Got: a list", fixed = TRUE)
  solver <- tsolver_lars(d$X + 0, d$X[, rev(seq_len(d$p))] + 0, d$y + 0)
  expect_error(solver$get_beta(1.5), "TLARS: get_beta(): step must be a single whole number. Got: 1.5", fixed = TRUE)
  expect_error(solver$execute_step(1.5), "TLARS: execute_step(): T_stop must be a whole number >= 0. Got: 1.5",
               fixed = TRUE)
  expect_error(metric_fdp(c(-1, 2), c(1, 2)),
               "metric_fdp: selected_indices must hold whole numbers >= 0. Got: -1 at position 1", fixed = TRUE)
  expect_error(ml_cut_tree(list(1), 5, 2),
               "cut_tree: linkage must be a numeric matrix, as ml_agglomerative_cluster() returns it. Got: a list",
               fixed = TRUE)
  expect_error(trex_set_temp_dir(5), "set_temp_dir: temp_dir must be a single string. Got: a number", fixed = TRUE)
})
