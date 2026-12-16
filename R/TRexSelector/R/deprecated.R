# =============================================================================
# deprecated.R - Old names that stay for one release
# =============================================================================
#
# The naming pass gives the package the names that C++ and Python carry as well.
# Every old name stays for one release: it warns with a "deprecatedWarning" that
# names the new name, and then it does what the new name does. The tables of
# this file hold the old names, and .install_old_names() puts them in place.

# -----------------------------------------------------------------------------
# The tables of the old names
# -----------------------------------------------------------------------------

# Old function names, c(old = "new"): both are exported functions.
.OLD_FUNCTIONS <- c(
  trex_fdp = "metric_fdp",
  trex_tpp = "metric_tpp",
  trex_precision = "metric_precision",
  trex_recall = "metric_recall",
  trex_fdp_dense = "metric_fdp_dense",
  trex_tpp_dense = "metric_tpp_dense",
  trex_screen_control = "trex_screening_control",
  trex_biobank_control = "trex_biobank_screening_control",
  trex_gamma_to_k = "trex_gamma_to_K",
  trex_build_group_centering_k = "trex_build_group_centering_K"
)

# Old exported class names, list(old = c(class = "<generator>", use = "<function>")):
# the generator is the internal R6 generator, the function constructs its objects.
.OLD_CLASSES <- list(
  TRexSelector = c(class = ".TRexSelector", use = "trex_selector"),
  TRexDASelector = c(class = ".TRexDASelector", use = "trex_da_selector"),
  TRexGVSSelector = c(class = ".TRexGVSSelector", use = "trex_gvs_selector"),
  TRexScreeningSelector = c(class = ".TRexScreeningSelector", use = "trex_screening_selector"),
  TRexBiobankScreeningSelector = c(class = ".TRexBiobankScreeningSelector", use = "trex_biobank_screening_selector"),
  TRexSPCASelector = c(class = ".TRexSPCASelector", use = "trex_spca_selector"),
  TRexTikhonovSelector = c(class = ".TRexTikhonovSelector", use = "trex_tikhonov_selector"),
  MLZScoreScaler = c(class = ".MLZScoreScaler", use = "ml_zscore_scaler"),
  MLLpNormScaler = c(class = ".MLLpNormScaler", use = "ml_lp_norm_scaler"),
  MLRidgeCV = c(class = ".MLRidgeCV", use = "ml_ridge_cv"),
  MLElasticNet = c(class = ".MLElasticNet", use = "ml_elastic_net"),
  MLElasticNetCV = c(class = ".MLElasticNetCV", use = "ml_elastic_net_cv"),
  MLSVD = c(class = ".MLSVD", use = "ml_svd"),
  MLPCA = c(class = ".MLPCA", use = "ml_pca"),
  MLRidge = c(class = ".MLRidge", use = "ml_ridge"),
  TLARS_Solver = c(class = ".TSolverLARS", use = "tsolver_lars"),
  TLASSO_Solver = c(class = ".TSolverLASSO", use = "tsolver_lasso"),
  TSTEPWISE_Solver = c(class = ".TSolverStepwise", use = "tsolver_stepwise"),
  TENET_Solver = c(class = ".TSolverENET", use = "tsolver_enet"),
  TENETAug_Solver = c(class = ".TSolverENETAug", use = "tsolver_enet_aug"),
  TIENETAug_Solver = c(class = ".TSolverIENETAug", use = "tsolver_ienet_aug"),
  TSTAGEWISE_Solver = c(class = ".TSolverStagewise", use = "tsolver_stagewise"),
  TOMP_Solver = c(class = ".TSolverOMP", use = "tsolver_omp"),
  TGP_Solver = c(class = ".TSolverGP", use = "tsolver_gp"),
  TACGP_Solver = c(class = ".TSolverACGP", use = "tsolver_acgp"),
  TMP_Solver = c(class = ".TSolverMP", use = "tsolver_mp"),
  TOOLS_Solver = c(class = ".TSolverOOLS", use = "tsolver_ools"),
  TNCGMP_Solver = c(class = ".TSolverNCGMP", use = "tsolver_ncgmp"),
  TAFS_Solver = c(class = ".TSolverAFS", use = "tsolver_afs"),
  TIENET_Solver = c(class = ".TSolverIENET", use = "tsolver_ienet"),
  TIKNET_Solver = c(class = ".TSolverTIKNET", use = "tsolver_tiknet")
)

# Old class names that an object carries after the names of its classes for one release, so that
# inherits() and an S3 method of an old name keep working, c(<class> = "<old class>"). TSolver_Base
# was not exported and has no shim.
.OLD_CLASS_NAMES <- c(
  TSolverBase = "TSolver_Base",
  TSolverLARS = "TLARS_Solver",
  TSolverLASSO = "TLASSO_Solver",
  TSolverStepwise = "TSTEPWISE_Solver",
  TSolverENET = "TENET_Solver",
  TSolverENETAug = "TENETAug_Solver",
  TSolverIENETAug = "TIENETAug_Solver",
  TSolverStagewise = "TSTAGEWISE_Solver",
  TSolverOMP = "TOMP_Solver",
  TSolverGP = "TGP_Solver",
  TSolverACGP = "TACGP_Solver",
  TSolverMP = "TMP_Solver",
  TSolverOOLS = "TOOLS_Solver",
  TSolverNCGMP = "TNCGMP_Solver",
  TSolverAFS = "TAFS_Solver",
  TSolverIENET = "TIENET_Solver",
  TSolverTIKNET = "TIKNET_Solver"
)

# Old method names of the R6 classes, list(<class> = c(old = "new")). The old methods
# stand in the source of the class with a line of help, and a test holds the two together.
.OLD_METHODS <- list(
  MLRidgeCV = c(
    cv_1se = "get_cv_1se",
    cv_min = "get_cv_min",
    get_cv_errors = "get_cv_mse",
    get_cv_std = "get_cv_sem",
    index_1se = "get_index_1se",
    index_min = "get_index_min",
    interpolates = "is_interpolating",
    selection_at_grid_edge = "is_selection_at_grid_edge"
  ),
  MLElasticNet = c(
    converged = "get_converged",
    n_nonconverged = "get_num_nonconverged"
  ),
  MLElasticNetCV = c(
    cv_1se = "get_cv_1se",
    cv_min = "get_cv_min",
    get_cv_errors = "get_cv_mse",
    get_cv_std = "get_cv_sem",
    index_1se = "get_index_1se",
    index_min = "get_index_min"
  ),
  TSolverBase = c(get_cp_with_sigma = "get_cp"),
  TSolverTIKNET = c(get_tikhonov_k = "get_tikhonov_K")
)

# Old active fields of the R6 classes, list(<generator> = c(old = "new")).
.OLD_FIELDS <- list(
  .TRexSelector = c(
    L = "dummy_multiplier_L", fdp_hat_mat = "FDP_hat_mat", phi_mat = "Phi_mat", r_mat = "R_mat",
    phi_prime = "Phi_prime", x_means = "X_means", x_l2_norms = "X_scales", max_num_dummies = "max_dummy_multiplier",
    max_T_stop = "use_max_T_stop", stagnation_check = "tloop_stagnation_stop"
  ),
  .TRexDASelector = c(
    FDP_hat_array_BT = "FDP_hat_array_bt", Phi_array_BT = "Phi_array_bt", R_array_BT = "R_array_bt",
    cor_coef = "corr_coef_used"
  ),
  .TRexGVSSelector = c(max_clusters = "num_groups", groups = "assigned_groups", hc_method_used = "hc_linkage_used"),
  .TRexScreeningSelector = c(
    used_bootstrap = "bootstrap_used", estimated_correlation = "corr_coef_used", beta_mat = "avg_beta"
  ),
  .TRexSPCASelector = c(adjusted_ev = "adjusted_explained_variance", cumulative_ev = "cumulative_explained_variance")
)

# Old element names of the records, list(<class> = c(old = "<new place>")). A new place is an element, a
# path such as pick$max_num_selected, or probes[[k]]$lambda2 for the value of every probe.
.OLD_ELEMENTS <- list(
  Lambda2CVDiagnostics = c(n_profile_at_edge = "num_profile_at_edge"),
  Lambda2PilotResult = c(max_selected = "pick$max_num_selected", n_ties = "pick$num_ties"),
  Lambda2PowerRuleResult = c(
    selected = "selection", grid = "probes[[k]]$lambda2", max_selected = "pick$max_num_selected",
    n_ties = "pick$num_ties"
  ),
  Lambda2Probe = c(selected = "selected_indices"),
  DummyClusters = c(groups = "assigned_groups", max_clusters = "num_groups", hc_method_used = "hc_linkage_used"),
  NormalizedDesign = c(X_means = "params$X_means", X_scales = "params$X_scales", y_mean = "params$y_mean"),
  TRexBiobankScreeningResult = c(
    estimated_FDR_screen_ordinary = "estimated_FDR_ordinary",
    estimated_FDR_screen_bootstrap = "estimated_FDR_bootstrap",
    selected_indices_screen_ordinary = "selected_indices_ordinary",
    selected_indices_screen_bootstrap = "selected_indices_bootstrap", used_fallback_trex = "fallback_used"
  )
)


# The value at the new place of an old element of a record.
.old_element <- function(x, path) {
  if (identical(path, "probes[[k]]$lambda2")) {
    return(vapply(.subset2(x, "probes"), function(probe) .subset2(probe, "lambda2"), numeric(1)))
  }
  for (name in strsplit(path, "$", fixed = TRUE)[[1L]]) {
    x <- .subset2(x, name)
  }
  x
}

# The new place of an old element name of a record, or NULL.
.old_element_path <- function(x, name) {
  if (!is.character(name) || length(name) != 1L || name %in% names(x)) {
    return(NULL)
  }
  table <- .OLD_ELEMENTS[[class(x)[1L]]]
  if (is.null(table) || !name %in% names(table)) {
    return(NULL)
  }
  table[[name]]
}

#' @export
#' @noRd
`$.trex_record` <- function(x, name) {
  path <- .old_element_path(x, name)
  if (is.null(path)) {
    return(NextMethod())
  }
  .warn_deprecated(paste0("The element ", name), path)
  .old_element(x, path)
}

#' @export
#' @noRd
`[[.trex_record` <- function(x, i, ...) {
  path <- .old_element_path(x, i)
  if (is.null(path)) {
    return(NextMethod())
  }
  .warn_deprecated(paste0("The element ", i), path)
  .old_element(x, path)
}

# Old argument names, list(<function> = c(old = "new")).
.OLD_ARGUMENTS <- list(
  mem_matrix_from = c(mat = "data"),
  ml_agglomerative_cluster = c(use_mmap = "use_memory_mapping"),
  ml_cut_tree = c(num_orig_objs = "n_objects", num_clusters = "n_clusters"),
  trex_control = c(solver = "solver_type", opt_threshold = "opt_thresh"),
  trex_da_control = c(cor_coef = "corr_coef", rho_thr_DA = "rho_thresh_da"),
  trex_gvs_control = c(lambda_2 = "lambda2", en_solver = "solver_type", groups = "prior_groups"),
  trex_screening_control = c(cor_coef = "corr_coef", rho_thr_DA = "rho_thresh_da",
                             trex_method = "screening_method", use_bootstrap_CI = "use_bootstrap_ci"),
  trex_spca_control = c(lambda_2 = "lambda2", en_solver = "solver_type", mode = "spca_mode"),
  trex_tikhonov_control = c(lambda_2 = "lambda2", pilot_L_multiplier = "pilot_dummy_multiplier"),
  trex_biobank_screening_control = c(target_FDR_trex = "tFDR"),
  trex_set_num_threads = c(n = "n_threads")
)

# Old argument names of methods, list("<class>$<method>" = c(old = "new")), which .old_argument() reads.
.SCALER_THRESH <- c(threshold = "thresh")
.OLD_METHOD_ARGUMENTS <- list(
  "MLZScoreScaler$fit" = .SCALER_THRESH,
  "MLZScoreScaler$fit_transform" = .SCALER_THRESH,
  "MLZScoreScaler$fit_transform_inplace" = .SCALER_THRESH,
  "MLZScoreScaler$inverse_transform_inplace" = c(X = "X_scaled"),
  "MLLpNormScaler$fit" = .SCALER_THRESH,
  "MLLpNormScaler$fit_transform" = .SCALER_THRESH,
  "MLLpNormScaler$fit_transform_inplace" = .SCALER_THRESH,
  "MLLpNormScaler$inverse_transform_inplace" = c(X = "X_scaled")
)

# The value of an argument of a method whose name changed. call is sys.call() of the method, dots its
# list(...) and value the value of the new argument. The old name warns and gives its value. R completes
# an old name that is the start of its new name before the method runs, so the name is read from the
# call as it was written, and any other old name arrives in the dots. An old name beside its new one
# stops, and so does any other argument in the dots.
.old_argument <- function(owner, call, dots, value) {
  renamed <- .OLD_METHOD_ARGUMENTS[[owner]]
  old <- names(renamed)[1L]
  new <- renamed[[1L]]
  written <- names(as.list(call))[-1L]
  if (is.null(written)) {
    written <- character()
  }
  if (length(dots)) {
    given <- if (is.null(names(dots))) rep("", length(dots)) else names(dots)
    unknown <- given[given != old]
    if (length(unknown)) {
      stop(owner, "() got an unused argument", if (nzchar(unknown[1L])) paste0(": ", unknown[1L]) else ".",
           call. = FALSE)
    }
  }
  if (!old %in% written) {
    return(value)
  }
  if (new %in% written) {
    stop(owner, "() got the argument '", new, "' and its old name '", old, "'.", call. = FALSE)
  }
  .warn_deprecated(paste0("The argument ", old), new)
  if (old %in% names(dots)) dots[[old]] else value
}

# Calls whose shape changed, list(<function> = c(old = "<old call>", new = "<new call>", note = "...")).
# The old shape runs for one release and warns with its entries old and new.
.OLD_CALL_SHAPES <- list(
  ml_pca = c(
    old = "ml_pca(X, M)",
    new = "ml_pca() and $fit(X, M)",
    note = "`$fit(X, M)` returns a `PCAResult`. `$fit()` of the old shape returns the object."
  ),
  trex_gvs_lambda2_power_rule = c(
    old = "trex_gvs_lambda2_power_rule(X, y, tFDR, gvs_control, control, seed, grid, knee_tolerance, verbose)",
    new = "trex_gvs_lambda2_power_rule(X, y, gvs_control, rule_control)",
    note = "The arguments go to the two controls, and the old shape keeps the seed 0 and stays quiet."
  ),
  trex_tikhonov_lambda2_power_rule = c(
    old = "trex_tikhonov_lambda2_power_rule(X, y, tFDR, tik_control, control, seed, grid, knee_tolerance, verbose)",
    new = "trex_tikhonov_lambda2_power_rule(X, y, tikhonov_control, rule_control)",
    note = "The arguments go to the two controls, and the old shape keeps the seed 0 and stays quiet."
  )
)

# Arguments that are gone, list(<function> = c(old = "<what to use>")).
.GONE_ARGUMENTS <- list(
  trex_gvs_lambda2_power_rule = c(control = "the base settings of gvs_control, such as trex_gvs_control(K = 50)"),
  trex_tikhonov_lambda2_power_rule = c(
    control = "the base settings of tikhonov_control, such as trex_tikhonov_control(K = 50)"
  )
)

# The arguments of the constructor $new() of a selector for one release, list(<class> = list(renamed =
# c(old = "new"), gone = c(old = "<what to use>"))), which .constructor_arguments() reads.
.BIOBANK_SETTINGS <- paste("the settings of biobank_screening_control, such as",
                           "trex_biobank_screening_control(K = 50, n_blocks = 10)")
.CONSTRUCTOR_ARGUMENTS <- list(
  TRexSelector = list(renamed = c(control = "trex_control")),
  TRexDASelector = list(gone = c(control = "the base settings of da_control, such as trex_da_control(K = 50)")),
  TRexGVSSelector = list(gone = c(control = "the base settings of gvs_control, such as trex_gvs_control(K = 50)")),
  TRexScreeningSelector = list(
    renamed = c(screen_control = "screening_control"),
    gone = c(control = "the base settings of screening_control, such as trex_screening_control(K = 50)")
  ),
  TRexTikhonovSelector = list(
    renamed = c(tik_control = "tikhonov_control"),
    gone = c(control = "the base settings of tikhonov_control, such as trex_tikhonov_control(K = 50)")
  ),
  TRexBiobankScreeningSelector = list(
    renamed = c(biobank_control = "biobank_screening_control"),
    gone = c(screen_control = .BIOBANK_SETTINGS, control = .BIOBANK_SETTINGS)
  ),
  TRexSPCASelector = list(renamed = c(control = "spca_control"))
)

# Old strings of an option, list(<function> = list(<argument> = c(old = "NEW"))).
# The new string is the enumerator of C++ and Python, which R takes in any case.
.OLD_VALUES <- list(
  mem_matrix = list(mode = c(readonly = "READ_ONLY", readwrite = "READ_WRITE")),
  ml_agglomerative_cluster = list(
    method = c("0" = "WARD", "1" = "AVERAGE", "2" = "COMPLETE", "3" = "SINGLE", "4" = "WPGMA",
               "5" = "MEDIAN", "6" = "CENTROID"),
    metric = c("0" = "EUCLIDEAN", "1" = "CORRELATION", "2" = "MANHATTAN",
               "3" = "CORRELATION_LSH_FILTER", "4" = "CORRELATION_LSH_APPROX")
  ),
  trex_dummy_distribution = list(type = c(StudentT = "STUDENT_T", UniformSphere = "UNIFORM_SPHERE",
                                          ConstrainedSparseRademacher = "CONSTRAINED_SPARSE_RADEMACHER")),
  trex_spca_control = list(spca_mode = c(ActiveSet = "ACTIVE_SET")),
  ml_lp_norm_scaler = list(norm_type = c("1" = "L1", "2" = "L2"))
)

# Exported objects of the versions before that stay for one release, c(<object> = "<what to use>").
.OLD_OBJECTS <- c(
  ml_linkage_method = "the strings of method, such as \"WARD\"",
  ml_distance_metric = "the strings of metric, such as \"EUCLIDEAN\""
)


# -----------------------------------------------------------------------------
# Shims: each helper builds an object that stands under an old name
# -----------------------------------------------------------------------------

# An environment on top of the frame of a caller, in which a function is found
# under its name. A call that is evaluated there carries the name, so an error
# of the function shows the name and not the code of the function.
.named_scope <- function(name, fn, frame) {
  scope <- new.env(parent = frame)
  assign(name, fn, envir = scope)
  scope
}

# A function under an old name: it has the arguments of the new function, warns
# and calls the new function with the arguments as they were given.
.deprecated_function <- function(old, new, envir = parent.frame()) {
  # The shim is called later, so nothing stays as a promise on a variable of the caller
  force(old)
  target <- get(new, envir = envir, mode = "function")
  shim <- function() {
    .warn_deprecated(paste0(old, "()"), paste0(new, "()"))
    call <- match.call()
    call[[1L]] <- as.name(new)
    eval(call, .named_scope(new, target, parent.frame()))
  }
  formals(shim) <- formals(target)
  shim
}

# An active field under an old name of an R6 class: reading and writing it
# warns and reads or writes the new field. R6 gives the function the
# environment of the object, so the names are written into its body.
.deprecated_active <- function(class_name, old, new) {
  shim <- function(value) NULL
  body(shim) <- bquote({
    .warn_deprecated(paste0(.(class_name), "$", .(old)), .(new))
    if (missing(value)) {
      self[[.(new)]]
    } else {
      self[[.(new)]] <- value
    }
  })
  shim
}

# An R6 generator under an old class name: its objects carry the class of the
# internal generator, and $new() warns and names the function to use. A class
# of a user that inherits from the old name keeps working. With released, a
# function with the arguments of $new() of 2.0.3, $new() takes those arguments
# and hands the arguments of today to the internal generator. The function gets
# the names that the caller wrote in .named, so an old name warns only if written.
.deprecated_class <- function(old, generator, use, released = NULL) {
  # R6 reads the generator when the first object is built, so it is fixed here
  force(generator)
  force(released)
  # The body is a quoted expression with the names written in, as for an active
  # field. In a plain function of this file the code check of R reads "super"
  # as a free variable.
  initialize <- function(...) NULL
  if (is.null(released)) {
    body(initialize) <- bquote({
      .warn_deprecated(paste0(.(old), "$new()"), paste0(.(use), "()"))
      # A class without initialize takes no arguments, as R6 has it
      if (is.function(super$initialize)) {
        super$initialize(...)
      } else if (...length() > 0L) {
        stop("Called new() with arguments, but there is no initialize method.", call. = FALSE)
      }
    })
  } else {
    body(initialize) <- bquote({
      .warn_deprecated(paste0(.(old), "$new()"), paste0(.(use), "()"))
      arguments <- .(released)(..., .named = ...names())
      if (length(arguments) == 3L) {
        super$initialize(arguments[[1L]], arguments[[2L]], arguments[[3L]])
      } else {
        super$initialize(arguments[[1L]], arguments[[2L]])
      }
    })
  }
  R6::R6Class(
    classname = NULL,
    inherit = generator,
    public = list(initialize = initialize),
    parent_env = environment()
  )
}


# The class vector of an object with each old class name after its new name.
.with_old_class_names <- function(classes) {
  old <- unname(.OLD_CLASS_NAMES[classes])
  both <- as.vector(rbind(classes, old))
  both[!is.na(both)]
}


# An exported list of the versions before whose entries are strings now (class
# "trex_old_constants", see clustering.R). The use of an entry warns and gives the
# string, and so does printing the list. This is the entry, with the warning.
.old_constant <- function(x, name) {
  value <- unclass(x)[[name]]
  if (!is.null(value)) {
    .warn_deprecated(paste0(attr(x, "trex_object", exact = TRUE), "$", name), paste0("\"", value, "\""))
  }
  value
}

#' @export
#' @noRd
`$.trex_old_constants` <- function(x, name) {
  .old_constant(x, name)
}

#' @export
#' @noRd
`[[.trex_old_constants` <- function(x, i, ...) {
  .old_constant(x, i)
}

#' @export
#' @noRd
print.trex_old_constants <- function(x, ...) {
  .warn_deprecated(attr(x, "trex_object", exact = TRUE), attr(x, "trex_use", exact = TRUE))
  print(unlist(unclass(x)))
  invisible(x)
}


# -----------------------------------------------------------------------------
# Arguments: an old name warns, an argument that is gone stops
# -----------------------------------------------------------------------------

# The text of the error for a name that is gone.
.gone_text <- function(old, use) {
  paste0(old, " is gone. Use ", use, ".")
}

# Give the named arguments of a call their new names. An old name warns, and an
# old name beside its new name is an error.
.rename_arguments <- function(owner, given, renamed) {
  for (old in intersect(names(given), names(renamed))) {
    new <- renamed[[old]]
    if (new %in% names(given)) {
      stop(owner, "() got the argument '", new, "' and its old name '", old, "'.", call. = FALSE)
    }
    .warn_deprecated(paste0("The argument ", old), new)
    names(given)[names(given) == old] <- new
  }
  given
}

# The arguments that the constructor $new() of a selector takes in ... for one release: an old name warns
# and hands its value on, a control that is gone stops with what to use, and so does an argument without a
# name in its place. supplied are the names of the call, to refuse an old name beside its new one. The
# names come from the table .CONSTRUCTOR_ARGUMENTS.
.constructor_arguments <- function(owner, dots, supplied) {
  if (length(dots) == 0L) {
    return(list())
  }
  entry <- .CONSTRUCTOR_ARGUMENTS[[owner]]
  renamed <- if (is.null(entry$renamed)) character() else entry$renamed
  gone <- if (is.null(entry$gone)) character() else entry$gone
  given <- names(dots)
  if (is.null(given)) {
    given <- rep("", length(dots))
  }
  if (any(given == "")) {
    hint <- if (length(gone)) paste0(" The control that stood there is gone. Use ", gone[[1L]], ".") else ""
    stop(owner, "$new() got an argument without a name after its last argument.", hint, call. = FALSE)
  }
  for (old in intersect(given, names(gone))) {
    stop(.gone_text(paste0("The argument ", old, " of ", owner, "$new()"), gone[[old]]), call. = FALSE)
  }
  unknown <- setdiff(given, names(renamed))
  if (length(unknown)) {
    stop(owner, "$new() got an unused argument: ", unknown[1L], call. = FALSE)
  }
  out <- list()
  for (old in given) {
    new <- renamed[[old]]
    if (new %in% supplied) {
      stop(owner, "$new() got the argument '", new, "' and its old name '", old, "'.", call. = FALSE)
    }
    .warn_deprecated(paste0("The argument ", old), new)
    out[new] <- list(dots[[old]])
  }
  out
}

# Stop when a call names an argument that is gone, with what to use.
.refuse_arguments <- function(owner, given, gone) {
  for (old in intersect(names(given), names(gone))) {
    stop(.gone_text(paste0("The argument ", old, " of ", owner, "()"), gone[[old]]), call. = FALSE)
  }
  invisible(NULL)
}

# A function that takes the old argument names of fn as well: it has the
# arguments of fn and "...", renames or refuses the old names and calls fn.
# An argument that fn does not know is refused by fn itself.
.with_old_arguments <- function(owner, fn, renamed = NULL, gone = NULL) {
  force(owner)
  force(fn)
  force(renamed)
  force(gone)
  wrapper <- function() {
    # The names as they were written: match.call() would complete an old name that is the start of
    # its new name, such as solver of solver_type, before it can warn
    call <- sys.call()
    if (any(vapply(as.list(call)[-1L], identical, logical(1), quote(...)))) {
      call <- match.call(expand.dots = TRUE)
    }
    arguments <- as.list(call)[-1L]
    # A gone argument of NULL, the default of 2.0.3 for the base control of the power rules, means nothing
    for (old in intersect(names(arguments), names(gone))) {
      if (is.null(eval(arguments[[old]], parent.frame()))) arguments[[old]] <- NULL
    }
    .refuse_arguments(owner, arguments, gone)
    arguments <- .rename_arguments(owner, arguments, renamed)
    eval(as.call(c(list(as.name(owner)), arguments)), .named_scope(owner, fn, parent.frame()))
  }
  formals(wrapper) <- formals(fn)
  if (!"..." %in% names(formals(wrapper))) {
    formals(wrapper) <- c(formals(wrapper), alist(... = ))
  }
  wrapper
}


# -----------------------------------------------------------------------------
# The calls of 2.0.3 that took the target, the seed and the output as arguments
# -----------------------------------------------------------------------------

# The first argument that is not NULL, or NULL. The arguments are evaluated in their order when the
# first that is not NULL is searched, so a default control is built only when it is used.
.first_given <- function(...) {
  for (k in seq_len(...length())) {
    value <- ...elt(k)
    if (!is.null(value)) return(value)
  }
  NULL
}

# A copy of a control with the values of a call of 2.0.3 written into it. A NULL value keeps the field. A
# list in the place of a value is a control of today in a call of 2.0.3, which stops with the order of 2.0.3.
.with_run_fields <- function(owner, control, ...) {
  values <- list(...)
  for (name in names(values)) {
    if (is.list(values[[name]])) {
      stop(owner, "$new() got a list in the place of ", name, ", in the order ", .released_order(owner),
           ". Pass the control by name, or build the selector with ", .OLD_CLASSES[[owner]][["use"]], "().",
           call. = FALSE)
    }
    if (!is.null(values[[name]])) control[[name]] <- values[[name]]
  }
  control
}

# The arguments of $new() of 2.0.3 that the formals do not name: the control of today under its name,
# a control that is gone stops with what to use, any other argument stops.
.released_dots <- function(owner, dots, control_name) {
  if (length(dots) == 0L) {
    return(NULL)
  }
  gone <- .CONSTRUCTOR_ARGUMENTS[[owner]]$gone
  given <- names(dots)
  if (is.null(given) || any(given == "")) {
    stop(owner, "$new() got an argument without a name after its last argument.", call. = FALSE)
  }
  for (old in intersect(given, names(gone))) {
    stop(.gone_text(paste0("The argument ", old, " of ", owner, "$new()"), gone[[old]]), call. = FALSE)
  }
  unknown <- setdiff(given, control_name)
  if (length(unknown)) {
    stop(owner, "$new() got an unused argument: ", unknown[1L], call. = FALSE)
  }
  dots[[control_name]]
}

# The control of a call of $new() of 2.0.3: the argument of 2.0.3 named old, which warns when the
# caller wrote its name and the name of today differs, the argument of today in dots, or else the
# default control. named are the names that the caller wrote.
.released_control <- function(owner, old, value, dots, new, default, named = NULL) {
  from_dots <- .released_dots(owner, dots, new)
  if (!is.null(value) && !is.null(from_dots)) {
    stop(owner, "$new() got the argument '", new, "' and its old name '", old, "'.", call. = FALSE)
  }
  if (!is.null(value) && old != new && old %in% named) {
    .warn_deprecated(paste0("The argument ", old), new)
  }
  .first_given(value, from_dots, default())
}

# A base control of 2.0.3, which is gone. NULL, its default in some calls of 2.0.3, passes in silence,
# a control stops with what to use, and any other value stops with the order of 2.0.3. owner names the
# call, such as "TRexDASelector$new()", and order is the call of 2.0.3 with its arguments in their order.
.gone_unless_null <- function(owner, name, value, use, order) {
  if (is.null(value)) {
    return(invisible(NULL))
  }
  if (!is.list(value)) {
    got <- if (is.atomic(value) && length(value) == 1L) format(value) else paste("an object of class", class(value)[1L])
    stop(owner, " got ", got, " in the place of ", name, ", the base control of 2.0.3, in the order ", order,
         ". Pass NULL there, or pass the arguments by name.", call. = FALSE)
  }
  stop(.gone_text(paste0("The argument ", name, " of ", owner), use), call. = FALSE)
}

# The call of $new() of 2.0.3 with the arguments of its function in .RELEASED_CONSTRUCTORS.
.released_order <- function(owner) {
  arguments <- setdiff(names(formals(.RELEASED_CONSTRUCTORS[[owner]])), c("...", ".named"))
  paste0(owner, "$new(", paste(arguments, collapse = ", "), ")")
}

# $new() of the old class names takes the arguments of 2.0.3 for one release, list(<old class> =
# function(<arguments of 2.0.3>)). Each function gives the data and a copy of the control with the
# target, the seed and the output of the call. The deprecated generator warns once for the call.
.RELEASED_CONSTRUCTORS <- list(
  TRexSelector = function(X, y, tFDR = NULL, seed = NULL, verbose = NULL, control = NULL, ..., .named = NULL) {
    control <- .released_control("TRexSelector", "control", control, list(...), "trex_control", trex_control,
                                 .named)
    list(X, y, .with_run_fields("TRexSelector", control, tFDR = tFDR, seed = seed, verbose = verbose))
  },
  TRexDASelector = function(X, y, tFDR = NULL, seed = NULL, verbose = NULL, da_control = NULL, control = NULL, ...,
                            .named = NULL) {
    .gone_base_control("TRexDASelector", control)
    da_control <- .released_control("TRexDASelector", "da_control", da_control, list(...), "da_control",
                                    trex_da_control, .named)
    list(X, y, .with_run_fields("TRexDASelector", da_control, tFDR = tFDR, seed = seed, verbose = verbose))
  },
  TRexGVSSelector = function(X, y, tFDR = NULL, seed = NULL, verbose = NULL, gvs_control = NULL, control = NULL,
                             ..., .named = NULL) {
    .gone_base_control("TRexGVSSelector", control)
    gvs_control <- .released_control("TRexGVSSelector", "gvs_control", gvs_control, list(...), "gvs_control",
                                     trex_gvs_control, .named)
    list(X, y, .with_run_fields("TRexGVSSelector", gvs_control, tFDR = tFDR, seed = seed, verbose = verbose))
  },
  TRexScreeningSelector = function(X, y, seed = NULL, verbose = NULL, screen_control = NULL, control = NULL, ...,
                                   .named = NULL) {
    .gone_base_control("TRexScreeningSelector", control)
    screening_control <- .released_control("TRexScreeningSelector", "screen_control", screen_control, list(...),
                                           "screening_control", trex_screening_control, .named)
    list(X, y, .with_run_fields("TRexScreeningSelector", screening_control, seed = seed, verbose = verbose))
  },
  TRexBiobankScreeningSelector = function(X, Y, tFDR = NULL, seed = NULL, verbose = NULL, biobank_control = NULL,
                                          screen_control = NULL, control = NULL, ..., .named = NULL) {
    .gone_unless_null("TRexBiobankScreeningSelector$new()", "screen_control", screen_control, .BIOBANK_SETTINGS,
                      .released_order("TRexBiobankScreeningSelector"))
    .gone_base_control("TRexBiobankScreeningSelector", control)
    biobank_control <- .released_control("TRexBiobankScreeningSelector", "biobank_control", biobank_control,
                                         list(...), "biobank_screening_control", trex_biobank_screening_control,
                                         .named)
    list(X, Y, .with_run_fields("TRexBiobankScreeningSelector", biobank_control, tFDR = tFDR, seed = seed,
                                verbose = verbose))
  },
  TRexSPCASelector = function(X, M = NULL, tFDR = NULL, control = NULL, seed = NULL, verbose = NULL, ...,
                              .named = NULL) {
    control <- .released_control("TRexSPCASelector", "control", control, list(...), "spca_control",
                                 trex_spca_control, .named)
    list(X, .with_run_fields("TRexSPCASelector", control, M = M, tFDR = tFDR, seed = seed, verbose = verbose))
  },
  TRexTikhonovSelector = function(X, y, tFDR = NULL, seed = NULL, verbose = NULL, tik_control = NULL, control = NULL,
                                  ..., .named = NULL) {
    .gone_base_control("TRexTikhonovSelector", control)
    tikhonov_control <- .released_control("TRexTikhonovSelector", "tik_control", tik_control, list(...),
                                          "tikhonov_control", function() {
                                            .owns_texts("TRexTikhonovSelector")
                                            .tikhonov_control_required()
                                          }, .named)
    list(X, y, .with_run_fields("TRexTikhonovSelector", tikhonov_control, tFDR = tFDR, seed = seed, verbose = verbose))
  }
)

# The base control of $new() of 2.0.3 for a derived selector, with the text of .CONSTRUCTOR_ARGUMENTS.
.gone_base_control <- function(owner, control) {
  .gone_unless_null(paste0(owner, "$new()"), "control", control, .CONSTRUCTOR_ARGUMENTS[[owner]]$gone[["control"]],
                    .released_order(owner))
}

# Old function names whose arguments of 2.0.3 differ from those of the new name, list(<old> = function):
# the function takes the arguments of 2.0.3 in their order, warns and calls the new name.
.RELEASED_FUNCTIONS <- list(
  trex_biobank_control = function(lower_bound_FDR = 0.05, upper_bound_FDR = 0.15, target_FDR_trex = 0.1, ...) {
    .warn_deprecated("trex_biobank_control()", "trex_biobank_screening_control()")
    trex_biobank_screening_control(tFDR = target_FDR_trex, lower_bound_FDR = lower_bound_FDR,
                                   upper_bound_FDR = upper_bound_FDR, ...)
  },
  # The order and the names of 2.0.3; an argument given goes to its new name, so a new name in ... never meets a
  # default of the old form
  trex_screen_control = function(use_bootstrap_CI, R_boot, ci_grid_step, trex_method, cor_coef, rho_thr_DA,
                                 n_blocks, ...) {
    .warn_deprecated("trex_screen_control()", "trex_screening_control()")
    args <- list(...)
    if (!missing(use_bootstrap_CI)) args$use_bootstrap_ci <- use_bootstrap_CI
    if (!missing(R_boot)) args$R_boot <- R_boot
    if (!missing(ci_grid_step)) args$ci_grid_step <- ci_grid_step
    if (!missing(trex_method)) args$screening_method <- trex_method
    if (!missing(cor_coef)) args$corr_coef <- cor_coef
    if (!missing(rho_thr_DA)) args$rho_thresh_da <- rho_thr_DA
    if (!missing(n_blocks)) args$n_blocks <- n_blocks
    do.call(trex_screening_control, args)
  }
)

# A call of a power rule in the order of 2.0.3: a number behind the data, the target of 2.0.3, or the
# old name tik_control. Such a call runs through the function of that shape (.run_released_call).
.released_power_rule_call <- function(control, dots) {
  is.numeric(control) || "tik_control" %in% names(dots)
}

# The two controls of a power rule of today. An argument of 2.0.3 by name beside them (tFDR, seed,
# verbose, grid, knee_tolerance) warns once and goes into a copy of its control, with the run fields
# of 2.0.3 that .with_released_rule_fields() keeps. maker names the control function of the rule.
.power_rule_controls <- function(owner, name, maker, control, rule_control, dots) {
  .check_control_argument(name, control, maker)
  if (is.null(control)) control <- match.fun(maker)()
  if (is.null(rule_control)) rule_control <- trex_lambda2_power_rule_control()
  if (!is.list(rule_control) || !all(c("grid", "knee_tolerance") %in% names(rule_control))) {
    .stop_text("rule_control must be a list from trex_lambda2_power_rule_control() or NULL. Got: ",
               .what_is(rule_control))
  }
  if (length(dots) == 0L) {
    return(list(control = control, rule_control = rule_control))
  }
  given <- names(dots)
  if (is.null(given) || any(given == "")) {
    stop(owner, "() got an argument without a name after its last argument.", call. = FALSE)
  }
  rule_fields <- c("grid", "knee_tolerance")
  unknown <- setdiff(given, c("tFDR", "seed", "verbose", rule_fields))
  if (length(unknown)) {
    stop(owner, "() got an unused argument: ", unknown[1L], call. = FALSE)
  }
  for (field in given) {
    .warn_deprecated(paste0("The argument ", field),
                     paste0(if (field %in% rule_fields) "rule_control" else name, "$", field))
  }
  list(control = .with_released_rule_fields(control, dots[["tFDR"]], dots[["seed"]], dots[["verbose"]]),
       rule_control = trex_lambda2_power_rule_control(
         grid = .first_given(dots[["grid"]], rule_control$grid),
         knee_tolerance = .first_given(dots[["knee_tolerance"]], rule_control$knee_tolerance)
       ))
}

# The run fields of a power rule called with arguments of 2.0.3: what the call gives, else the seed 0 of
# 2.0.3 for a control at its default seed -1, and the quiet run of 2.0.3. A seed that the control sets
# stays.
.with_released_rule_fields <- function(control, tFDR, seed, verbose) {
  if (!is.null(tFDR)) control$tFDR <- tFDR
  if (!is.null(seed)) {
    control$seed <- seed
  } else if (isTRUE(control$seed == -1)) {
    control$seed <- 0
  }
  control$verbose <- if (is.null(verbose)) FALSE else verbose
  .check_run_fields(control$tFDR, control$seed, control$verbose)
  control
}

# Runs a call in the shape of 2.0.3 through the function of that shape, which warns once with the
# entry of .OLD_CALL_SHAPES and calls the shape of today.
.run_released_call <- function(owner, released, call, envir) {
  shape <- .OLD_CALL_SHAPES[[owner]]
  .warn_deprecated(shape[["old"]], shape[["new"]])
  call[[1L]] <- released
  eval(call, envir)
}


# -----------------------------------------------------------------------------
# Installation
# -----------------------------------------------------------------------------

# Put every old name of the tables in place in envir, the namespace of the
# package when it is built. The tables are arguments, so a test can pass its own.
.install_old_names <- function(envir,
                               functions = .OLD_FUNCTIONS,
                               classes = .OLD_CLASSES,
                               fields = .OLD_FIELDS,
                               arguments = .OLD_ARGUMENTS,
                               gone = .GONE_ARGUMENTS) {
  for (owner in union(names(arguments), names(gone))) {
    fn <- get(owner, envir = envir, mode = "function")
    assign(owner, .with_old_arguments(owner, fn, arguments[[owner]], gone[[owner]]), envir = envir)
  }
  for (old in names(functions)) {
    shim <- .RELEASED_FUNCTIONS[[old]]
    assign(old, if (is.null(shim)) .deprecated_function(old, functions[[old]], envir) else shim, envir = envir)
  }
  for (generator_name in names(fields)) {
    generator <- get(generator_name, envir = envir)
    for (old in names(fields[[generator_name]])) {
      generator$set("active", old,
                    .deprecated_active(generator$classname, old, fields[[generator_name]][[old]]),
                    overwrite = TRUE)
    }
  }
  for (old in names(classes)) {
    entry <- classes[[old]]
    assign(old, .deprecated_class(old, get(entry[["class"]], envir = envir), entry[["use"]],
                                  .RELEASED_CONSTRUCTORS[[old]]), envir = envir)
  }
  invisible(NULL)
}

# The tables as one list, for the migration data and its test.
.old_names <- function() {
  list(functions = .OLD_FUNCTIONS, classes = .OLD_CLASSES, class_names = .OLD_CLASS_NAMES,
       methods = .OLD_METHODS, fields = .OLD_FIELDS, arguments = .OLD_ARGUMENTS,
       method_arguments = .OLD_METHOD_ARGUMENTS,
       gone_arguments = .GONE_ARGUMENTS, values = .OLD_VALUES, objects = .OLD_OBJECTS,
       elements = .OLD_ELEMENTS, constructor_arguments = .CONSTRUCTOR_ARGUMENTS,
       call_shapes = .OLD_CALL_SHAPES)
}
