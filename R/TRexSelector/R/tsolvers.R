# =============================================================================
# tsolvers.R - T-Solver R6 class definitions
# =============================================================================


#' @importFrom Rcpp evalCpp
#' @import R6
NULL

# ==============================================================================
# TSolverBase
# ==============================================================================

#' T-Solver Options
#'
#' @description
#' Every T-solver input except the data \code{X}, \code{D} and \code{y},
#' as one list (the C++ \code{TSolverOptions}). Pass it to the function of a
#' solver, such as \code{tsolver_lars(X, D, y, options = ...)}. Each solver reads the fields it
#' needs and ignores the rest; the defaults are the solver-level defaults.
#'
#' @param normalize Logical; scale each column of X and D to unit L2 norm (or
#'   unit SD, see \code{scaling_mode}). \code{FALSE} when the caller
#'   pre-scaled (see the in-place note below). Default \code{TRUE}.
#' @param intercept Logical; center X, D and y (an intercept is fitted).
#'   \code{FALSE} when the caller pre-centered. Default \code{TRUE}.
#' @param precentered Logical; the caller centered X, D and y
#'   (\code{intercept = FALSE} on centered data, as in the T-Rex
#'   selectors). The centered columns span at most n - 1 dimensions, so the
#'   solver counts the intercept as with \code{intercept = TRUE}: the active
#'   set is capped at n - 1 and the degrees of freedom and Cp include the
#'   intercept. The data are not touched. Redundant when \code{intercept}
#'   is \code{TRUE}. Default \code{FALSE}.
#'
#' @section In-place preprocessing (the writer/reader contract):
#' The T-solvers work on the caller's matrices without copying, in R as in
#' C++ and Python. With \code{normalize = TRUE} or \code{intercept = TRUE} a
#' solver is a \emph{writer}: it centers / scales the columns of X and D in
#' place (visible on the caller's matrix or memory-mapped file), keeps the
#' statistics itself, and holds a claim on both until \code{$restore()} or
#' garbage collection, both of which write X and D back; a second writer
#' (T-solver or T-Rex selector) on a claimed matrix is an error, because a
#' second in-place transformation moves the data by rounding. With
#' \code{normalize = FALSE} and \code{intercept = FALSE} a solver is a
#' \emph{reader} that runs as constructed and never writes; a pipeline with
#' several solvers on one matrix pre-scales once in front ([MLLpNormScaler])
#' and constructs readers. y is never written. \code{TSolverENETAug} and
#' \code{TSolverIENETAug} standardize copies of their own instead and never
#' write X or D. See [TSolverBase].
#' @param scaling_mode \code{"L2"} (default) or \code{"ZSCORE"}, in any case, the
#'   column scaling applied when \code{normalize} is \code{TRUE}.
#' @param verbose Logical; print status and diagnostics. Default \code{FALSE}.
#' @param tol Numerical tolerance of the solver's internal comparisons, positive
#'   and finite. Default: machine epsilon. A selector sets its own tolerance on the
#'   solvers it runs, \code{tol} of \code{\link{trex_control}} (1e-6 by
#'   default).
#' @param tie_seed Seed of the solver's tie-break engine. Default 0: a fixed
#'   seed, so a solver run is reproducible also where exact ties occur; a
#'   negative value seeds from the system entropy source (nondeterministic).
#' @param n_threads Thread budget of the solver's own passes over the design
#'   (the correlation refreshes, the step-length search, the standardization).
#'   Default 1 (serial); a whole number of at least 1. A pass splits only
#'   above about a million entries of the design, and never inside a parallel
#'   region of the caller. The T-Rex selectors set it from
#'   \code{trex_control(max_inner_threads = )}. The budget is no part of a
#'   saved state: \code{$load()} leaves the budget of the solver as it is.
#' @param exch_tie_alpha Exchangeable-tie band width of the greedy solvers
#'   (TOMP, TOOLS, TGP, TACGP, TMP, TNCGMP and TAFS), in units of the pairwise
#'   ranking-noise sd; 0 (default) turns it off. The path solvers and the stepwise and stagewise solvers ignore
#'   it.
#' @param exch_tie_floor Minimum absolute correlation for exchangeable-tie
#'   candidates, in [0, 1). Default 0.5.
#' @param lambda2 L2 (ridge / group-ridge / Tikhonov) penalty weight, >= 0.
#'   Read by TENET, TENETAug, TIENET, TIENETAug and TIKNET. Default 0.1, as
#'   inside the selectors.
#'   With 0 there is no quadratic penalty and the elastic nets reduce to
#'   their lasso.
#' @param rho_afs TAFS shrinkage step in (0, 1]. Default 0.3, as inside the
#'   selectors; 1 is forward stepwise.
#' @param ncgmp_variant The variant of the NCGMP solver, \code{"LINE_SEARCH"}
#'   (default) or \code{"FULLY_CORRECTIVE"}, in any case.
#' @param tenet_aug_use_lars Logical; TENETAug and TIENETAug run the
#'   augmented system with a pure-LARS inner path that never drops variables
#'   (default \code{FALSE}: LASSO inner path). The pure-LARS path takes the
#'   same standardized copies, but it stays outside the equivalence of the
#'   augmented solvers with TENET and TIENET.
#' @param tikhonov_validated Logical; TIKNET. \code{TRUE} says that the
#'   Tikhonov matrix was checked by the caller (finite entries, symmetric, positive
#'   semi-definite), and the solver skips its own check. For a caller that builds many
#'   solvers on one matrix, as the T-Rex selector does. Default \code{FALSE}.
#'
#' @return A named list suitable for the \code{options} argument of every
#'   T-solver constructor.
#'
#' @examples
#' tsolver_options()
#' tsolver_options(lambda2 = 0.5, normalize = FALSE)
#'
#' @family T-solvers
#' @export
tsolver_options <- function(normalize = TRUE,
                            intercept = TRUE,
                            precentered = FALSE,
                            scaling_mode = "L2",
                            verbose = FALSE,
                            tol = .Machine$double.eps,
                            tie_seed = 0,
                            n_threads = 1,
                            exch_tie_alpha = 0,
                            exch_tie_floor = 0.5,
                            lambda2 = 0.1,
                            rho_afs = 0.3,
                            ncgmp_variant = "LINE_SEARCH",
                            tenet_aug_use_lars = FALSE,
                            tikhonov_validated = FALSE) {
  .owns_texts("tsolver_options")
  # the glue would read TRUE as 1 at a number
  .no_flags_at_numbers()
  scaling_mode <- .match_enum(scaling_mode, c("L2", "ZSCORE"), "scaling_mode")
  ncgmp_variant <- .match_enum(ncgmp_variant, c("LINE_SEARCH", "FULLY_CORRECTIVE"), "ncgmp_variant")
  list(
    normalize          = as.logical(normalize),
    intercept          = as.logical(intercept),
    precentered        = as.logical(precentered),
    scaling_mode       = scaling_mode,
    verbose            = as.logical(verbose),
    tol                = as.numeric(tol),
    tie_seed           = as.numeric(tie_seed),
    n_threads          = .whole_number(n_threads, "n_threads"),
    exch_tie_alpha     = as.numeric(exch_tie_alpha),
    exch_tie_floor     = as.numeric(exch_tie_floor),
    lambda2            = as.numeric(lambda2),
    rho_afs            = as.numeric(rho_afs),
    ncgmp_variant      = ncgmp_variant,
    tenet_aug_use_lars = as.logical(tenet_aug_use_lars),
    tikhonov_validated = as.logical(tikhonov_validated)
  )
}


#' Base T-Solver Class
#'
#' @description
#' Abstract base class of the T-solver R6 classes. It provides the common solver
#' API, backed by a C++ \code{TSolverBase} instance. A function such as
#' \code{\link{tsolver_lars}()} or \code{\link{tsolver_lasso}()} constructs a solver.
#'
#' @section In-place preprocessing (the writer/reader contract):
#' The solver works on the caller's memory without copying: the R matrices
#' \code{X} and \code{D} (double storage; an integer matrix is coerced first,
#' which is a copy) or the memory-mapped file behind an \code{mmap_matrix},
#' which either of the two may be.
#' With \code{normalize = TRUE} or \code{intercept = TRUE} in
#' \code{\link{tsolver_options}} the solver is a \emph{writer}: it centers /
#' scales the columns of \code{X} and \code{D} in place (the change is
#' visible on the caller's matrix), keeps the statistics itself, and holds a
#' claim on both until \code{$restore()} or garbage collection, both of which
#' write \code{X} and \code{D} back (\code{$restore()} is idempotent and the
#' fitted path stays available, while \code{$execute_step()} stops until
#' \code{$reconnect()} binds matrices in the standardized state of the
#' solver); constructing a second writer (T-solver, T-Rex selector or
#' PCA) on a claimed matrix is an error, because a second in-place
#' transformation moves the data by rounding. A scaler that transforms a
#' claimed matrix in place stops as well. With both
#' \code{FALSE} the solver is a \emph{reader}: it runs as constructed and
#' never writes, so it accepts an \code{mmap_matrix} open in
#' \code{"READ_ONLY"} mode for \code{X} and for \code{D}, which a writer
#' refuses. A pipeline with several solvers on one matrix pre-scales
#' once in front ([MLLpNormScaler]) and constructs readers. \code{$load()}
#' expects \code{X} and \code{D} in the state they were saved in: load into
#' a reader on pre-scaled data, or into a writer constructed with the same
#' options on the same data (it keeps the duty to write back). A writer on
#' other data or with other options is refused. \code{$reconnect()} binds the
#' solver to other matrices of the same sizes, and a writer that holds \code{X}
#' and \code{D} preprocessed rebinds only to its own. \code{y} is never written
#' (the solver centers an internal copy). \code{TSolverENETAug} and
#' \code{TSolverIENETAug} standardize copies of their own instead and never
#' write \code{X} or \code{D}. They accept an \code{mmap_matrix} open in
#' \code{"READ_ONLY"} mode with \code{normalize} and \code{intercept}
#' \code{FALSE}.
#'
#' @field X Numeric matrix of predictors in memory, or an \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @field D Numeric matrix of dummies in memory, or an \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @field y Numeric response vector.
#' @field ptr External pointer to the underlying C++ \code{TSolverBase} object.
#' @examples
#' # TSolverBase is abstract, and a function such as tsolver_lars() constructs a solver:
#' # solver <- tsolver_lars(X, D, y)
#' @name TSolverBase
#' @keywords internal
.TSolverBase <- R6::R6Class(
  "TSolverBase",
  public = list(
    X   = NULL,
    D   = NULL,
    y   = NULL,
    ptr = NULL,

    #' @description
    #' Validate and store data fields. Called by every subclass \code{initialize}.
    #' Not intended for direct instantiation. The stored \code{X} and \code{D}
    #' are the matrices or memory-mapped files the C++ solver binds (no copy
    #' for double storage). For one release the object carries the old class
    #' names as well, such as \code{TLARS_Solver} and \code{TSolver_Base}.
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param y Numeric response vector. A logical one counts as 0 and 1.
    initialize = function(X, D, y) {
      .owns_texts("T-solver")
      X <- .tsolver_design(X, "X")
      D <- .tsolver_design(D, "D")
      # a logical response counts as 0 and 1, as in the selectors
      if (!is.numeric(y) && !is.logical(y)) {
        .stop_text("y must be a numeric or logical vector. Got: ", .what_is(y))
      }
      self$X <- X
      self$D <- D
      self$y <- .as_double_vector(as.vector(y))
      class(self) <- .with_old_class_names(class(self))
    },

    #' @description Execute solver step.
    #' @param T_stop Count of active dummies at which the solver stops, 0 or
    #'   more. \code{0} (default) computes the full path. A negative value is
    #'   deprecated: for one release it computes the full path with a warning.
    #' @param early_stop Logical; stop early when enough dummies are active.
    #' @return Invisibly returns \code{self} for method chaining.
    execute_step = function(T_stop = 0, early_stop = TRUE) {
      .owns_texts(paste0(self$solver_type_to_string(), ": execute_step()"))
      # the glue would read TRUE as 1
      .no_flags(T_stop = T_stop)
      # a negative whole number keeps its deprecated meaning, and a fraction goes to the check of the glue
      if (is.numeric(T_stop) && length(T_stop) == 1L && !is.na(T_stop) && T_stop < 0 && T_stop == floor(T_stop)) {
        .warn_deprecated("A negative T_stop", "T_stop = 0 for the full path")
        T_stop <- 0
      }
      tsolver_execute_step(self$ptr, T_stop, early_stop)
      invisible(self)
    },

    #' @description Get the number of steps executed so far.
    #' @return Integer number of completed steps.
    get_num_steps = function() {
      tsolver_get_num_steps(self$ptr)
    },

    #' @description Heap bytes the solver holds: its copy of \code{y}, the
    #'   residual, correlations, Cholesky factor, coefficient path,
    #'   diagnostics and reserved capacity (the C++ \code{memoryBytes()}).
    #'   \code{X} and \code{D} are borrowed and not counted, nor are the
    #'   temporaries inside a step, so the peak of a step is higher.
    #' @return Numeric (double) byte count.
    get_memory_bytes = function() {
      tsolver_get_memory_bytes(self$ptr)
    },

    #' @description Get the action path (variable additions and removals per
    #'   step). The C++ solver already records the R \code{lars} convention:
    #'   1-based signed codes, \code{+j} for the addition and \code{-j} for the
    #'   removal of variable \code{j} (dummies continue after the predictors).
    #' @param r_index Logical; if \code{TRUE} (default) the 1-based signed
    #'   codes are returned as recorded. If \code{FALSE} the 0-based indices
    #'   of the variables acted on are returned (\code{abs(a) - 1}); the sign
    #'   is dropped there because a 0-based signed code cannot distinguish
    #'   the addition from the removal of the first variable.
    #' @return A list of integer vectors, one per step.
    get_actions = function(r_index = TRUE) {
      acts <- tsolver_get_actions(self$ptr)
      if (r_index) {
        acts
      } else {
        lapply(acts, function(a) abs(a) - 1L)
      }
    },

    #' @description Get coefficient vector at a given step.
    #' @param step Integer step index; \code{-1} returns the current/final step.
    #' @return Numeric vector of the p + L coefficients, the predictors first and then the dummies, as
    #'   the column of \code{$get_beta_path()} at the step.
    get_beta = function(step = -1) {
      .owns_texts(paste0(self$solver_type_to_string(), ": get_beta()"))
      tsolver_get_beta(self$ptr, .whole_number(step, "step"))
    },

    #' @description Mallows' Cp along the solution path, RSS / sigma^2 - n +
    #'   2 df, \code{NaN} at a step with df >= n. Without
    #'   \code{sigma_hat_sq} the solver estimates the noise variance as
    #'   RSS / (n - df) at the last step with n - df > 0 and RSS > 0, and
    #'   every entry is \code{NaN} when no step has n - df > 0 and RSS > 0.
    #'   Every solver takes this rule.
    #' @param sigma_hat_sq Positive numeric, the noise variance, or \code{NULL}
    #'   (default) for the estimate of the solver.
    #' @return Numeric vector of Cp scores: the all-zero start first, then one
    #'   per step (\code{get_num_steps() + 1} values), as the C++ library, the
    #'   Python package and the R package lars return them.
    get_cp = function(sigma_hat_sq = NULL) {
      .owns_texts(paste0(self$solver_type_to_string(), ": get_cp()"))
      .no_flags(sigma_hat_sq = sigma_hat_sq)
      if (is.null(sigma_hat_sq)) {
        return(tsolver_get_cp(self$ptr))
      }
      tsolver_get_cp_with_sigma(self$ptr, as.numeric(sigma_hat_sq))
    },

    #' @description Deprecated. Use \code{get_cp(sigma_hat_sq)}.
    #' @param sigma_hat_sq Positive numeric, the noise variance.
    #' @return The value of \code{get_cp(sigma_hat_sq)}.
    get_cp_with_sigma = function(sigma_hat_sq) {
      .warn_deprecated("TSolverBase$get_cp_with_sigma()", "get_cp()")
      self$get_cp(sigma_hat_sq)
    },

    #' @description Get residual sum of squares along the solution path.
    #' @return Numeric vector of RSS values: the all-zero start first, then one
    #'   per step (\code{get_num_steps() + 1} values).
    get_rss = function() {
      tsolver_get_rss(self$ptr)
    },

    #' @description Get R-squared values along the solution path.
    #' @return Numeric vector of R-squared values: the all-zero start first,
    #'   then one per step (\code{get_num_steps() + 1} values).
    get_r2 = function() {
      tsolver_get_r2(self$ptr)
    },

    #' @description Get degrees of freedom along the solution path.
    #' @return Numeric vector of degrees of freedom: the all-zero start first,
    #'   then one per step (\code{get_num_steps() + 1} values).
    get_dof = function() {
      tsolver_get_dof(self$ptr)
    },

    #' @description Indices of the variables that are active at the current step, predictors and
    #'   dummies, in the merged index space. The dummies start at \code{get_dummy_start_index()}.
    #' @param r_index Logical; if \code{TRUE} (default) indices are 1-based
    #'   (R convention); if \code{FALSE} they are 0-based (C++ convention).
    #' @return Integer vector of active variable indices.
    get_actives = function(r_index = TRUE) {
      res <- as.integer(tsolver_get_actives(self$ptr))
      if (r_index) res <- res + 1L
      res
    },

    #' @description Indices of the variables that are inactive at the current step, predictors and
    #'   dummies, in the merged index space. The dummies start at \code{get_dummy_start_index()}.
    #' @param r_index Logical; if \code{TRUE} (default) indices are 1-based
    #'   (R convention); if \code{FALSE} they are 0-based (C++ convention).
    #' @return Integer vector of inactive variable indices.
    get_inactives = function(r_index = TRUE) {
      res <- as.integer(tsolver_get_inactives(self$ptr))
      if (r_index) res <- res + 1L
      res
    },

    #' @description Get the fitted intercept at a given step.
    #' @param step Integer step index; \code{-1} returns the current/final step.
    #' @return Scalar numeric intercept.
    get_intercept = function(step = -1) {
      .owns_texts(paste0(self$solver_type_to_string(), ": get_intercept()"))
      tsolver_get_intercept(self$ptr, .whole_number(step, "step"))
    },

    #' @description Serialize the solver state to a binary file.
    #' @param filename Character; path to the output file.
    #' @return Invisibly returns \code{self}.
    save = function(filename) {
      tsolver_save(self$ptr, filename)
      invisible(self)
    },

    #' @description Restore the solver state from a binary file created by
    #'   \code{$save()}. The loaded solver expects \code{X} and \code{D} in
    #'   the state they were saved in. Load into a reader on data in that
    #'   state, or into a writer built with the same options on the same data,
    #'   which keeps the duty to write back. A writer on other data or with
    #'   other options is refused, because it would write its matrices back
    #'   with the saved statistics. Other sizes of \code{X} and \code{D} are
    #'   refused as well, and so is a file of another solver class: a file of
    #'   this release names its class, and a file of 2.0.3 loads as before.
    #'   \code{TSolverENETAug} and \code{TSolverIENETAug} own
    #'   copies of their data, so they load a state saved on other data with
    #'   the same numbers of predictors and dummies, also with another n. They
    #'   also load a file of an earlier release. At \code{lambda2 = 0} it
    #'   continues as a file of this release. At \code{lambda2 > 0} its
    #'   coefficients keep the values of that release (\code{TSolverENETAug}
    #'   those of its system built from the raw \code{X} and \code{D},
    #'   \code{TSolverIENETAug} those on the standardized scale) and its
    #'   intercept is 0, while under \code{intercept} or \code{precentered} its
    #'   degrees of freedom count the intercept and \code{TSolverIENETAug}
    #'   bounds the active set by n - 1 + M. RSS and R-squared of these two
    #'   solvers are not stored in the file, so every file gives those of the
    #'   data rows. A file holds the state of the tie breaker as text in the
    #'   form of the C++ standard library that wrote it. libstdc++ (GCC:
    #'   Linux, and R on Windows) writes the 624 words of the state and its
    #'   position, while libc++ (Clang: macOS) and the Microsoft library
    #'   (MSVC: Python on Windows) write the 624 words alone. A file of the
    #'   other form is refused on load, so R and Python on Windows cannot
    #'   exchange a file. A damaged file is refused before its stored sizes
    #'   are allocated, with an error that names the solver and the file. A
    #'   refused or failed load changes nothing, and the solver keeps its
    #'   thread budget and tie band.
    #' @param filename Character; path to the input file.
    #' @return Invisibly returns \code{self}.
    load = function(filename) {
      tsolver_load(self$ptr, filename)
      invisible(self)
    },

    #' @description Bind the solver to other matrices \code{X} and \code{D} of
    #'   the same sizes, such as a memory-mapped copy of the data. A reader
    #'   rebinds to any such matrices. A writer that holds \code{X} and
    #'   \code{D} preprocessed rebinds only to its own, because it writes them
    #'   back through its views, and \code{$restore()} gives them back first.
    #'   A refused call changes nothing.
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @return Invisibly returns \code{self}.
    reconnect = function(X, D) {
      .owns_texts(paste0(self$solver_type_to_string(), ": reconnect()"))
      X <- .tsolver_design(X, "X")
      D <- .tsolver_design(D, "D")
      tsolver_reconnect(self$ptr, X, D)
      self$X <- X
      self$D <- D
      invisible(self)
    },

    #' @description Residual vector at the current step.
    #' @return Numeric vector of length n, the data rows. The penalty rows that
    #'   \code{TSolverENET}, \code{TSolverENETAug} and \code{TSolverIENETAug}
    #'   carry internally are left out.
    get_residuals = function() {
      tsolver_get_residuals(self$ptr)
    },

    #' @description Coefficient path: one column per step including the
    #'   all-zero start (column 1), predictors first, dummies from
    #'   \code{get_dummy_start_index()} on; the same layout as Python's
    #'   \code{get_beta_path()}.
    #' @return Numeric matrix ((p + num_dummies) x (steps + 1)).
    get_beta_path = function() {
      tsolver_get_beta_path(self$ptr)
    },

    #' @description The tag that the texts of the solver start with: the name of its enumerator
    #'   (\code{"TLARS"}), except \code{"TENETAug"}, \code{"TIENETAug"}, and
    #'   \code{"TNCGMP_LineSearch"} or \code{"TNCGMP_FullyCorrective"} by the variant of T-NCGMP.
    #' @return Character scalar.
    solver_type_to_string = function() {
      tsolver_solver_type_to_string(self$ptr)
    },

    #' @description Variables dropped during the path (1-based, predictors and
    #'   dummies alike).
    #' @return Integer vector.
    get_dropped_indices = function() {
      as.integer(tsolver_get_dropped_indices(self$ptr)) + 1L
    },

    #' @description Indices of the active predictors at the current step (1-based, dummies excluded).
    #' @return Integer vector.
    get_active_predictor_indices = function() {
      as.integer(tsolver_get_active_predictor_indices(self$ptr)) + 1L
    },

    #' @description Indices of the active dummies at the current step, 1-based in the merged index
    #'   space, so they start at \code{get_dummy_start_index()} and point at rows of
    #'   \code{get_beta_path()}.
    #' @return Integer vector.
    get_active_dummy_indices = function() {
      as.integer(tsolver_get_active_dummy_indices(self$ptr)) + 1L
    },

    #' @description Number of active variables (predictors and dummies).
    #' @return Integer.
    get_num_actives = function() {
      tsolver_get_num_actives(self$ptr)
    },

    #' @description 1-based column at which the dummies start in the merged
    #'   (predictors, dummies) index space, i.e. \code{p + 1}.
    #' @return Integer.
    get_dummy_start_index = function() {
      tsolver_get_dummy_start_index(self$ptr) + 1L
    },

    #' @description Whether the solver is connected to its data views.
    #' @return Logical.
    is_connected = function() {
      tsolver_is_connected(self$ptr)
    },

    #' @description Whether the solver holds \code{X} and \code{D} preprocessed
    #'   in place, which \code{$restore()} or garbage collection writes back.
    #'   It is \code{TRUE} for a writer before \code{$restore()} and
    #'   \code{FALSE} for a reader and after \code{$restore()}.
    #' @return Logical.
    holds_preprocessed = function() {
      tsolver_holds_preprocessed(self$ptr)
    },

    #' @description Set the numerical tolerance of the internal comparisons.
    #' @param tol Positive and finite number. Another value stops with an error, and the
    #'   tolerance stays as it was.
    #' @return Invisibly returns \code{self}.
    set_tolerance = function(tol) {
      .owns_texts(paste0(self$solver_type_to_string(), ": set_tolerance()"))
      .no_flags(tol = tol)
      tsolver_set_tolerance(self$ptr, as.numeric(tol))
      invisible(self)
    },

    #' @description Seed the tie-break engine.
    #' @param seed Whole number from 0 to 4294967295. Another value stops with an error.
    #' @return Invisibly returns \code{self}.
    set_tie_seed = function(seed) {
      .owns_texts(paste0(self$solver_type_to_string(), ": set_tie_seed()"))
      .no_flags(seed = seed)
      tsolver_set_tie_seed(self$ptr, as.numeric(seed))
      invisible(self)
    },

    #' @description Set the thread budget of the solver's own passes over the
    #'   design (\code{tsolver_options(n_threads = )}): 1 serial, at least 1.
    #' @param n_threads Whole number, at least 1. A value below 1 stops with an error, and the
    #'   budget stays as it was.
    #' @return Invisibly returns \code{self}.
    set_num_threads = function(n_threads) {
      .owns_texts(self$solver_type_to_string())
      tsolver_set_num_threads(self$ptr, .whole_number(n_threads, "n_threads"))
      invisible(self)
    },

    #' @description The resolved thread budget of the solver's own passes.
    #' @return Integer, at least 1.
    get_num_threads = function() {
      tsolver_get_num_threads(self$ptr)
    },

    #' @description Exchangeable-tie band of the greedy solvers (TOMP, TOOLS,
    #'   TGP, TACGP, TMP, TNCGMP and TAFS); \code{alpha <= 0} turns it off.
    #'   The path solvers, the elastic nets and their augmented twins among
    #'   them, and the stepwise and stagewise solvers ignore it.
    #' @param alpha Band width in units of the ranking-noise sd.
    #' @param floor Minimum |correlation| of a tie candidate (default 0.5).
    #' @return Invisibly returns \code{self}.
    set_exchangeable_tie = function(alpha, floor = 0.5) {
      .owns_texts(paste0(self$solver_type_to_string(), ": set_exchangeable_tie()"))
      .no_flags(alpha = alpha, floor = floor)
      tsolver_set_exchangeable_tie(self$ptr, as.numeric(alpha), as.numeric(floor))
      invisible(self)
    },

    #' @description Warnings recorded by the solver (dropped columns, the
    #'   already-preprocessed input, collinear rejections, ...).
    #' @return Character vector. A text names a column by its number in the merged index
    #'   space, counted from 1, as \code{$get_dropped_indices()} counts it.
    get_warnings = function() {
      vapply(tsolver_get_warnings(self$ptr), .one_based_message, character(1), USE.NAMES = FALSE)
    },

    #' @description Clear the recorded warnings.
    #' @return Invisibly returns \code{self}.
    clear_warnings = function() {
      tsolver_clear_warnings(self$ptr)
      invisible(self)
    },

    #' @description Undo the in-place centering / scaling a writer solver
    #'   applied to \code{X} and \code{D} at construction and release its
    #'   claim on them, so that another writer may take the matrices. The
    #'   solver's fitted path stays available, and \code{$execute_step()}
    #'   stops until \code{$reconnect()} binds matrices in the standardized
    #'   state of the solver. \code{y} is not modified. No-op for a reader
    #'   (\code{normalize = FALSE, intercept = FALSE}).
    #' @return Invisibly returns \code{self}.
    restore = function() {
      tsolver_restore(self$ptr)
      invisible(self)
    }
  )
)


# ==============================================================================
# LARS-family subclasses
# ==============================================================================

#' T-LARS Solver
#'
#' @description
#' Terminating least angle regression (T-LARS) solver. The solver follows the least angle regression path on
#' the design X and the dummies D and stops when \code{T_stop} dummies are in the active set. A variable that
#' entered the active set stays in it. T-LARS is the default solver of the T-Rex selector.
#' Inherits all common methods from \code{\link{TSolverBase}}.
#'
#' @references
#' B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann. Statist., vol. 32,
#'   no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
#'
#' J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
#'   high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
#'   Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_lars(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#' solver$get_actives()
#'
#' @family T-solvers
#' @name TSolverLARS
#' @aliases TLARS_Solver
#' @export TLARS_Solver
.TSolverLARS <- R6::R6Class(
  "TSolverLARS",
  inherit = .TSolverBase,
  public = list(
    #' @description Create a new \code{TSolverLARS}.
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param y Numeric response vector.
    #' @param options Solver options from \code{\link{tsolver_options}} (default:
    #'   \code{tsolver_options()}).
    initialize = function(X, D, y, options = tsolver_options()) {
      super$initialize(X, D, y)
      self$ptr <- .r_positions(tsolver_lars_create(self$X, self$D, self$y, options))
    },

    #' @description Get the regularization (lambda) path.
    #' @return Numeric vector of lambda values, one per step.
    get_lambda = function() {
      tsolver_get_lambda(self$ptr)
    },

    #' @description Kahan refresh interval of the solver (steps between exact
    #'   refreshes of the compensated sums).
    #' @return Integer.
    get_kahan_refresh_interval = function() {
      tsolver_lars_get_kahan_refresh_interval(self$ptr)
    },

    #' @description Set the Kahan refresh interval.
    #' @param interval Positive integer. Another value stops with an error, and the interval
    #'   stays as it was. An interval above 100 is taken with a warning.
    #' @return Invisibly returns \code{self}.
    set_kahan_refresh_interval = function(interval) {
      .owns_texts(paste0(self$solver_type_to_string(), ": set_kahan_refresh_interval()"))
      .no_flags(interval = interval)
      tsolver_lars_set_kahan_refresh_interval(self$ptr, interval)
      invisible(self)
    }
  )
)


#' Construct a T-LARS solver
#'
#' @description Constructs an object of the class [TSolverLARS], whose page lists its methods.
#'   The old class name \code{TLARS_Solver} stays for one release, and
#'   \code{TLARS_Solver$new()} is deprecated and warns.
#'
#' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param y Numeric response vector.
#' @param options Solver options from \code{\link{tsolver_options}} (default:
#'   \code{tsolver_options()}).
#'
#' @return An object of the class [TSolverLARS].
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_lars(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#' solver$get_actives()
#'
#' @family T-solvers
#' @export
tsolver_lars <- function(X, D, y, options = tsolver_options()) {
  .TSolverLARS$new(X = X, D = D, y = y, options = options)
}


#' T-LASSO Solver
#'
#' @description
#' Terminating LASSO (T-LASSO) solver. The solver follows the LARS-LASSO path, the exact LASSO path up to its
#' stop. A variable whose coefficient crosses zero leaves the active set and can enter again later. The actions
#' report an entry with a positive index and a removal with a negative one.
#' Inherits all common methods from \code{\link{TSolverBase}}.
#'
#' @references
#' R. Tibshirani, "Regression shrinkage and selection via the lasso," J. R. Stat. Soc. Ser. B Stat. Methodol.,
#'   vol. 58, no. 1, pp. 267–288, 1996, doi: 10.1111/j.2517-6161.1996.tb02080.x.
#'
#' B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann. Statist., vol. 32,
#'   no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
#'
#' M. R. Osborne, B. Presnell, and B. A. Turlach, "On the LASSO and its dual," J. Comput. Graph. Statist.,
#'   vol. 9, no. 2, pp. 319–337, 2000, doi: 10.1080/10618600.2000.10474883.
#'
#' J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
#'   high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
#'   Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_lasso(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @name TSolverLASSO
#' @aliases TLASSO_Solver
#' @export TLASSO_Solver
.TSolverLASSO <- R6::R6Class(
  "TSolverLASSO",
  inherit = .TSolverBase,
  public = list(
    #' @description Create a new \code{TSolverLASSO}.
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param y Numeric response vector.
    #' @param options Solver options from \code{\link{tsolver_options}} (default:
    #'   \code{tsolver_options()}).
    initialize = function(X, D, y, options = tsolver_options()) {
      super$initialize(X, D, y)
      self$ptr <- .r_positions(tsolver_tlasso_create(self$X, self$D, self$y, options))
    },

    #' @description Get the number of coefficient removals.
    #' @return Integer count of removals.
    get_num_removals = function() {
      tsolver_get_num_removals(self$ptr)
    },

    #' @description Get the cycling ratio (removals / additions).
    #' @return Scalar numeric cycling ratio, 0 before the first addition.
    get_cycling_ratio = function() {
      tsolver_get_cycling_ratio(self$ptr)
    },

    #' @description Get the regularization (lambda) path.
    #' @return Numeric vector of lambda values, one per step.
    get_lambda = function() {
      tsolver_get_lambda(self$ptr)
    },

    #' @description Kahan refresh interval of the solver (steps between exact
    #'   refreshes of the compensated sums).
    #' @return Integer.
    get_kahan_refresh_interval = function() {
      tsolver_lars_get_kahan_refresh_interval(self$ptr)
    },

    #' @description Set the Kahan refresh interval.
    #' @param interval Positive integer. Another value stops with an error, and the interval
    #'   stays as it was. An interval above 100 is taken with a warning.
    #' @return Invisibly returns \code{self}.
    set_kahan_refresh_interval = function(interval) {
      .owns_texts(paste0(self$solver_type_to_string(), ": set_kahan_refresh_interval()"))
      .no_flags(interval = interval)
      tsolver_lars_set_kahan_refresh_interval(self$ptr, interval)
      invisible(self)
    }
  )
)


#' Construct a T-LASSO solver
#'
#' @description Constructs an object of the class [TSolverLASSO], whose page lists its methods.
#'   The old class name \code{TLASSO_Solver} stays for one release, and
#'   \code{TLASSO_Solver$new()} is deprecated and warns.
#'
#' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param y Numeric response vector.
#' @param options Solver options from \code{\link{tsolver_options}} (default:
#'   \code{tsolver_options()}).
#'
#' @return An object of the class [TSolverLASSO].
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_lasso(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @export
tsolver_lasso <- function(X, D, y, options = tsolver_options()) {
  .TSolverLASSO$new(X = X, D = D, y = y, options = options)
}


#' T-Stepwise Solver
#'
#' @description
#' Terminating forward stepwise regression (T-Stepwise) solver. Each step adds the variable with the largest
#' absolute correlation with the residual and takes the full least-squares step on the active set, so the
#' residual is orthogonal to every active variable afterwards. No variable leaves the active set.
#' Inherits all common methods from \code{\link{TSolverBase}}.
#'
#' @references
#' B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann. Statist., vol. 32,
#'   no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
#'
#' J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
#'   high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
#'   Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_stepwise(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @name TSolverStepwise
#' @aliases TSTEPWISE_Solver
#' @export TSTEPWISE_Solver
.TSolverStepwise <- R6::R6Class(
  "TSolverStepwise",
  inherit = .TSolverBase,
  public = list(
    #' @description Create a new \code{TSolverStepwise}.
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param y Numeric response vector.
    #' @param options Solver options from \code{\link{tsolver_options}} (default:
    #'   \code{tsolver_options()}).
    initialize = function(X, D, y, options = tsolver_options()) {
      super$initialize(X, D, y)
      self$ptr <- .r_positions(tsolver_tstepwise_create(self$X, self$D, self$y, options))
    },

    #' @description Get the regularization (lambda) path.
    #' @return Numeric vector of lambda values, one per step.
    get_lambda = function() {
      tsolver_get_lambda(self$ptr)
    }
  )
)


#' Construct a T-Stepwise solver
#'
#' @description Constructs an object of the class [TSolverStepwise], whose page lists its methods.
#'   The old class name \code{TSTEPWISE_Solver} stays for one release, and
#'   \code{TSTEPWISE_Solver$new()} is deprecated and warns.
#'
#' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param y Numeric response vector.
#' @param options Solver options from \code{\link{tsolver_options}} (default:
#'   \code{tsolver_options()}).
#'
#' @return An object of the class [TSolverStepwise].
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_stepwise(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @export
tsolver_stepwise <- function(X, D, y, options = tsolver_options()) {
  .TSolverStepwise$new(X = X, D = D, y = y, options = options)
}


#' T-ENET Solver
#'
#' @description
#' Terminating elastic net (T-ENET) solver, computed along the native LARS-EN path. The penalty is the L1 norm
#' plus \code{lambda2} times the squared L2 norm, and \code{lambda2 = 0} gives the T-LASSO path. RSS, R-squared
#' and \code{get_residuals()} count the n data rows, the fit of the naive elastic net, and Mallows' Cp takes the
#' rule of \code{get_cp()} that every solver takes.
#' Inherits all common methods from \code{\link{TSolverBase}}.
#'
#' @references
#' H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R. Stat. Soc. Ser. B
#'   Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005, doi: 10.1111/j.1467-9868.2005.00503.x.
#'
#' B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann. Statist., vol. 32,
#'   no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
#'
#' J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
#'   high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
#'   Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_enet(X, D, y, options = tsolver_options(lambda2 = 0.1))
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @name TSolverENET
#' @aliases TENET_Solver
#' @export TENET_Solver
.TSolverENET <- R6::R6Class(
  "TSolverENET",
  inherit = .TSolverBase,
  public = list(
    #' @description Create a new \code{TSolverENET}.
    #'
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param y Numeric response vector.
    #' @param options Solver options from \code{\link{tsolver_options}}; this
    #'   solver reads \code{lambda2}, the L2 (ridge) penalty (>= 0; the
    #'   default 0 is the plain lasso path).
    initialize = function(X, D, y, options = tsolver_options()) {
      super$initialize(X, D, y)
      self$ptr <- .r_positions(tsolver_tenet_create(self$X, self$D, self$y, options))
    },

    #' @description Get the number of coefficient removals.
    #'
    #' @return Integer count of removals.
    get_num_removals = function() {
      tsolver_get_num_removals(self$ptr)
    },

    #' @description Get the cycling ratio (removals / additions).
    #'
    #' @return Scalar numeric cycling ratio, 0 before the first addition.
    get_cycling_ratio = function() {
      tsolver_get_cycling_ratio(self$ptr)
    },

    #' @description Get the ridge penalty lambda2 used.
    #'
    #' @return Scalar numeric lambda2.
    get_lambda2 = function() {
      tsolver_tenet_get_lambda2(self$ptr)
    },

    #' @description Get the regularization (lambda) path.
    #'
    #' @return Numeric vector of lambda values, one per step: the knot at its
    #'   start, the maximal correlation that the step uses.
    get_lambda = function() {
      tsolver_get_lambda(self$ptr)
    },

    #' @description The elastic-net mixing alpha = lambda1 / (lambda1 + lambda2),
    #'   with lambda1 the current level after the last step.
    #' @return Numeric scalar, 1 before the first step.
    get_alpha = function() {
      tsolver_tenet_get_alpha(self$ptr)
    }
  )
)


#' Construct a T-ENET solver
#'
#' @description Constructs an object of the class [TSolverENET], whose page lists its methods.
#'   The old class name \code{TENET_Solver} stays for one release, and
#'   \code{TENET_Solver$new()} is deprecated and warns.
#'
#' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param y Numeric response vector.
#' @param options Solver options from \code{\link{tsolver_options}}; this
#'   solver reads \code{lambda2}, the L2 (ridge) penalty (>= 0; the
#'   default 0 is the plain lasso path).
#'
#' @return An object of the class [TSolverENET].
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_enet(X, D, y, options = tsolver_options(lambda2 = 0.1))
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @export
tsolver_enet <- function(X, D, y, options = tsolver_options()) {
  .TSolverENET$new(X = X, D = D, y = y, options = options)
}


#' T-ENET-Aug Solver
#'
#' @description
#' Terminating elastic net (T-ENET-Aug) solver by row augmentation. The ridge penalty is written into an
#' augmented data system of n + p + L rows, which an inner T-LASSO path solves, or a pure T-LARS path when
#' \code{tenet_aug_use_lars} is set. The T-Rex+GVS selector of the 1.x versions built the elastic net in this
#' way. The solver owns the augmented copies, so its memory grows by (n + p + L)(p + L + 1) numbers for
#' \code{lambda2 > 0}.
#' The solver standardizes its own copies of X, D and y as \code{TSolverENET} does in place (\code{normalize},
#' \code{intercept}, \code{scaling_mode}), counts the intercept under \code{intercept} or \code{precentered} as
#' \code{TSolverENET} does, keeps the dropped columns out of the inner path and gives the coefficients and the
#' intercept on the original scale of X and D. RSS, R-squared, Cp and \code{get_residuals()} count the n data rows,
#' not the ridge rows, as \code{TSolverENET} does. The solver logs the drop warnings of the standardization, but
#' not the warning on already preprocessed X or D, because it never writes the caller's X, D or y. Its path
#' equals that of \code{TSolverENET} in exact arithmetic when \code{precentered} is set only on centered X, D and
#' y, and numerically on data without ties or collinearity inside the tolerance. The pure-LARS inner path stays
#' outside this equivalence. X, D and y stay unchanged.
#' Inherits all common methods from \code{\link{TSolverBase}}.
#'
#' @references
#' H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R. Stat. Soc. Ser. B
#'   Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005, doi: 10.1111/j.1467-9868.2005.00503.x.
#'
#' B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann. Statist., vol. 32,
#'   no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
#'
#' J. Machkour, M. Muma, and D. P. Palomar, "False discovery rate control for grouped variable selection in
#'   high-dimensional linear models using the T-Knock filter," in Proc. 30th Eur. Signal Process. Conf.
#'   (EUSIPCO), 2022, pp. 892–896, doi: 10.23919/EUSIPCO55093.2022.9909883.
#'
#' J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
#'   high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
#'   Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_enet_aug(X, D, y, options = tsolver_options(lambda2 = 0.1))
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @name TSolverENETAug
#' @aliases TENETAug_Solver
#' @export TENETAug_Solver
.TSolverENETAug <- R6::R6Class(
  "TSolverENETAug",
  inherit = .TSolverBase,
  public = list(
    #' @description Create a new \code{TSolverENETAug}.
    #'
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param y Numeric response vector.
    #' @param options Solver options from \code{\link{tsolver_options}}; this
    #'   solver reads \code{lambda2} (the ridge penalty, >= 0), the
    #'   preprocessing flags (\code{normalize}, \code{intercept},
    #'   \code{scaling_mode}) of its own copies, \code{precentered}, and
    #'   \code{tenet_aug_use_lars} (run the inner path with a pure-LARS
    #'   solver that never drops variables).
    initialize = function(X, D, y, options = tsolver_options()) {
      super$initialize(X, D, y)
      self$ptr <- .r_positions(tsolver_tenet_aug_create(self$X, self$D, self$y, options))
    },

    #' @description Get the regularization (lambda) path.
    #'
    #' @return Numeric vector of lambda values, one per step: the knot at its
    #'   start, the maximal correlation that the step of the inner solver uses.
    get_lambda = function() {
      tsolver_get_lambda(self$ptr)
    },

    #' @description Get the ridge penalty lambda2 used.
    #'
    #' @return Scalar numeric lambda2.
    get_lambda2 = function() {
      tsolver_tenet_get_lambda2(self$ptr)
    },

    #' @description The elastic-net mixing alpha = lambda1 / (lambda1 + lambda2),
    #'   with lambda1 the current level after the last step, the maximal
    #'   correlation of the active columns of the inner solver.
    #' @return Numeric scalar, 1 before the first step.
    get_alpha = function() {
      tsolver_tenet_get_alpha(self$ptr)
    }
  )
)


#' Construct a T-ENET-Aug solver
#'
#' @description Constructs an object of the class [TSolverENETAug], whose page lists its methods.
#'   The old class name \code{TENETAug_Solver} stays for one release, and
#'   \code{TENETAug_Solver$new()} is deprecated and warns.
#'
#' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param y Numeric response vector.
#' @param options Solver options from \code{\link{tsolver_options}}; this
#'   solver reads \code{lambda2} (the ridge penalty, >= 0), the
#'   preprocessing flags (\code{normalize}, \code{intercept},
#'   \code{scaling_mode}) of its own copies, \code{precentered}, and
#'   \code{tenet_aug_use_lars} (run the inner path with a pure-LARS
#'   solver that never drops variables).
#'
#' @return An object of the class [TSolverENETAug].
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_enet_aug(X, D, y, options = tsolver_options(lambda2 = 0.1))
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @export
tsolver_enet_aug <- function(X, D, y, options = tsolver_options()) {
  .TSolverENETAug$new(X = X, D = D, y = y, options = options)
}


#' T-IENET-Aug Solver
#'
#' @description
#' Terminating informed elastic net (T-IENET-Aug) solver by row augmentation. The group-ridge penalty is
#' written into the data as one augmented row per group, scaled by the square root of \code{lambda2}, and an
#' inner T-LASSO path solves the augmented system, or a pure T-LARS path when \code{tenet_aug_use_lars} is set.
#' The T-Rex+GVS selector runs it for the type IEN with the solver type TIENET_AUG.
#' The solver standardizes its own copies of X, D and y as \code{TSolverIENET} does in place
#' (\code{normalize}, \code{intercept}, \code{scaling_mode}), keeps the dropped columns out of the inner path
#' and gives the coefficients and the intercept on the original scale of X and D. It bounds the active set by
#' n - 1 + M under \code{intercept} or \code{precentered} and by n + M without them (n - 1 or n at
#' \code{lambda2 = 0}), as \code{TSolverIENET} does. RSS, R-squared, Cp and \code{get_residuals()} count the n
#' data rows, not the group-ridge rows, as \code{TSolverIENET} does. The solver logs the drop warnings of the
#' standardization, but not the
#' warning on already preprocessed X or D, because it never writes the caller's X, D or y. Its path equals that
#' of \code{TSolverIENET} in exact arithmetic when \code{precentered} is set only on centered X, D and y, and
#' numerically on data without ties or collinearity inside the tolerance. The pure-LARS inner path stays outside
#' this equivalence. X, D and y stay unchanged.
#' Inherits all common methods from \code{\link{TSolverBase}}.
#'
#' @references
#' J. Machkour, M. Muma, and D. P. Palomar, "The informed elastic net for fast grouped variable selection and
#'   FDR control in genomics research," in Proc. IEEE 9th Int. Workshop Comput. Adv. Multi-Sensor Adapt.
#'   Process. (CAMSAP), 2023, pp. 466–470, doi: 10.1109/CAMSAP58249.2023.10403489.
#'
#' H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R. Stat. Soc. Ser. B
#'   Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005, doi: 10.1111/j.1467-9868.2005.00503.x.
#'
#' B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann. Statist., vol. 32,
#'   no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
#'
#' J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
#'   high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
#'   Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 4
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' groups <- c(1, 1, 2, 2)  # 1-based group id per predictor
#' solver <- tsolver_ienet_aug(X, D, y, groups = groups,
#'                             options = tsolver_options(lambda2 = 0.1))
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @name TSolverIENETAug
#' @aliases TIENETAug_Solver
#' @export TIENETAug_Solver
.TSolverIENETAug <- R6::R6Class(
  "TSolverIENETAug",
  inherit = .TSolverBase,
  public = list(
    #' @description Create a new \code{TSolverIENETAug}.
    #'
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param y Numeric response vector.
    #' @param groups Integer vector of 1-based group ids, one per predictor
    #'   column of \code{X} (contiguous ids starting at 1). Other numbers stop
    #'   with an error that names the rule.
    #' @param options Solver options from \code{\link{tsolver_options}}; this
    #'   solver reads \code{lambda2} (the group-ridge penalty, >= 0), the
    #'   preprocessing flags (\code{normalize}, \code{intercept},
    #'   \code{scaling_mode}) of its own copies, \code{precentered}, and
    #'   \code{tenet_aug_use_lars} (run the inner path with a pure-LARS
    #'   solver that never drops variables).
    initialize = function(X, D, y, groups, options = tsolver_options()) {
      .owns_texts("T-solver")
      super$initialize(X, D, y)
      .check_group_numbers(groups, "groups")
      groups <- as.integer(groups)
      self$ptr <- .r_positions(tsolver_tienet_aug_create(self$X, self$D, self$y,
                                            groups, options))
    },

    #' @description Get the regularization (lambda) path.
    #'
    #' @return Numeric vector of lambda values, one per step: the knot at its
    #'   start, the maximal correlation that the step of the inner solver uses.
    get_lambda = function() {
      tsolver_get_lambda(self$ptr)
    },

    #' @description Get the group-ridge penalty lambda2 used.
    #' @return Scalar numeric lambda2.
    get_lambda2 = function() {
      tsolver_tienet_aug_get_lambda2(self$ptr)
    },

    #' @description Get the group ids (1-based, one per predictor).
    #' @return Integer vector of group ids.
    get_groups = function() {
      tsolver_tienet_aug_get_groups(self$ptr)
    },

    #' @description Get the number of disjoint groups.
    #' @return Integer group count.
    get_num_groups = function() {
      tsolver_tienet_aug_get_num_groups(self$ptr)
    }
  )
)


#' Construct a T-IENET-Aug solver
#'
#' @description Constructs an object of the class [TSolverIENETAug], whose page lists its methods.
#'   The old class name \code{TIENETAug_Solver} stays for one release, and
#'   \code{TIENETAug_Solver$new()} is deprecated and warns.
#'
#' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param y Numeric response vector.
#' @param groups Integer vector of 1-based group ids, one per predictor
#'   column of \code{X} (contiguous ids starting at 1).
#' @param options Solver options from \code{\link{tsolver_options}}; this
#'   solver reads \code{lambda2} (the group-ridge penalty, >= 0), the
#'   preprocessing flags (\code{normalize}, \code{intercept},
#'   \code{scaling_mode}) of its own copies, \code{precentered}, and
#'   \code{tenet_aug_use_lars} (run the inner path with a pure-LARS
#'   solver that never drops variables).
#'
#' @return An object of the class [TSolverIENETAug].
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 4
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' groups <- c(1, 1, 2, 2)  # 1-based group id per predictor
#' solver <- tsolver_ienet_aug(X, D, y, groups = groups,
#'                             options = tsolver_options(lambda2 = 0.1))
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @export
tsolver_ienet_aug <- function(X, D, y, groups, options = tsolver_options()) {
  .TSolverIENETAug$new(X = X, D = D, y = y, groups = groups, options = options)
}


#' T-Stagewise Solver
#'
#' @description
#' Terminating incremental forward stagewise regression (T-Stagewise) solver, computed along the LARS-stagewise
#' path. A coefficient moves only in the direction of the sign of its correlation. A variable that this rule
#' removes from the active set keeps its coefficient, so the support of the coefficient path can be larger than
#' the active set. The selection and the count of dummies that stops the path follow the support of the
#' coefficients, and \code{get_actives()} lists the active set alone.
#' Inherits all common methods from \code{\link{TSolverBase}}.
#'
#' @references
#' B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann. Statist., vol. 32,
#'   no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
#'
#' T. Hastie, J. Taylor, R. Tibshirani, and G. Walther, "Forward stagewise regression and the monotone lasso,"
#'   Electron. J. Stat., vol. 1, pp. 1–29, 2007, doi: 10.1214/07-EJS004.
#'
#' R. J. Tibshirani, "A general framework for fast stagewise algorithms," J. Mach. Learn. Res., vol. 16,
#'   no. 78, pp. 2543–2588, 2015.
#'
#' J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
#'   high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
#'   Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_stagewise(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @name TSolverStagewise
#' @aliases TSTAGEWISE_Solver
#' @export TSTAGEWISE_Solver
.TSolverStagewise <- R6::R6Class(
  "TSolverStagewise",
  inherit = .TSolverBase,
  public = list(
    #' @description Create a new \code{TSolverStagewise}.
    #'
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param y Numeric response vector.
    #' @param options Solver options from \code{\link{tsolver_options}} (default:
    #'   \code{tsolver_options()}).
    initialize = function(X, D, y, options = tsolver_options()) {
      super$initialize(X, D, y)
      self$ptr <- .r_positions(tsolver_tstagewise_create(self$X, self$D, self$y, options))
    },

    #' @description Get the number of coefficient removals.
    #' @return Integer count of removals.
    get_num_removals = function() {
      tsolver_get_num_removals(self$ptr)
    },

    #' @description Get the cycling ratio (removals / additions).
    #' @return Scalar numeric cycling ratio, 0 before the first addition.
    get_cycling_ratio = function() {
      tsolver_get_cycling_ratio(self$ptr)
    },

    #' @description Get the regularization (lambda) path.
    #' @return Numeric vector of lambda values, one per step.
    get_lambda = function() {
      tsolver_get_lambda(self$ptr)
    },

    #' @description Kahan refresh interval of the solver (steps between exact
    #'   refreshes of the compensated sums).
    #' @return Integer.
    get_kahan_refresh_interval = function() {
      tsolver_lars_get_kahan_refresh_interval(self$ptr)
    },

    #' @description Set the Kahan refresh interval.
    #' @param interval Positive integer. Another value stops with an error, and the interval
    #'   stays as it was. An interval above 100 is taken with a warning.
    #' @return Invisibly returns \code{self}.
    set_kahan_refresh_interval = function(interval) {
      .owns_texts(paste0(self$solver_type_to_string(), ": set_kahan_refresh_interval()"))
      .no_flags(interval = interval)
      tsolver_lars_set_kahan_refresh_interval(self$ptr, interval)
      invisible(self)
    }
  )
)


#' Construct a T-Stagewise solver
#'
#' @description Constructs an object of the class [TSolverStagewise], whose page lists its methods.
#'   The old class name \code{TSTAGEWISE_Solver} stays for one release, and
#'   \code{TSTAGEWISE_Solver$new()} is deprecated and warns.
#'
#' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param y Numeric response vector.
#' @param options Solver options from \code{\link{tsolver_options}} (default:
#'   \code{tsolver_options()}).
#'
#' @return An object of the class [TSolverStagewise].
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_stagewise(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @export
tsolver_stagewise <- function(X, D, y, options = tsolver_options()) {
  .TSolverStagewise$new(X = X, D = D, y = y, options = options)
}


# ==============================================================================
# OMP-family subclasses
# ==============================================================================

#' T-OMP Solver
#'
#' @description
#' Terminating orthogonal matching pursuit (T-OMP) solver. Each step adds the variable with the largest
#' absolute correlation with the residual and refits the coefficients of the active set by least squares. No
#' variable leaves the active set.
#' Inherits all common methods from \code{\link{TSolverBase}}.
#'
#' @references
#' Y. C. Pati, R. Rezaiifar, and P. S. Krishnaprasad, "Orthogonal matching pursuit: Recursive function
#'   approximation with applications to wavelet decomposition," in Proc. 27th Asilomar Conf. Signals, Syst.,
#'   Comput., 1993, pp. 40–44, doi: 10.1109/ACSSC.1993.342465.
#'
#' J. A. Tropp, "Greed is good: Algorithmic results for sparse approximation," IEEE Trans. Inf. Theory,
#'   vol. 50, no. 10, pp. 2231–2242, 2004, doi: 10.1109/TIT.2004.834793.
#'
#' T. Blumensath and M. E. Davies, "On the difference between orthogonal matching pursuit and orthogonal least
#'   squares," unpublished note, draft of March 29, 2007.
#'
#' F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false discovery rate control," in
#'   Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026, pp. 2511–2515.
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_omp(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @name TSolverOMP
#' @aliases TOMP_Solver
#' @export TOMP_Solver
.TSolverOMP <- R6::R6Class(
  "TSolverOMP",
  inherit = .TSolverBase,
  public = list(
    #' @description Create a new \code{TSolverOMP}.
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param y Numeric response vector.
    #' @param options Solver options from \code{\link{tsolver_options}} (default:
    #'   \code{tsolver_options()}).
    initialize = function(X, D, y, options = tsolver_options()) {
      super$initialize(X, D, y)
      self$ptr <- .r_positions(tsolver_omp_create(self$X, self$D, self$y, options))
    }
  )
)


#' Construct a T-OMP solver
#'
#' @description Constructs an object of the class [TSolverOMP], whose page lists its methods.
#'   The old class name \code{TOMP_Solver} stays for one release, and
#'   \code{TOMP_Solver$new()} is deprecated and warns.
#'
#' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param y Numeric response vector.
#' @param options Solver options from \code{\link{tsolver_options}} (default:
#'   \code{tsolver_options()}).
#'
#' @return An object of the class [TSolverOMP].
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_omp(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @export
tsolver_omp <- function(X, D, y, options = tsolver_options()) {
  .TSolverOMP$new(X = X, D = D, y = y, options = options)
}


#' T-GP Solver
#'
#' @description
#' Terminating gradient pursuit (T-GP) solver. Each step selects a variable as T-OMP does and then moves the
#' coefficients of the active set along the gradient with the optimal step size, in place of the least-squares
#' refit, after Blumensath and Davies. The same variable can be selected in several steps.
#' Inherits all common methods from \code{\link{TSolverBase}}.
#'
#' @references
#' T. Blumensath and M. E. Davies, "Gradient pursuits," IEEE Trans. Signal Process., vol. 56, no. 6,
#'   pp. 2370–2382, 2008, doi: 10.1109/TSP.2007.916124.
#'
#' F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false discovery rate control," in
#'   Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026, pp. 2511–2515.
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_gp(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @name TSolverGP
#' @aliases TGP_Solver
#' @export TGP_Solver
.TSolverGP <- R6::R6Class(
  "TSolverGP",
  inherit = .TSolverBase,
  public = list(
    #' @description Create a new \code{TSolverGP}.
    #'
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param y Numeric response vector.
    #' @param options Solver options from \code{\link{tsolver_options}} (default:
    #'   \code{tsolver_options()}).
    initialize = function(X, D, y, options = tsolver_options()) {
      super$initialize(X, D, y)
      self$ptr <- .r_positions(tsolver_tgp_create(self$X, self$D, self$y, options))
    }
  )
)


#' Construct a T-GP solver
#'
#' @description Constructs an object of the class [TSolverGP], whose page lists its methods.
#'   The old class name \code{TGP_Solver} stays for one release, and
#'   \code{TGP_Solver$new()} is deprecated and warns.
#'
#' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param y Numeric response vector.
#' @param options Solver options from \code{\link{tsolver_options}} (default:
#'   \code{tsolver_options()}).
#'
#' @return An object of the class [TSolverGP].
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_gp(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @export
tsolver_gp <- function(X, D, y, options = tsolver_options()) {
  .TSolverGP$new(X = X, D = D, y = y, options = options)
}


#' T-ACGP Solver
#'
#' @description
#' Terminating approximate conjugate gradient pursuit (T-ACGP) solver. The solver works as T-GP and moves along
#' an approximate conjugate gradient direction, after Blumensath and Davies. This follows the least-squares
#' refit of T-OMP more closely at the cost per step of T-GP.
#' Inherits all common methods from \code{\link{TSolverBase}}.
#'
#' @references
#' T. Blumensath and M. E. Davies, "Gradient pursuits," IEEE Trans. Signal Process., vol. 56, no. 6,
#'   pp. 2370–2382, 2008, doi: 10.1109/TSP.2007.916124.
#'
#' F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false discovery rate control," in
#'   Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026, pp. 2511–2515.
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_acgp(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @name TSolverACGP
#' @aliases TACGP_Solver
#' @export TACGP_Solver
.TSolverACGP <- R6::R6Class(
  "TSolverACGP",
  inherit = .TSolverBase,
  public = list(
    #' @description Create a new \code{TSolverACGP}.
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param y Numeric response vector.
    #' @param options Solver options from \code{\link{tsolver_options}} (default:
    #'   \code{tsolver_options()}).
    initialize = function(X, D, y, options = tsolver_options()) {
      super$initialize(X, D, y)
      self$ptr <- .r_positions(tsolver_tacgp_create(self$X, self$D, self$y, options))
    }
  )
)


#' Construct a T-ACGP solver
#'
#' @description Constructs an object of the class [TSolverACGP], whose page lists its methods.
#'   The old class name \code{TACGP_Solver} stays for one release, and
#'   \code{TACGP_Solver$new()} is deprecated and warns.
#'
#' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param y Numeric response vector.
#' @param options Solver options from \code{\link{tsolver_options}} (default:
#'   \code{tsolver_options()}).
#'
#' @return An object of the class [TSolverACGP].
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_acgp(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @export
tsolver_acgp <- function(X, D, y, options = tsolver_options()) {
  .TSolverACGP$new(X = X, D = D, y = y, options = options)
}


#' T-MP Solver
#'
#' @description
#' Terminating matching pursuit (T-MP) solver. Each step selects the variable with the largest absolute
#' correlation with the residual and updates the coefficient of this variable alone, after Blumensath and
#' Davies. No least-squares refit takes place, so a step costs one pass over the candidates, and the same
#' variable can be selected in several steps.
#' Inherits all common methods from \code{\link{TSolverBase}}.
#'
#' @references
#' S. G. Mallat and Z. Zhang, "Matching pursuits with time-frequency dictionaries," IEEE Trans. Signal
#'   Process., vol. 41, no. 12, pp. 3397–3415, 1993, doi: 10.1109/78.258082.
#'
#' F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false discovery rate control," in
#'   Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026, pp. 2511–2515.
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_mp(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @name TSolverMP
#' @aliases TMP_Solver
#' @export TMP_Solver
.TSolverMP <- R6::R6Class(
  "TSolverMP",
  inherit = .TSolverBase,
  public = list(
    #' @description Create a new \code{TSolverMP}.
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param y Numeric response vector.
    #' @param options Solver options from \code{\link{tsolver_options}} (default:
    #'   \code{tsolver_options()}).
    initialize = function(X, D, y, options = tsolver_options()) {
      super$initialize(X, D, y)
      self$ptr <- .r_positions(tsolver_tmp_create(self$X, self$D, self$y, options))
    }
  )
)


#' Construct a T-MP solver
#'
#' @description Constructs an object of the class [TSolverMP], whose page lists its methods.
#'   The old class name \code{TMP_Solver} stays for one release, and
#'   \code{TMP_Solver$new()} is deprecated and warns.
#'
#' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param y Numeric response vector.
#' @param options Solver options from \code{\link{tsolver_options}} (default:
#'   \code{tsolver_options()}).
#'
#' @return An object of the class [TSolverMP].
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_mp(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @export
tsolver_mp <- function(X, D, y, options = tsolver_options()) {
  .TSolverMP$new(X = X, D = D, y = y, options = options)
}


#' T-OLS Solver
#'
#' @description
#' Terminating orthogonal least squares (T-OLS) solver. The solver works as T-OMP with another selection rule.
#' The correlation of a candidate with the residual is divided by the norm of the part of the candidate that is
#' orthogonal to the active set. A step costs one pass over the candidates, as for T-OMP.
#' Inherits all common methods from \code{\link{TSolverBase}}.
#'
#' @references
#' S. Chen, S. A. Billings, and W. Luo, "Orthogonal least squares methods and their application to non-linear
#'   system identification," Int. J. Control, vol. 50, no. 5, pp. 1873–1896, 1989,
#'   doi: 10.1080/00207178908953472.
#'
#' T. Blumensath and M. E. Davies, "On the difference between orthogonal matching pursuit and orthogonal least
#'   squares," unpublished note, draft of March 29, 2007.
#'
#' F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false discovery rate control," in
#'   Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026, pp. 2511–2515.
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_ools(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @name TSolverOOLS
#' @aliases TOOLS_Solver
#' @export TOOLS_Solver
.TSolverOOLS <- R6::R6Class(
  "TSolverOOLS",
  inherit = .TSolverBase,
  public = list(
    #' @description Create a new \code{TSolverOOLS}.
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param y Numeric response vector.
    #' @param options Solver options from \code{\link{tsolver_options}} (default:
    #'   \code{tsolver_options()}).
    initialize = function(X, D, y, options = tsolver_options()) {
      super$initialize(X, D, y)
      self$ptr <- .r_positions(tsolver_tools_create(self$X, self$D, self$y, options))
    }
  )
)


#' Construct a T-OLS solver
#'
#' @description Constructs an object of the class [TSolverOOLS], whose page lists its methods.
#'   The old class name \code{TOOLS_Solver} stays for one release, and
#'   \code{TOOLS_Solver$new()} is deprecated and warns.
#'
#' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param y Numeric response vector.
#' @param options Solver options from \code{\link{tsolver_options}} (default:
#'   \code{tsolver_options()}).
#'
#' @return An object of the class [TSolverOOLS].
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_ools(X, D, y)
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @export
tsolver_ools <- function(X, D, y, options = tsolver_options()) {
  .TSolverOOLS$new(X = X, D = D, y = y, options = options)
}


#' T-NCGMP Solver
#'
#' @description
#' Terminating norm-corrective generalized matching pursuit (T-NCGMP) solver. The solver implements the
#' norm-corrective generalized matching pursuit of Locatello et al. The option \code{ncgmp_variant} chooses the
#' update. LINE_SEARCH moves along one variable, and FULLY_CORRECTIVE refits the active set by least squares.
#' For the least-squares loss of the linear model the two variants give exactly the paths of T-MP and of T-OMP.
#' Inherits all common methods from \code{\link{TSolverBase}}.
#'
#' @references
#' F. Locatello, R. Khanna, M. Tschannen, and M. Jaggi, "A unified optimization view on generalized matching
#'   pursuit and Frank-Wolfe," in Proc. 20th Int. Conf. Artif. Intell. Statist. (AISTATS), Proc. Mach. Learn.
#'   Res. vol. 54, 2017, pp. 860–868.
#'
#' F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false discovery rate control," in
#'   Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026, pp. 2511–2515.
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_ncgmp(X, D, y,
#'                         options = tsolver_options(ncgmp_variant = "LINE_SEARCH"))
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @name TSolverNCGMP
#' @aliases TNCGMP_Solver
#' @export TNCGMP_Solver
.TSolverNCGMP <- R6::R6Class(
  "TSolverNCGMP",
  inherit = .TSolverBase,
  public = list(
    #' @description Create a new \code{TSolverNCGMP}.
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param y Numeric response vector.
    #' @param options Solver options from \code{\link{tsolver_options}}; this
    #'   solver reads \code{ncgmp_variant}, \code{"LINE_SEARCH"} (default)
    #'   or \code{"FULLY_CORRECTIVE"}.
    initialize = function(X, D, y, options = tsolver_options()) {
      super$initialize(X, D, y)
      self$ptr <- .r_positions(tsolver_tncgmp_create(self$X, self$D, self$y, options))
    }
  )
)


#' Construct a T-NCGMP solver
#'
#' @description Constructs an object of the class [TSolverNCGMP], whose page lists its methods.
#'   The old class name \code{TNCGMP_Solver} stays for one release, and
#'   \code{TNCGMP_Solver$new()} is deprecated and warns.
#'
#' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param y Numeric response vector.
#' @param options Solver options from \code{\link{tsolver_options}}; this
#'   solver reads \code{ncgmp_variant}, \code{"LINE_SEARCH"} (default)
#'   or \code{"FULLY_CORRECTIVE"}.
#'
#' @return An object of the class [TSolverNCGMP].
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_ncgmp(X, D, y,
#'                         options = tsolver_options(ncgmp_variant = "LINE_SEARCH"))
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @export
tsolver_ncgmp <- function(X, D, y, options = tsolver_options()) {
  .TSolverNCGMP$new(X = X, D = D, y = y, options = options)
}


# ==============================================================================
# AFS-family subclasses
# ==============================================================================

#' T-AFS Solver
#'
#' @description
#' Terminating adaptive forward stepwise regression (T-AFS) solver. The solver adapts the adaptive forward
#' stepwise algorithm of Zhang and Tibshirani. Its shrinkage parameter \code{rho_afs} in (0, 1] interpolates
#' between forward stepwise regression (\code{rho_afs = 1}) and the LARS-LASSO path (\code{rho_afs} towards 0).
#' The reported degrees of freedom count the active set and the intercept. With \code{rho_afs < 1} the fit is
#' shrunken and its effective degrees of freedom are smaller, so a Cp value on this count penalizes
#' conservatively.
#' Inherits all common methods from \code{\link{TSolverBase}}.
#'
#' @references
#' I. Zhang and R. Tibshirani, "Adaptive forward stepwise: A method for high sparsity regression," J. Mach.
#'   Learn. Res., vol. 27, no. 35, pp. 1–24, 2026.
#'
#' F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false discovery rate control," in
#'   Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026, pp. 2511–2515.
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_afs(X, D, y, options = tsolver_options(rho_afs = 0.5))
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @name TSolverAFS
#' @aliases TAFS_Solver
#' @export TAFS_Solver
.TSolverAFS <- R6::R6Class(
  "TSolverAFS",
  inherit = .TSolverBase,
  public = list(
    #' @description Create a new \code{TSolverAFS}.
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param y Numeric response vector.
    #' @param options Solver options from \code{\link{tsolver_options}}; this
    #'   solver reads \code{rho_afs}, the shrinkage parameter in (0, 1]
    #'   (default 0.3; 1 is forward stepwise).
    initialize = function(X, D, y, options = tsolver_options()) {
      super$initialize(X, D, y)
      self$ptr <- .r_positions(tsolver_tafs_create(self$X, self$D, self$y, options))
    }
  )
)


#' Construct a T-AFS solver
#'
#' @description Constructs an object of the class [TSolverAFS], whose page lists its methods.
#'   The old class name \code{TAFS_Solver} stays for one release, and
#'   \code{TAFS_Solver$new()} is deprecated and warns.
#'
#' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param y Numeric response vector.
#' @param options Solver options from \code{\link{tsolver_options}}; this
#'   solver reads \code{rho_afs}, the shrinkage parameter in (0, 1]
#'   (default 0.3; 1 is forward stepwise).
#'
#' @return An object of the class [TSolverAFS].
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' solver <- tsolver_afs(X, D, y, options = tsolver_options(rho_afs = 0.5))
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @export
tsolver_afs <- function(X, D, y, options = tsolver_options()) {
  .TSolverAFS$new(X = X, D = D, y = y, options = options)
}


# ==============================================================================
# Native T-IENET and the sparse-K solver. Both take
# (X, D, y, [groups | tikhonov_K,] options).
# ==============================================================================

#' T-IENET Solver (native pathwise)
#'
#' @description
#' Terminating informed elastic net (T-IENET) solver, computed along the native LARS-IEN path. The ridge part
#' of the penalty acts on the groups of variables (the group-ridge penalty) with the weight \code{lambda2}, and
#' the solver makes no augmented copy of the data. The T-Rex+GVS selector runs it for the type IEN with the
#' solver type TIENET.
#' Inherits all common methods from \code{\link{TSolverBase}}.
#'
#' @references
#' J. Machkour, M. Muma, and D. P. Palomar, "The informed elastic net for fast grouped variable selection and
#'   FDR control in genomics research," in Proc. IEEE 9th Int. Workshop Comput. Adv. Multi-Sensor Adapt.
#'   Process. (CAMSAP), 2023, pp. 466–470, doi: 10.1109/CAMSAP58249.2023.10403489.
#'
#' H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R. Stat. Soc. Ser. B
#'   Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005, doi: 10.1111/j.1467-9868.2005.00503.x.
#'
#' B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann. Statist., vol. 32,
#'   no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
#'
#' J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
#'   high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
#'   Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 4
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' groups <- c(1, 1, 2, 2)  # 1-based group id per predictor
#' solver <- tsolver_ienet(X, D, y, groups = groups,
#'                         options = tsolver_options(lambda2 = 0.1))
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @name TSolverIENET
#' @aliases TIENET_Solver
#' @export TIENET_Solver
.TSolverIENET <- R6::R6Class(
  "TSolverIENET",
  inherit = .TSolverBase,
  public = list(
    #' @description Create a new \code{TSolverIENET}.
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}, the
    #'   handle of a memory-mapped file (a multiple of \code{ncol(X)}
    #'   columns when \code{lambda2 > 0}: one group-aligned layer per p).
    #' @param y Numeric response vector.
    #' @param groups Integer vector of 1-based group ids, one per predictor
    #'   column of \code{X} (contiguous ids starting at 1). Other numbers stop
    #'   with an error that names the rule.
    #' @param options Solver options from \code{\link{tsolver_options}}; this
    #'   solver reads \code{lambda2} (the group-ridge penalty, >= 0).
    initialize = function(X, D, y, groups, options = tsolver_options()) {
      .owns_texts("T-solver")
      super$initialize(X, D, y)
      .check_group_numbers(groups, "groups")
      groups <- as.integer(groups)
      self$ptr <- .r_positions(tsolver_tienet_create(self$X, self$D, self$y, groups, options))
    },

    #' @description Get the regularization (lambda) path.
    #' @return Numeric vector of lambda values, one per step.
    get_lambda = function() tsolver_get_lambda(self$ptr),

    #' @description Get the group-ridge penalty lambda2 used.
    #' @return Scalar numeric lambda2.
    get_lambda2 = function() tsolver_tienet_get_lambda2(self$ptr),

    #' @description Get the group ids (1-based, one per predictor).
    #' @return Integer vector of group ids.
    get_groups = function() tsolver_tienet_get_groups(self$ptr),

    #' @description Get the number of disjoint groups.
    #' @return Integer count of groups.
    get_num_groups = function() tsolver_tienet_get_num_groups(self$ptr),

    #' @description Get the number of variable removals.
    #' @return Integer count of removals.
    get_num_removals = function() {
      tsolver_get_num_removals(self$ptr)
    },

    #' @description Get the cycling ratio (removals / additions).
    #' @return Scalar numeric cycling ratio, 0 before the first addition.
    get_cycling_ratio = function() {
      tsolver_get_cycling_ratio(self$ptr)
    },

    #' @description Kahan refresh interval of the solver (steps between exact
    #'   refreshes of the compensated sums).
    #' @return Integer.
    get_kahan_refresh_interval = function() {
      tsolver_lars_get_kahan_refresh_interval(self$ptr)
    },

    #' @description Set the Kahan refresh interval.
    #' @param interval Positive integer. Another value stops with an error, and the interval
    #'   stays as it was. An interval above 100 is taken with a warning.
    #' @return Invisibly returns \code{self}.
    set_kahan_refresh_interval = function(interval) {
      .owns_texts(paste0(self$solver_type_to_string(), ": set_kahan_refresh_interval()"))
      .no_flags(interval = interval)
      tsolver_lars_set_kahan_refresh_interval(self$ptr, interval)
      invisible(self)
    }
  )
)


#' Construct a T-IENET solver
#'
#' @description Constructs an object of the class [TSolverIENET], whose page lists its methods.
#'   The old class name \code{TIENET_Solver} stays for one release, and
#'   \code{TIENET_Solver$new()} is deprecated and warns.
#'
#' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}, the
#'   handle of a memory-mapped file (a multiple of \code{ncol(X)}
#'   columns when \code{lambda2 > 0}: one group-aligned layer per p).
#' @param y Numeric response vector.
#' @param groups Integer vector of 1-based group ids, one per predictor
#'   column of \code{X} (contiguous ids starting at 1).
#' @param options Solver options from \code{\link{tsolver_options}}; this
#'   solver reads \code{lambda2} (the group-ridge penalty, >= 0).
#'
#' @return An object of the class [TSolverIENET].
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 4
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' groups <- c(1, 1, 2, 2)  # 1-based group id per predictor
#' solver <- tsolver_ienet(X, D, y, groups = groups,
#'                         options = tsolver_options(lambda2 = 0.1))
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @export
tsolver_ienet <- function(X, D, y, groups, options = tsolver_options()) {
  .TSolverIENET$new(X = X, D = D, y = y, groups = groups, options = options)
}


#' T-TIKNET Solver
#'
#' @description
#' Terminating Tikhonov net (T-TIKNET) solver, computed along the native LARS-TIK path. The penalty is the L1
#' norm plus the quadratic form \code{lambda2 * beta' K beta} with a sparse positive semidefinite matrix K,
#' which is \code{K = Gamma' Gamma} for a regularization operator Gamma. The dummies are coupled to the penalty
#' in the folded form alone. The T-Rex+Tikhonov selector runs this solver.
#' Inherits all common methods from \code{\link{TSolverBase}}.
#'
#' @references
#' A. N. Tikhonov, "Solution of incorrectly formulated problems and the regularization method," Soviet Math.
#'   Dokl., vol. 4, pp. 1035–1038, 1963 (English translation of Dokl. Akad. Nauk SSSR 151 (1963), no. 3,
#'   501–504).
#'
#' Y. Park, L. Reichel, G. Rodriguez, and X. Yu, "Parameter determination for Tikhonov regularization problems
#'   in general form," J. Comput. Appl. Math., vol. 343, pp. 12–25, 2018, doi: 10.1016/j.cam.2018.04.049.
#'
#' A. E. Hoerl and R. W. Kennard, "Ridge regression: Biased estimation for nonorthogonal problems,"
#'   Technometrics, vol. 42, no. 1, pp. 80–86, 2000, doi: 10.1080/00401706.2000.10485983 (Reprint of the 1970
#'   article in the Special 40th Anniversary Issue).
#'
#' Y. Miche, M. van Heeswijk, P. Bas, O. Simula, and A. Lendasse, "TROP-ELM: A double-regularized ELM using
#'   LARS and Tikhonov regularization," Neurocomputing, vol. 74, pp. 2413–2421, 2011,
#'   doi: 10.1016/j.neucom.2010.12.042.
#'
#' B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann. Statist., vol. 32,
#'   no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
#'
#' J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
#'   high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
#'   Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 4
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' K <- diag(p)
#' solver <- tsolver_tiknet(X, D, y, tikhonov_K = K,
#'                          options = tsolver_options(lambda2 = 0.1))
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @name TSolverTIKNET
#' @aliases TIKNET_Solver
#' @export TIKNET_Solver
.TSolverTIKNET <- R6::R6Class(
  "TSolverTIKNET",
  inherit = .TSolverBase,
  public = list(
    #' @description Create a new \code{TSolverTIKNET}.
    #' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
    #'   (the handle of a memory-mapped file).
    #' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}, the
    #'   handle of a memory-mapped file (a multiple of \code{ncol(X)}
    #'   columns when \code{lambda2 > 0}: FOLDED layered convention).
    #' @param y Numeric response vector.
    #' @param tikhonov_K p x p PSD Tikhonov matrix: a
    #'   \code{Matrix::dgCMatrix} or a dense matrix.
    #' @param options Solver options from \code{\link{tsolver_options}}; this
    #'   solver reads \code{lambda2} (the quadratic penalty weight, >= 0).
    initialize = function(X, D, y, tikhonov_K, options = tsolver_options()) {
      super$initialize(X, D, y)
      tikhonov_K <- .as_tikhonov_k(tikhonov_K)
      self$ptr <- .r_positions(tsolver_tiknet_create(self$X, self$D, self$y, tikhonov_K, options))
    },

    #' @description Get the regularization (lambda) path.
    #' @return Numeric vector of lambda values, one per step.
    get_lambda = function() tsolver_get_lambda(self$ptr),

    #' @description Get the quadratic penalty weight lambda2 used.
    #' @return Scalar numeric lambda2.
    get_lambda2 = function() tsolver_tik_get_lambda2(self$ptr),

    #' @description The Tikhonov matrix K used (sparse \code{dgCMatrix}).
    #' @return A \code{Matrix::dgCMatrix} (p x p).
    get_tikhonov_K = function() {
      tsolver_tik_get_tikhonov_k(self$ptr)
    },

    #' @description Get the number of variable removals.
    #' @return Integer count of removals.
    get_num_removals = function() {
      tsolver_get_num_removals(self$ptr)
    },

    #' @description Get the cycling ratio (removals / additions).
    #' @return Scalar numeric cycling ratio, 0 before the first addition.
    get_cycling_ratio = function() {
      tsolver_get_cycling_ratio(self$ptr)
    },

    #' @description Kahan refresh interval of the solver (steps between exact
    #'   refreshes of the compensated sums).
    #' @return Integer.
    get_kahan_refresh_interval = function() {
      tsolver_lars_get_kahan_refresh_interval(self$ptr)
    },

    #' @description Set the Kahan refresh interval.
    #' @param interval Positive integer. Another value stops with an error, and the interval
    #'   stays as it was. An interval above 100 is taken with a warning.
    #' @return Invisibly returns \code{self}.
    set_kahan_refresh_interval = function(interval) {
      .owns_texts(paste0(self$solver_type_to_string(), ": set_kahan_refresh_interval()"))
      .no_flags(interval = interval)
      tsolver_lars_set_kahan_refresh_interval(self$ptr, interval)
      invisible(self)
    },

    #' @description Deprecated. Use \code{get_tikhonov_K()}.
    #' @return The value of \code{get_tikhonov_K()}.
    get_tikhonov_k = function() {
      .warn_deprecated("TSolverTIKNET$get_tikhonov_k()", "get_tikhonov_K()")
      self$get_tikhonov_K()
    }
  )
)


#' Construct a T-TIKNET solver
#'
#' @description Constructs an object of the class [TSolverTIKNET], whose page lists its methods.
#'   The old class name \code{TIKNET_Solver} stays for one release, and
#'   \code{TIKNET_Solver$new()} is deprecated and warns.
#'
#' @param X Numeric matrix of predictors in memory, or \code{mmap_matrix}
#'   (the handle of a memory-mapped file).
#' @param D Numeric matrix of dummies in memory, or \code{mmap_matrix}, the
#'   handle of a memory-mapped file (a multiple of \code{ncol(X)}
#'   columns when \code{lambda2 > 0}: FOLDED layered convention).
#' @param y Numeric response vector.
#' @param tikhonov_K p x p PSD Tikhonov matrix: a
#'   \code{Matrix::dgCMatrix} or a dense matrix.
#' @param options Solver options from \code{\link{tsolver_options}}; this
#'   solver reads \code{lambda2} (the quadratic penalty weight, >= 0).
#'
#' @return An object of the class [TSolverTIKNET].
#'
#' @examples
#' set.seed(1)
#' n <- 20; p <- 4
#' X <- matrix(rnorm(n * p), n, p)
#' D <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + rnorm(n)
#' K <- diag(p)
#' solver <- tsolver_tiknet(X, D, y, tikhonov_K = K,
#'                          options = tsolver_options(lambda2 = 0.1))
#' solver$execute_step(T_stop = 3)
#' solver$get_beta()
#'
#' @family T-solvers
#' @export
tsolver_tiknet <- function(X, D, y, tikhonov_K, options = tsolver_options()) {
  .TSolverTIKNET$new(X = X, D = D, y = y, tikhonov_K = tikhonov_K, options = options)
}


# A matrix X or D of a T-solver: a memory-mapped matrix as it is, an R matrix in double storage (an
# integer matrix is coerced, which is a copy).
.tsolver_design <- function(m, arg) {
  if (inherits(m, "mmap_matrix")) {
    return(m)
  }
  if (!is.matrix(m)) {
    .stop_text(arg, " must be a numeric matrix or a memory-mapped matrix. Got: ", .what_is(m))
  }
  .as_double_matrix(m, arg = arg)
}


#' Coerce a Tikhonov matrix argument for the sparse-K solver.
#'
#' A dense matrix passes through (the C++ side converts it with sparseView());
#' a Matrix object becomes a \code{dgCMatrix} (symmetric \code{dsCMatrix}
#' storage, which \code{Matrix::Matrix(..., sparse = TRUE)} produces for a
#' symmetric K, is not accepted by RcppEigen).
#' @noRd
.as_tikhonov_k <- function(K) {
  if (isS4(K) && !methods::is(K, "dgCMatrix")) {
    K <- methods::as(methods::as(K, "generalMatrix"), "CsparseMatrix")
  }
  K
}
