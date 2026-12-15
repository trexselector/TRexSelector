# The solver of a GVS run, checked in the words of R: solver_type names it on both tracks.
.check_gvs_solver <- function(gvs_control) {
  solver <- gvs_control$solver_type
  fits <- if (gvs_control$gvs_type == "IEN") c("TIENET", "TIENET_AUG") else c("TENET", "TENET_AUG")
  if (!(is.character(solver) && length(solver) == 1L && solver %in% fits)) {
    .stop_text("solver_type must be ", paste0("\"", fits, "\"", collapse = " or "), " for gvs_type = \"",
               gvs_control$gvs_type, "\". Got: ", .shown(solver))
  }
  invisible(NULL)
}

# One group entry per variable and the group numbers 1 to M without gaps, checked with the name of the R
# argument. trex_gvs_control() checks the numbers as well, and this check takes a list changed by hand,
# whose numbers would reach the library minus 1.
.check_gvs_groups <- function(gvs_control, X) {
  groups <- gvs_control$prior_groups
  if (is.null(groups)) {
    return(invisible(NULL))
  }
  if (length(groups) != ncol(X)) {
    .stop_text("prior_groups must have one entry per predictor. Got: ", length(groups), " entries and ",
               ncol(X), " predictors.")
  }
  .check_group_numbers(groups, "prior_groups")
}


#' @name TRexGVSSelector
#'
#' @title T-Rex Selector for Grouped Variable Selection (T-Rex+GVS)
#'
#' @description Variable selection for groups of highly correlated variables that aims to control
#'   the FDR.
#'
#' @section L-loop strategies:
#' The selector supports the strategies \code{"STANDARD"}, \code{"HCONCAT"}, \code{"SKIPL"} and
#' \code{"SEEDED"} of \code{lloop_strategy}, and \code{"SEEDED"} equals \code{"STANDARD"}
#' here. \code{"PERMUTATION"} and \code{"PERMUTATION_SEEDED"} are refused, because a row permutation
#' destroys the covariance of the dummies within a cluster.
#'
#' @importFrom R6 R6Class
#'
#' @references
#' J. Machkour, M. Muma, and D. P. Palomar, "False discovery rate control for grouped variable selection in
#'   high-dimensional linear models using the T-Knock filter," in Proc. 30th Eur. Signal Process. Conf.
#'   (EUSIPCO), 2022, pp. 892–896, doi: 10.23919/EUSIPCO55093.2022.9909883.
#'
#' J. Machkour, M. Muma, and D. P. Palomar, "The informed elastic net for fast grouped variable selection and
#'   FDR control in genomics research," in Proc. IEEE 9th Int. Workshop Comput. Adv. Multi-Sensor Adapt.
#'   Process. (CAMSAP), 2023, pp. 466–470, doi: 10.1109/CAMSAP58249.2023.10403489.
#'
#' H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R. Stat. Soc. Ser. B
#'   Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005, doi: 10.1111/j.1467-9868.2005.00503.x.
#'
#' J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
#'   high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
#'   Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
#'
#' @examples
#' \donttest{
#' data(Gauss_data)
#' X <- Gauss_data$X
#' y <- Gauss_data$y
#' # lambda2 = 1 fixes the ridge weight, and without it the cross-validation chooses it
#' sel <- trex_gvs_selector(X, y, trex_gvs_control(tFDR = 0.1, gvs_type = "EN", lambda2 = 1,
#'                                                 verbose = FALSE))
#' sel$select()
#' sel$selected_indices
#' }
#' @family T-Rex selectors and controls
#' @field max_clusters The old name of \code{num_groups}, deprecated. It warns and gives the new field.
#' @field groups The old name of \code{assigned_groups}, deprecated. It warns and gives the new field.
#' @field hc_method_used The old name of \code{hc_linkage_used}, deprecated. It warns and gives the new field.
#' @export TRexGVSSelector
.TRexGVSSelector <- R6::R6Class("TRexGVSSelector",
  inherit = .TRexSelector,
  public = list(
    #' @description Create a new TRexGVSSelector object. Use \code{\link{trex_gvs_selector}()}, which calls
    #'   this constructor. \code{TRexGVSSelector$new()} is deprecated. For one release it takes the
    #'   arguments of 2.0.3, such as \code{tFDR} and \code{seed}, and warns.
    #'
    #' @param X Feature matrix in memory, or an \code{mmap_matrix}, the handle
    #'   of a memory-mapped file. Both are bound without a copy. The selector
    #'   standardizes the design in place, an R matrix as a memory-mapped one,
    #'   and restores it when \code{select()} ends, up to rounding (pass \code{X
    #'   + 0} to keep the bits). A memory-mapped design needs
    #'   \code{"READ_WRITE"} mode for it. Under \code{scaling_mode = "NONE"} it
    #'   writes nothing and \code{"READ_ONLY"} mode suffices.
    #' @param y Response vector.
    #' @param gvs_control A GVS control list from \code{\link{trex_gvs_control}()}, with the target
    #'   \code{tFDR}, the \code{seed} and the output \code{verbose}. \code{NULL} (default) takes
    #'   \code{trex_gvs_control()}. Its \code{solver_type} names the solver: "TENET" (default) or
    #'   "TENET_AUG" for \code{gvs_type = "EN"}, "TIENET" (default) or "TIENET_AUG" for
    #'   \code{gvs_type = "IEN"}.
    initialize = function(X, y, gvs_control = NULL) {
      .owns_texts("TRexGVSSelector")
      if (is.null(gvs_control)) gvs_control <- trex_gvs_control()
      .check_gvs_solver(gvs_control)

      .check_gvs_groups(gvs_control, X)

      if (inherits(X, "MemoryMappedMatrix")) {
        y <- .as_double_vector(y)
        private$refs <- list(X = X, y = y)
        private$ptr <- .r_positions(trex_gvs_mmap_create(get_ptr(X), y, gvs_control))
      } else {
        X <- .as_double_matrix(X)
        y <- .as_double_vector(y)
        private$refs <- list(X = X, y = y)
        private$ptr <- .r_positions(trex_gvs_create(X, y, gvs_control))
      }
    },

    #' @description The result of the run as a plain list of class \code{TRexGVSResult}: the fields of
    #'   \code{TRexResult} (see \code{\link{TRexSelector}}) and those of the grouped selection,
    #'   \code{lambda2_used}, \code{lambda2_cv_diagnostics}, \code{gvs_type}, \code{num_groups},
    #'   \code{hc_linkage_used}, \code{assigned_groups} and \code{group_labels}, in the order of the C++
    #'   library. Before \code{select()} it holds the empty state.
    #' @return A list of class \code{TRexGVSResult}.
    get_result = function() {
      .record(c(private$result_fields(),
                list(lambda2_used = self$lambda2_used, lambda2_cv_diagnostics = self$lambda2_cv_diagnostics,
                     gvs_type = self$gvs_type, num_groups = self$num_groups, hc_linkage_used = self$hc_linkage_used,
                     assigned_groups = self$assigned_groups, group_labels = self$group_labels)),
              "TRexGVSResult")
    },

    #' @description Run the GVS algorithm. A selector runs once: a second call is an
    #'   error, see \code{\link{TRexSelector}}.
    select = function() {
      trex_gvs_select(private$ptr)
      invisible(self)
    }
  ),
  active = list(
    #' @field lambda2_used \code{lambda2} of the last \code{select()}: the supplied value,
    #'   or the pick of the cross-validation rule \code{lambda2_method}. \code{-1} before a run.
    lambda2_used = function(value) {
      if (!missing(value)) {
        .read_only(self, "lambda2_used")
      }
      trex_gvs_get_lambda2_used(private$ptr)
    },

    #' @field lambda2_cv_diagnostics Health record of the lambda2 tuner of
    #'   the last \code{select()}: a list of class \code{Lambda2CVDiagnostics}
    #'   with \code{ran}, \code{seconds},
    #'   \code{num_profile_at_edge} (lambda2 values whose profiled lambda_1
    #'   optimum sat on a truncation edge; 0 is healthy), \code{support_cap}
    #'   (-1 = disabled), \code{dfmax_ratio} (IEN tuner: the
    #'   \code{cv_dfmax_ratio} it was called with; 0 when no IEN-geometry
    #'   tuner ran), \code{low_dimensional}, and the boundary-pick guard
    #'   fields: \code{grid_index} / \code{grid_size} (position of the
    #'   returned lambda2 on the tuner's grid, counted from 1, \code{NA}
    #'   when no tuner ran), \code{at_grid_edge} (the
    #'   pick is the first or last grid point, so the grid boundary rather
    #'   than a CV optimum), \code{profile_at_edge} (IEN tuner: the profiled
    #'   lambda_1 optimum of the chosen lambda2 sat on the truncation edge),
    #'   \code{profile_at_support_cap} (that edge is the support cap; raise
    #'   \code{cv_dfmax_ratio} to move it) and \code{boundary_pick}
    #'   (\code{at_grid_edge} or \code{profile_at_edge}; the selector warned
    #'   once and returned the pick unchanged).
    lambda2_cv_diagnostics = function(value) {
      if (!missing(value)) {
        .read_only(self, "lambda2_cv_diagnostics")
      }
      trex_gvs_get_lambda2_cv_diagnostics(private$ptr)
    },

    #' @field gvs_type Penalty of the grouped selection that was applied, \code{"EN"} or
    #'   \code{"IEN"}.
    gvs_type = function(value) {
      if (!missing(value)) {
        .read_only(self, "gvs_type")
      }
      trex_gvs_get_gvs_type(private$ptr)
    },

    #' @field num_groups Number of groups M, supplied or found by the clustering.
    num_groups = function(value) {
      if (!missing(value)) {
        .read_only(self, "num_groups")
      }
      trex_gvs_get_max_clusters(private$ptr)
    },

    #' @field assigned_groups Integer vector of length \code{p} giving the group of each
    #'   variable, numbered from 1: the supplied groups, or the assignment of the
    #'   clustering.
    assigned_groups = function(value) {
      if (!missing(value)) {
        .read_only(self, "assigned_groups")
      }
      trex_gvs_get_groups(private$ptr)
    },

    #' @field group_labels Optional human-readable cluster names (length
    #'   \code{num_groups}), or an empty character vector when none were
    #'   supplied.
    group_labels = function(value) {
      if (!missing(value)) {
        .read_only(self, "group_labels")
      }
      trex_gvs_get_group_labels(private$ptr)
    },

    #' @field hc_linkage_used Origin of the groups: \code{"prior"} when they were
    #'   supplied, else the linkage of the clustering, \code{"single"},
    #'   \code{"complete"}, \code{"average"} or \code{"wpgma"}.
    hc_linkage_used = function(value) {
      if (!missing(value)) .read_only(self, "hc_linkage_used")
      trex_gvs_get_hc_method_used(private$ptr)
    }
  )
)


#' Construct a T-Rex+GVS selector
#'
#' @description Constructs an object of the class [TRexGVSSelector], whose page lists its methods
#'   and fields. The class name stays as the old way to construct it for one release:
#'   \code{TRexGVSSelector$new()} is deprecated and warns. It takes the arguments of 2.0.3,
#'   \code{(X, y, tFDR, seed, verbose, gvs_control)}, and writes \code{tFDR}, \code{seed} and \code{verbose} into a
#'   copy of the control.
#'
#' @param X Feature matrix in memory, or an \code{mmap_matrix}, the handle of a memory-mapped file.
#'   Both are bound without a copy. The selector standardizes the design in place, an R matrix as a
#'   memory-mapped one, and restores it when \code{select()} ends, up to rounding (pass \code{X + 0}
#'   to keep the bits). A memory-mapped design needs \code{"READ_WRITE"} mode for it. Under
#'   \code{scaling_mode = "NONE"} it writes nothing and \code{"READ_ONLY"} mode suffices.
#' @param y Response vector.
#' @param gvs_control A GVS control list from \code{\link{trex_gvs_control}()}: the target \code{tFDR},
#'   the settings of the algorithm and of the grouping, the \code{seed} and the output \code{verbose}.
#'   \code{NULL} (default) takes \code{trex_gvs_control()}. Its \code{solver_type} names the solver:
#'   "TENET" (default) or "TENET_AUG" for \code{gvs_type = "EN"}, "TIENET" (default) or "TIENET_AUG"
#'   for \code{gvs_type = "IEN"}.
#'
#' @return An object of the class [TRexGVSSelector].
#'
#' @examples
#' \donttest{
#' data(Gauss_data)
#' X <- Gauss_data$X
#' y <- Gauss_data$y
#' # lambda2 = 1 fixes the ridge weight, and without it the cross-validation chooses it
#' sel <- trex_gvs_selector(X, y, trex_gvs_control(tFDR = 0.1, gvs_type = "EN", lambda2 = 1,
#'                                                 verbose = FALSE))
#' sel$select()
#' sel$selected_indices
#' }
#'
#' @family T-Rex selectors and controls
#' @export
trex_gvs_selector <- function(X, y, gvs_control = NULL) {
  .owns_texts("TRexGVSSelector")
  .check_control_argument("gvs_control", gvs_control, "trex_gvs_control")
  .TRexGVSSelector$new(X, y, gvs_control = gvs_control)
}


#' @name trex_gvs_lambda2_power_rule
#'
#' @title The knee of the full lambda2 profile of the T-Rex+GVS selector
#'
#' @description Runs one selection of
#'   \code{\link{TRexGVSSelector}} per value of \code{grid} for
#'   \code{lambda2}, the ridge part of the elastic net or of the informed
#'   elastic net, with one seed, so the probes share their dummies and
#'   differ by the penalty weight alone. The pick is the smallest lambda2
#'   whose selection is within \code{knee_tolerance} selections of the largest
#'   (the knee of the profile). The result holds every probe's selection. The
#'   pick depends on y and lies outside the setting of a fixed lambda2, in
#'   which each probe aims to control the FDR. \code{\link{trex_tikhonov_lambda2_power_rule}} is the
#'   same rule on the Tikhonov selector.
#'
#' @param X Feature matrix (n x p) in memory, or an \code{mmap_matrix}, the
#'   handle of a memory-mapped file. Every probe normalizes it in place and
#'   hands it back, so \code{X} is unchanged on return and never copied. A
#'   memory-mapped design needs \code{"READ_WRITE"} mode for that, and
#'   \code{"READ_ONLY"} mode suffices under \code{scaling_mode = "NONE"}.
#' @param y Response vector (length n).
#' @param gvs_control A GVS control list from \code{\link{trex_gvs_control}()}. \code{NULL} (default)
#'   takes \code{trex_gvs_control()}. Its \code{lambda2} is replaced per probe, and everything else is
#'   shared by every probe: the target \code{tFDR}, the settings and the \code{seed}. A negative seed
#'   (the default -1) draws one seed for every probe, which the result reports. \code{verbose} prints
#'   one line per grid value, and the probes run quiet.
#' @param rule_control The grid and the knee from \code{\link{trex_lambda2_power_rule_control}()}.
#'   \code{NULL} (default) takes \code{trex_lambda2_power_rule_control()}.
#' @param ... Takes the call of 2.0.3, \code{(X, y, tFDR, gvs_control, control, seed, grid,
#'   knee_tolerance, verbose)}, for one release. It warns and runs with \code{tFDR}, \code{seed} and
#'   \code{verbose} in a copy of the control and \code{grid} and \code{knee_tolerance} in a copy of
#'   the rule control. Where the call leaves them out, it keeps the seed 0 of 2.0.3 for a control at
#'   its default seed and runs quiet. Beside a call of today, each of these arguments by name warns
#'   and goes into a copy of its control in the same way. The base control \code{control} of 2.0.3 is
#'   gone, so its base settings are arguments of \code{trex_gvs_control()}. \code{NULL}, its default,
#'   passes, and a control stops with an error that says so.
#'
#' @return A list of class \code{Lambda2PowerRuleResult}, as
#'   \code{\link{trex_tikhonov_lambda2_power_rule}} returns it: \code{lambda2} (the
#'   pick, on the working scale: supplied as \code{lambda2} it reproduces the
#'   selection), \code{index} (1-based, into \code{probes}), \code{selection} (the
#'   1-based selection at the pick), \code{grid_scale} (the factor between the
#'   supplied grid and the values the probes ran at, \code{n - 1} under
#'   \code{"ZSCORE"} and 1 otherwise), \code{seed} (the seed of every probe: the seed of the
#'   control, or the one drawn for a negative seed, which repeats the profile), \code{counts}
#'   (selection sizes per grid value), \code{probes} (one record of class \code{Lambda2Probe} per grid value,
#'   ascending and de-duplicated, with \code{lambda2}, \code{selected_indices},
#'   \code{T_stop} and \code{seconds}), \code{pick} (a record of class
#'   \code{Lambda2PickInfo} with \code{index}, \code{max_num_selected} and
#'   \code{num_ties}), the boundary flags \code{at_lower_end} and
#'   \code{at_upper_end} (the pick sits on the first or on the last grid value,
#'   and a pick on the last one asks for a wider grid) and \code{seconds}. The old
#'   element names \code{selected}, \code{grid}, \code{max_selected} and
#'   \code{n_ties} give their values for one release and warn.
#'
#' @examples
#' \donttest{
#' data(Gauss_data)
#' X <- Gauss_data$X
#' y <- Gauss_data$y
#' prof <- trex_gvs_lambda2_power_rule(X, y, trex_gvs_control(seed = 1, verbose = FALSE),
#'                                     trex_lambda2_power_rule_control(grid = c(0, 1, 10)))
#' prof$lambda2
#' prof$counts
#' }
#' @family T-Rex selectors and controls
#' @export
trex_gvs_lambda2_power_rule <- function(X, y, gvs_control = NULL, rule_control = NULL, ...) {
  .owns_texts("trex_gvs_lambda2_power_rule")
  dots <- list(...)
  if (.released_power_rule_call(gvs_control, dots)) {
    return(.run_released_call("trex_gvs_lambda2_power_rule", .released_gvs_power_rule, sys.call(),
                              parent.frame()))
  }
  controls <- .power_rule_controls("trex_gvs_lambda2_power_rule", "gvs_control", "trex_gvs_control",
                                   gvs_control, rule_control, dots)
  gvs_control <- controls$control
  rule_control <- controls$rule_control
  .check_gvs_solver(gvs_control)
  .check_gvs_groups(gvs_control, X)
  y <- .as_double_vector(y)
  if (inherits(X, "MemoryMappedMatrix")) {
    return(.r_positions(trex_gvs_lambda2_power_rule_mmap_impl(
      get_ptr(X), y, gvs_control, rule_control$grid, rule_control$knee_tolerance
    )))
  }
  X <- .as_double_matrix(X)
  .r_positions(trex_gvs_lambda2_power_rule_impl(X, y, gvs_control, rule_control$grid,
                                                rule_control$knee_tolerance))
}


# The call of 2.0.3 for one release, in its order: tFDR, seed and verbose go into a copy of the control,
# grid and knee_tolerance into the rule control. The base control of 2.0.3 is gone, and NULL, its
# default, passes. The seed 0 and the quiet run of 2.0.3 hold where the call and the control leave them.
.released_gvs_power_rule <- function(X, y, tFDR = NULL, gvs_control = NULL, control = NULL, seed = NULL,
                                     grid = NULL, knee_tolerance = NULL, verbose = NULL) {
  .owns_texts("trex_gvs_lambda2_power_rule")
  .gone_unless_null("trex_gvs_lambda2_power_rule()", "control", control,
                    .GONE_ARGUMENTS$trex_gvs_lambda2_power_rule[["control"]],
                    .OLD_CALL_SHAPES$trex_gvs_lambda2_power_rule[["old"]])
  if (is.null(gvs_control)) gvs_control <- trex_gvs_control()
  trex_gvs_lambda2_power_rule(X, y, .with_released_rule_fields(gvs_control, tFDR, seed, verbose),
                              trex_lambda2_power_rule_control(.first_given(grid, trex_default_lambda2_grid()),
                                                              .first_given(knee_tolerance, 1)))
}
