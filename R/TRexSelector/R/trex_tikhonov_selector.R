# Stop, because the Tikhonov selector and its power rule have no default control.
.tikhonov_control_required <- function() {
  .stop_text("tikhonov_control is required. Build it with trex_tikhonov_control(), which carries the ",
             "penalty matrix or the penalty structure.")
}

# The solver of the Tikhonov control, TIKNET, the one solver of the selector.
.check_tikhonov_solver <- function(tikhonov_control) {
  solver <- tikhonov_control$solver_type
  if (!identical(solver, "TIKNET")) {
    .stop_text("solver_type must be \"TIKNET\". Got: ", .shown(solver))
  }
  invisible(NULL)
}

# One group number per variable and the numbers 1 to M without gaps, checked with the name of the R
# argument. trex_tikhonov_control() checks the numbers as well, and this check takes a list changed by
# hand, whose numbers would reach the library minus 1.
.check_tikhonov_groups <- function(tikhonov_control, X) {
  groups <- tikhonov_control$prior_groups
  if (is.null(groups)) {
    return(invisible(NULL))
  }
  if (length(groups) != ncol(X)) {
    .stop_text("prior_groups must have one entry per predictor. Got: ", length(groups), " entries and ",
               ncol(X), " predictors.")
  }
  .check_group_numbers(groups, "prior_groups")
}


#' @name TRexTikhonovSelector
#'
#' @title T-Rex Selector with a General Tikhonov Penalty (T-Rex+Tikhonov)
#'
#' @description Variable selection that aims to control the FDR, with the penalty
#'   \code{(lambda2 / 2) * t(beta) \%*\% K \%*\% beta}, whose positive
#'   semi-definite matrix K carries the structure among the variables.
#'
#' @section The penalty:
#' \code{K = t(Gamma) \%*\% Gamma} (p x p) for a regularization operator Gamma,
#' see \code{\link{trex_gamma_to_K}}. Special cases:
#' \itemize{
#'   \item \code{K = I}: the ridge part of the elastic net.
#'   \item The group-mean matrix, with the block \code{J / p_m} for every
#'     group m of size \code{p_m} (J is the matrix of ones): the penalty of the
#'     informed elastic net of \code{\link{TRexGVSSelector}}.
#'   \item The centering matrix, with the block \code{I - J / p_m} for every
#'     group (\code{penalty_structure = "GROUP_CENTERING"},
#'     \code{\link{trex_build_group_centering_K}}): the members of a group
#'     share a coefficient.
#'   \item A banded matrix or a graph Laplacian: neighboring coefficients are
#'     smooth.
#' }
#'
#' @section The solver:
#' \code{"TIKNET"}, the homotopy solver, is the one solver of the selector. It
#' is the default of \code{solver_type} in \code{\link{trex_tikhonov_control}()},
#' and every other solver is refused.
#'
#' @section The dummies:
#' By default they are drawn per cluster of correlated variables, as in
#' \code{\link{TRexGVSSelector}} (\code{cluster_dummies}): the clusters are
#' \code{prior_groups}, or come from a hierarchical clustering of the
#' correlations (\code{corr_max}, \code{hc_linkage}). The field
#' \code{dummy_clusters} reports them. With an informed K, i.i.d. dummies would
#' be less competitive than correlated null variables, which deforms the
#' exchangeability the FDR calibration relies on. In the penalty every dummy
#' takes the place of the variable it was drawn for (folded coupling), so
#' dummies and null variables stay exchangeable for every K.
#'
#' @section L-loop strategies:
#' With cluster dummies the strategies \code{"STANDARD"}, \code{"HCONCAT"},
#' \code{"SKIPL"} and \code{"SEEDED"} of \code{\link{trex_control}()} are
#' supported, and \code{"SEEDED"} equals \code{"STANDARD"}.
#' \code{"PERMUTATION"} and \code{"PERMUTATION_SEEDED"} are refused, because a
#' row permutation destroys the covariance of the dummies within a cluster.
#' With \code{cluster_dummies = FALSE} the two run as well.
#'
#' @section lambda2:
#' A supplied value is used as it is. Otherwise \code{lambda2_method} of
#' \code{\link{trex_tikhonov_control}()} chooses it before the L-loop, on the
#' normalized data:
#' \itemize{
#'   \item \code{"PILOT_KNEE"} (default), the pilot rule. For every value of
#'     \code{pilot_grid}, \code{pilot_K} random experiments run with
#'     \code{L_0 = p} dummies to the stopping time \code{pilot_T}, on one set
#'     of dummies, and the variables ahead of the dummies in more than half of
#'     the experiments are counted (\code{pilot_statistic}). The pick is the
#'     knee of this profile, the smallest lambda2 whose count is within
#'     \code{pilot_knee_tolerance} of the largest. It costs about the length of
#'     the grid times \code{pilot_K} paths, a fraction of one selection per
#'     grid value. The pilot dummies come from a seed stream of their own, so
#'     the main run is a T-Rex run at a fixed lambda2 whose dummies do not
#'     depend on the pick. The pick itself depends on y and lies outside the
#'     setting of a fixed lambda2. In simulations the pick cost nothing
#'     under the global null and at most 0.02 of true positive rate against
#'     the best fixed value under the alternatives. The record is the field
#'     \code{lambda2_pilot}, and
#'     \code{\link{trex_tikhonov_lambda2_power_rule}()} runs the same rule on
#'     full selections.
#'   \item \code{"CV_1SE_IEN_CCD"} and \code{"CV_MIN_IEN_CCD"}:
#'     cross-validation with the lambda_1 path profiled out per lambda2
#'     candidate, well-posed for every p and n.
#'   \item \code{"CV_1SE_TIK_SVD"} and \code{"CV_MIN_TIK_SVD"}: analytic ridge
#'     cross-validation (lambda_1 = 0), exact for n > p and refused when the
#'     unpenalized null space interpolates the training folds.
#' }
#' The scale. A supplied \code{lambda2} refers to the scale of the
#' standardized columns: under \code{scaling_mode = "ZSCORE"} the columns have
#' the squared norm \code{n - 1}, so the same shrinkage needs the value times
#' \code{n - 1}. \code{pilot_grid} is stated for columns of unit norm, and the
#' pilot rule and the cross-validation rules apply the factor \code{n - 1}
#' themselves. Every rule reports its pick on the scale of a supplied value
#' (the field \code{lambda2_used}).
#'
#' @section A selector runs once:
#' \code{select()} and \code{run_pilot_only()} exclude each other, and neither
#' runs a second time. Construct a new selector to run again.
#'
#' @importFrom R6 R6Class
#'
#' @references
#' A. N. Tikhonov, "Solution of incorrectly formulated problems and the regularization method," Soviet Math.
#'   Dokl., vol. 4, pp. 1035–1038, 1963 (English translation of Dokl. Akad. Nauk SSSR 151 (1963), no. 3,
#'   501–504).
#'
#' Y. Park, L. Reichel, G. Rodriguez, and X. Yu, "Parameter determination for Tikhonov regularization problems
#'   in general form," J. Comput. Appl. Math., vol. 343, pp. 12–25, 2018, doi: 10.1016/j.cam.2018.04.049.
#'
#' A. J. Smola and R. Kondor, "Kernels and regularization on graphs," in Learning Theory and Kernel Machines
#'   (COLT/Kernel 2003), Lecture Notes in Artificial Intelligence vol. 2777, 2003, pp. 144–158,
#'   doi: 10.1007/978-3-540-45167-9_12.
#'
#' F. R. K. Chung, Spectral graph theory. CBMS Regional Conference Series in Mathematics, no. 92. American
#'   Mathematical Society, 1997.
#'
#' A. E. Hoerl and R. W. Kennard, "Ridge regression: Biased estimation for nonorthogonal problems,"
#'   Technometrics, vol. 42, no. 1, pp. 80–86, 2000, doi: 10.1080/00401706.2000.10485983 (Reprint of the 1970
#'   article in the Special 40th Anniversary Issue).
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
#' ctrl <- trex_tikhonov_control(tFDR = 0.1, tikhonov_K = diag(ncol(X)), lambda2 = 0.5,
#'                               verbose = FALSE)
#' sel <- trex_tikhonov_selector(X, y, ctrl)
#' sel$select()
#' sel$selected_indices
#' }
#' @family T-Rex selectors and controls
#' @export TRexTikhonovSelector
.TRexTikhonovSelector <- R6::R6Class("TRexTikhonovSelector",
  inherit = .TRexSelector,
  public = list(
    #' @description Create a new TRexTikhonovSelector object. Use \code{\link{trex_tikhonov_selector}()}, which calls
    #'   this constructor. \code{TRexTikhonovSelector$new()} is deprecated. For one release it takes the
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
    #' @param tikhonov_control A Tikhonov control list from
    #'   \code{\link{trex_tikhonov_control}()}, with the target \code{tFDR}, the \code{seed} and the
    #'   output \code{verbose}. Required, because it carries the penalty matrix \code{tikhonov_K} or
    #'   the penalty structure.
    initialize = function(X, y, tikhonov_control) {
      .owns_texts("TRexTikhonovSelector")
      if (missing(tikhonov_control)) {
        .tikhonov_control_required()
      }
      .check_tikhonov_solver(tikhonov_control)
      .check_tikhonov_groups(tikhonov_control, X)
      # A K of the Matrix package that is no dgCMatrix, set into the list after the control function
      if (!is.null(tikhonov_control$tikhonov_K)) {
        tikhonov_control$tikhonov_K <- .as_tikhonov_k(tikhonov_control$tikhonov_K)
      }

      if (inherits(X, "MemoryMappedMatrix")) {
        y <- .as_double_vector(y)
        private$refs <- list(X = X, y = y)
        private$ptr <- .r_positions(trex_tikhonov_mmap_create(get_ptr(X), y, tikhonov_control))
      } else {
        X <- .as_double_matrix(X)
        y <- .as_double_vector(y)
        private$refs <- list(X = X, y = y)
        private$ptr <- .r_positions(trex_tikhonov_create(X, y, tikhonov_control))
      }
    },

    #' @description The result of the run as a plain list of class \code{TRexTikhonovResult}: the fields of
    #'   \code{TRexResult} (see \code{\link{TRexSelector}}), those of the Tikhonov penalty,
    #'   \code{lambda2_used}, \code{lambda2_cv_diagnostics} and \code{lambda2_pilot}, and
    #'   \code{dummy_clusters}, in the order of the C++ library. Before \code{select()} it holds the empty
    #'   state.
    #' @return A list of class \code{TRexTikhonovResult}.
    get_result = function() {
      .record(c(private$result_fields(),
                list(lambda2_used = self$lambda2_used, lambda2_cv_diagnostics = self$lambda2_cv_diagnostics,
                     lambda2_pilot = self$lambda2_pilot, dummy_clusters = self$dummy_clusters)),
              "TRexTikhonovResult")
    },

    #' @description Run the T-Rex+Tikhonov selection. A selector runs once: a
    #'   second call is an error, and so is a call after
    #'   \code{run_pilot_only()}, see \code{\link{TRexSelector}}.
    select = function() {
      trex_tikhonov_select(private$ptr)
      invisible(self)
    },

    #' @description Run only the lambda2 pilot, without the selection. The
    #'   pilot builds the cluster model, runs the pilot experiments and picks
    #'   lambda2, and \code{X} is given back. It is for a caller who wants
    #'   the pick alone. It needs \code{lambda2 < 0} and
    #'   \code{lambda2_method = "PILOT_KNEE"} in \code{tikhonov_control} and is an
    #'   error otherwise. A selector runs once: after \code{run_pilot_only()}
    #'   a call of \code{select()} or of \code{run_pilot_only()} is an error,
    #'   and so is \code{run_pilot_only()} after \code{select()}.
    #' @return The record of the pilot, as the field \code{lambda2_pilot}
    #'   holds it afterwards.
    run_pilot_only = function() {
      .r_positions(trex_tikhonov_run_pilot_only(private$ptr))
    }
  ),
  active = list(
    #' @field lambda2_used The lambda2 the last run used: the supplied value,
    #'   or the pick of the pilot rule or of a cross-validation rule, on the
    #'   scale of a supplied value. \code{-1} before a run.
    lambda2_used = function(value) {
      if (!missing(value)) {
        .read_only(self, "lambda2_used")
      }
      trex_tikhonov_get_lambda2_used(private$ptr)
    },

    #' @field lambda2_cv_diagnostics Health record of the rule that chose
    #'   lambda2 in the last run: a list of class \code{Lambda2CVDiagnostics}
    #'   with \code{ran} (a cross-validation
    #'   rule or the pilot ran, \code{FALSE} when the value was supplied),
    #'   \code{seconds}, \code{num_profile_at_edge} (lambda2 values whose
    #'   profiled lambda_1 optimum sat on a truncation edge; 0 is healthy),
    #'   \code{support_cap} (-1 = disabled), \code{dfmax_ratio} (the
    #'   \code{cv_dfmax_ratio} the IEN rules were called with; 0 otherwise),
    #'   \code{low_dimensional}, and the fields of the boundary-pick guard,
    #'   \code{grid_index} and \code{grid_size}, \code{at_grid_edge},
    #'   \code{profile_at_edge}, \code{profile_at_support_cap} and
    #'   \code{boundary_pick} (see \code{\link{TRexGVSSelector}}). The
    #'   cross-validation rules warn once on a boundary pick and return it
    #'   unchanged. The pilot rule leaves the guard fields at their defaults.
    lambda2_cv_diagnostics = function(value) {
      if (!missing(value)) {
        .read_only(self, "lambda2_cv_diagnostics")
      }
      trex_tikhonov_get_lambda2_cv_diagnostics(private$ptr)
    },

    #' @field lambda2_pilot Record of the lambda2 pilot of the last
    #'   \code{select()} or \code{run_pilot_only()}, a list of class
    #'   \code{Lambda2PilotResult}:
    #'   \describe{
    #'     \item{\code{ran}}{A pilot ran. \code{FALSE}: lambda2 came from the
    #'       caller or from a cross-validation rule.}
    #'     \item{\code{grid}}{The lambda2 values the pilot ran at, ascending
    #'       and without duplicates: \code{pilot_grid} times \code{grid_scale}.}
    #'     \item{\code{grid_scale}}{The factor between \code{pilot_grid} and
    #'       \code{grid}: \code{n - 1} under \code{scaling_mode = "ZSCORE"}, 1
    #'       otherwise.}
    #'     \item{\code{counts}}{The count the pick was read off, per grid
    #'       value: the count of \code{pilot_statistic}.}
    #'     \item{\code{curve_majority}}{The majority count per grid value (row)
    #'       and pilot stopping time 1 to \code{T_pilot} (column).}
    #'     \item{\code{curve_soft}}{The mean number of variables ahead of the
    #'       t-th dummy, per grid value (row) and t (column). A diagnostic.}
    #'     \item{\code{calibrated}}{The calibrated pilot selection count per
    #'       grid value.}
    #'     \item{\code{group_majority}}{The group-majority count per grid
    #'       value: the members ahead, summed over the groups that reach
    #'       \code{pilot_group_fraction}. Zeros without \code{prior_groups}.}
    #'     \item{\code{groups_qualifying}}{The number of groups that reach
    #'       \code{pilot_group_fraction}, per grid value. Zeros without
    #'       \code{prior_groups}.}
    #'     \item{\code{probe_seconds}}{Wall-clock seconds per grid value.}
    #'     \item{\code{index}}{Index of the pick into \code{grid}, counted
    #'       from 1.}
    #'     \item{\code{lambda2}}{The picked lambda2, \code{grid[index]}, on
    #'       the working scale.}
    #'     \item{\code{pick}}{A record of class \code{Lambda2PickInfo} with
    #'       \code{index}, \code{max_num_selected} (the largest count on the
    #'       grid) and \code{num_ties} (grid values within the tolerance of
    #'       the largest count).}
    #'     \item{\code{at_lower_end}}{The pick sits on the first grid value.}
    #'     \item{\code{at_upper_end}}{The pick sits on the last grid value:
    #'       widen the grid before trusting it.}
    #'     \item{\code{K_pilot}}{Pilot experiments per grid value that ran:
    #'       \code{pilot_K}, capped at \code{K}.}
    #'     \item{\code{T_pilot}}{Stopping time of the pilot paths that was
    #'       used: \code{pilot_T}, capped at \code{min(L_0, ceiling(n / 2))}.}
    #'     \item{\code{L_0}}{Number of pilot dummies, \code{pilot_dummy_multiplier}
    #'       times p.}
    #'     \item{\code{dummy_tag}}{Seed tag under which the pilot dummies were
    #'       drawn.}
    #'     \item{\code{seconds}}{Wall-clock seconds of the whole pilot.}
    #'   }
    #'   The old element names \code{max_selected} and \code{n_ties} give their
    #'   values for one release and warn.
    lambda2_pilot = function(value) {
      if (!missing(value)) {
        .read_only(self, "lambda2_pilot")
      }
      trex_tikhonov_get_lambda2_pilot_result(private$ptr)
    },

    #' @field dummy_clusters The clusters the dummies of the last run were
    #'   drawn for, a list of class \code{DummyClusters} with the names of the
    #'   fields of \code{\link{TRexGVSSelector}}: \code{assigned_groups} (the
    #'   cluster of each variable, numbered from 1), \code{num_groups} (their
    #'   number M) and \code{hc_linkage_used} (\code{"prior"} when \code{prior_groups} was
    #'   supplied, else the linkage of the clustering). Before a run and with
    #'   \code{cluster_dummies = FALSE} the record is empty: no groups, 0 and
    #'   \code{""}.
    dummy_clusters = function(value) {
      if (!missing(value)) {
        .read_only(self, "dummy_clusters")
      }
      trex_tikhonov_get_dummy_clusters(private$ptr)
    }
  )
)


#' Construct a T-Rex+Tikhonov selector
#'
#' @description Constructs an object of the class [TRexTikhonovSelector], whose page lists its
#'   methods and fields. The class name stays as the old way to construct it for one release:
#'   \code{TRexTikhonovSelector$new()} is deprecated and warns. It takes the arguments of 2.0.3,
#'   \code{(X, y, tFDR, seed, verbose, tik_control)}, and writes \code{tFDR}, \code{seed} and
#'   \code{verbose} into a copy of the control.
#'
#' @param X Feature matrix in memory, or an \code{mmap_matrix}, the handle of a memory-mapped file.
#'   Both are bound without a copy. The selector standardizes the design in place, an R matrix as a
#'   memory-mapped one, and restores it when \code{select()} ends, up to rounding (pass \code{X + 0}
#'   to keep the bits). A memory-mapped design needs \code{"READ_WRITE"} mode for it. Under
#'   \code{scaling_mode = "NONE"} it writes nothing and \code{"READ_ONLY"} mode suffices.
#' @param y Response vector.
#' @param tikhonov_control A Tikhonov control list from \code{\link{trex_tikhonov_control}()}: the
#'   target \code{tFDR}, the penalty matrix \code{tikhonov_K} or the penalty structure, the settings of
#'   the algorithm, the \code{seed} and the output \code{verbose}. Required, because it carries the
#'   penalty.
#'
#' @return An object of the class [TRexTikhonovSelector].
#'
#' @examples
#' \donttest{
#' data(Gauss_data)
#' X <- Gauss_data$X
#' y <- Gauss_data$y
#' ctrl <- trex_tikhonov_control(tFDR = 0.1, tikhonov_K = diag(ncol(X)), lambda2 = 0.5,
#'                               verbose = FALSE)
#' sel <- trex_tikhonov_selector(X, y, ctrl)
#' sel$select()
#' sel$selected_indices
#' }
#'
#' @family T-Rex selectors and controls
#' @export
trex_tikhonov_selector <- function(X, y, tikhonov_control) {
  .owns_texts("TRexTikhonovSelector")
  if (missing(tikhonov_control) || is.null(tikhonov_control)) {
    .tikhonov_control_required()
  }
  .check_control_argument("tikhonov_control", tikhonov_control, "trex_tikhonov_control")
  .TRexTikhonovSelector$new(X, y, tikhonov_control = tikhonov_control)
}


#' @name trex_tikhonov_lambda2_power_rule
#'
#' @title The knee of the full lambda2 profile of the T-Rex+Tikhonov selector
#'
#' @description Runs one selection of
#'   \code{\link{TRexTikhonovSelector}} per value of \code{grid} with one
#'   seed, so the probes share their dummies and differ by the penalty weight
#'   alone, and picks the smallest lambda2 whose selection is within
#'   \code{knee_tolerance} selections of the largest (the knee of the profile).
#'   This is the reference rule behind the default
#'   \code{lambda2_method = "PILOT_KNEE"} of
#'   \code{\link{trex_tikhonov_control}}, which reads the same knee off a few
#'   random experiments per grid value at a fraction of the cost. The full
#'   profile costs one selection per grid value and returns every probe's
#'   selection. The pick depends on y and lies outside the setting of a fixed
#'   lambda2, in which each probe aims to control the FDR.
#'   \code{\link{trex_gvs_lambda2_power_rule}} is the same rule on the
#'   T-Rex+GVS selector.
#'
#' @param X Feature matrix (n x p) in memory, or an \code{mmap_matrix}, the
#'   handle of a memory-mapped file. Every probe normalizes it in place and
#'   hands it back, so \code{X} is unchanged on return and never copied. A
#'   memory-mapped design needs \code{"READ_WRITE"} mode for that, and
#'   \code{"READ_ONLY"} mode suffices under \code{scaling_mode = "NONE"}.
#' @param y Response vector (length n).
#' @param tikhonov_control A Tikhonov control list from \code{\link{trex_tikhonov_control}()}. Its
#'   \code{lambda2} is replaced per probe, and everything else is shared by every probe: the target
#'   \code{tFDR}, the penalty, the settings and the \code{seed}. A negative seed (the default -1)
#'   draws one seed for every probe, which the result reports. \code{verbose} prints one line per grid
#'   value, and the probes run quiet.
#' @param rule_control The grid and the knee from \code{\link{trex_lambda2_power_rule_control}()}.
#'   \code{NULL} (default) takes \code{trex_lambda2_power_rule_control()}.
#' @param ... Takes the call of 2.0.3, \code{(X, y, tFDR, tik_control, control, seed, grid,
#'   knee_tolerance, verbose)}, for one release. It warns and runs with \code{tFDR}, \code{seed} and
#'   \code{verbose} in a copy of the control and \code{grid} and \code{knee_tolerance} in a copy of
#'   the rule control. Where the call leaves them out, it keeps the seed 0 of 2.0.3 for a control at
#'   its default seed and runs quiet. Beside a call of today, each of these arguments by name warns
#'   and goes into a copy of its control in the same way. The base control \code{control} of 2.0.3 is
#'   gone, so its base settings are arguments of \code{trex_tikhonov_control()}. \code{NULL}, its
#'   default, passes, and a control stops with an error that says so.
#'
#' @return A list of class \code{Lambda2PowerRuleResult}, with the names of the C++
#'   library and the Python package:
#'   \describe{
#'     \item{\code{lambda2}}{The pick, on the working scale of the runs.
#'       Supplied as \code{lambda2}, it reproduces the selection at the pick.}
#'     \item{\code{index}}{Index of the pick into \code{probes}, counted from 1.}
#'     \item{\code{selection}}{The selection at the pick (indices from 1,
#'       ascending).}
#'     \item{\code{grid_scale}}{The factor between the supplied grid and the
#'       values the probes ran at: \code{n - 1} under
#'       \code{scaling_mode = "ZSCORE"}, 1 otherwise.}
#'     \item{\code{seed}}{The seed of every probe: the seed of the control, or the one drawn for a
#'       negative seed. A control with this seed repeats the profile.}
#'     \item{\code{counts}}{The selection sizes per grid value.}
#'     \item{\code{probes}}{One record of class \code{Lambda2Probe} per grid
#'       value, ascending and without duplicates, with \code{lambda2} (the
#'       supplied value times \code{grid_scale}), \code{selected_indices},
#'       \code{T_stop} (the stopping time of the run) and \code{seconds}.}
#'     \item{\code{pick}}{A record of class \code{Lambda2PickInfo} with
#'       \code{index}, \code{max_num_selected} (the largest selection on the
#'       grid) and \code{num_ties} (grid values within the tolerance of the
#'       largest selection).}
#'     \item{\code{at_lower_end}}{The pick sits on the first grid value.}
#'     \item{\code{at_upper_end}}{The pick sits on the last grid value, a
#'       boundary solution: widen the grid before trusting it.}
#'     \item{\code{seconds}}{Wall-clock seconds of the whole profile.}
#'   }
#'   The old element names \code{selected}, \code{grid}, \code{max_selected} and
#'   \code{n_ties} give their values for one release and warn.
#'
#' @examples
#' \donttest{
#' data(Gauss_data)
#' X <- Gauss_data$X
#' y <- Gauss_data$y
#' ctrl <- trex_tikhonov_control(tikhonov_K = diag(ncol(X)), seed = 1, verbose = FALSE)
#' prof <- trex_tikhonov_lambda2_power_rule(X, y, ctrl,
#'                                          trex_lambda2_power_rule_control(grid = c(0, 1, 10)))
#' prof$lambda2
#' prof$counts
#' }
#' @family T-Rex selectors and controls
#' @export
trex_tikhonov_lambda2_power_rule <- function(X, y, tikhonov_control, rule_control = NULL, ...) {
  .owns_texts("trex_tikhonov_lambda2_power_rule")
  dots <- list(...)
  if (.released_power_rule_call(if (missing(tikhonov_control)) NULL else tikhonov_control, dots)) {
    return(.run_released_call("trex_tikhonov_lambda2_power_rule", .released_tikhonov_power_rule, sys.call(),
                              parent.frame()))
  }
  if (missing(tikhonov_control) || is.null(tikhonov_control)) {
    .tikhonov_control_required()
  }
  controls <- .power_rule_controls("trex_tikhonov_lambda2_power_rule", "tikhonov_control", "trex_tikhonov_control",
                                   tikhonov_control, rule_control, dots)
  tikhonov_control <- controls$control
  rule_control <- controls$rule_control
  if (!is.null(tikhonov_control$tikhonov_K)) {
    tikhonov_control$tikhonov_K <- .as_tikhonov_k(tikhonov_control$tikhonov_K)
  }
  .check_tikhonov_solver(tikhonov_control)
  .check_tikhonov_groups(tikhonov_control, X)
  y <- .as_double_vector(y)
  if (inherits(X, "MemoryMappedMatrix")) {
    return(.r_positions(trex_tikhonov_lambda2_power_rule_mmap_impl(
      get_ptr(X), y, tikhonov_control, rule_control$grid, rule_control$knee_tolerance
    )))
  }
  X <- .as_double_matrix(X)
  .r_positions(trex_tikhonov_lambda2_power_rule_impl(X, y, tikhonov_control, rule_control$grid,
                                                     rule_control$knee_tolerance))
}


# The call of 2.0.3 for one release, in its order with its name tik_control: tFDR, seed and verbose go
# into a copy of the control, grid and knee_tolerance into the rule control. The base control of 2.0.3
# is gone, and NULL, its default, passes. The seed 0 and the quiet run of 2.0.3 hold where the call
# and the control leave them.
.released_tikhonov_power_rule <- function(X, y, tFDR = NULL, tik_control = NULL, control = NULL, seed = NULL,
                                          grid = NULL, knee_tolerance = NULL, verbose = NULL) {
  .owns_texts("trex_tikhonov_lambda2_power_rule")
  .gone_unless_null("trex_tikhonov_lambda2_power_rule()", "control", control,
                    .GONE_ARGUMENTS$trex_tikhonov_lambda2_power_rule[["control"]],
                    .OLD_CALL_SHAPES$trex_tikhonov_lambda2_power_rule[["old"]])
  if (is.null(tik_control)) {
    .tikhonov_control_required()
  }
  trex_tikhonov_lambda2_power_rule(X, y, .with_released_rule_fields(tik_control, tFDR, seed, verbose),
                                   trex_lambda2_power_rule_control(.first_given(grid, trex_default_lambda2_grid()),
                                                                   .first_given(knee_tolerance, 1)))
}


#' @name trex_lambda2_power_rule_control
#'
#' @title The grid and the knee of the lambda2 power rules
#'
#' @description Builds the rule control of \code{\link{trex_gvs_lambda2_power_rule}()} and
#'   \code{\link{trex_tikhonov_lambda2_power_rule}()}. The control of the selector, their other input,
#'   holds everything the probes share.
#'
#' @param grid lambda2 candidates, stated for columns of unit norm, sorted and de-duplicated by the
#'   rule. The default is the grid of the pilot rule, \code{\link{trex_default_lambda2_grid}()}: 0, 1,
#'   3, 10, 30, 100, 300, 1000, 3000. Under \code{scaling_mode = "ZSCORE"} the probes run at these
#'   values times \code{n - 1}, as the pilot rule does. Keep 0 on the grid so that "no penalty" is an
#'   admissible answer. The value 0 is the T-Rex with the lasso.
#' @param knee_tolerance Selections below the largest count that still count as "on the plateau"
#'   (default: 1). \code{0} reads the largest selection, ties toward the smallest lambda2.
#'
#' @return A named list with \code{grid} and \code{knee_tolerance}.
#'
#' @examples
#' trex_lambda2_power_rule_control()
#' trex_lambda2_power_rule_control(grid = c(0, 1, 10), knee_tolerance = 0)
#'
#' @family T-Rex selectors and controls
#' @export
trex_lambda2_power_rule_control <- function(grid = trex_default_lambda2_grid(), knee_tolerance = 1) {
  .owns_texts("trex_lambda2_power_rule_control")
  if (!is.numeric(grid) || length(grid) == 0 || any(!is.finite(grid)) || any(grid < 0)) {
    .stop_text("grid must be a non-empty vector of finite values >= 0.")
  }
  if (!is.numeric(knee_tolerance) || length(knee_tolerance) != 1 || !is.finite(knee_tolerance) ||
      knee_tolerance < 0) {
    .stop_text("knee_tolerance must be a single number >= 0. Got: ", .shown(knee_tolerance))
  }
  list(grid = as.numeric(grid), knee_tolerance = as.numeric(knee_tolerance))
}


#' @name trex_default_lambda2_grid
#'
#' @title The default lambda2 grid of the pilot rule and of the power rules
#'
#' @description Returns the grid that the C++ core holds once: 0, 1, 3, 10, 30,
#'   100, 300, 1000, 3000. It is the default of \code{pilot_grid} in
#'   \code{\link{trex_tikhonov_control}} and of \code{grid} in
#'   \code{\link{trex_tikhonov_lambda2_power_rule}} and
#'   \code{\link{trex_gvs_lambda2_power_rule}}. The values are stated for
#'   columns of unit norm.
#'
#' @return A numeric vector, ascending.
#'
#' @examples
#' trex_default_lambda2_grid()
#'
#' @family T-Rex selectors and controls
#' @export
trex_default_lambda2_grid <- function() {
  trex_default_lambda2_grid_impl()
}


#' @name trex_gamma_to_K
#'
#' @title Build a Tikhonov penalty matrix K from an operator Gamma
#'
#' @description Computes \code{K = t(Gamma) \%*\% Gamma} (pruned and
#'   compressed) for use as \code{tikhonov_K} in
#'   \code{\link{trex_tikhonov_control}}. For example, a first-difference
#'   Gamma yields the smoothness-encoding graph Laplacian of a chain.
#'   \code{trex_gamma_to_k()} is the old name of this function. It is deprecated, warns and calls
#'   \code{trex_gamma_to_K()}.
#'
#' @param gamma Regularization operator (m x p): a base \code{matrix} or a
#'   sparse \code{Matrix::dgCMatrix}.
#'
#' @return A sparse \code{Matrix::dgCMatrix} (p x p). Requires the Matrix
#'   package (Suggests) for the sparse return class.
#'
#' @examples
#' # First-difference operator over 5 variables -> chain Laplacian
#' if (requireNamespace("Matrix", quietly = TRUE)) {
#'   p <- 5
#'   gamma <- diff(diag(p))
#'   K <- trex_gamma_to_K(gamma)
#' }
#'
#' @aliases trex_gamma_to_k
#' @family T-Rex selectors and controls
#' @export trex_gamma_to_K trex_gamma_to_k
trex_gamma_to_K <- function(gamma) {
  .owns_texts("trex_gamma_to_K")
  if (!requireNamespace("Matrix", quietly = TRUE)) {
    .stop_text("the result is a sparse Matrix::dgCMatrix, so the package Matrix must be installed.")
  }
  trex_tikhonov_gamma_to_k(gamma)
}


#' @name trex_build_group_centering_K
#'
#' @title Build the centering penalty matrix of a group assignment
#'
#' @description Computes the block-diagonal matrix
#'   \code{K = blockdiag(I - J / p_m)} over the groups, with \code{p_m} the
#'   size of group m and J the matrix of ones: the penalty under which the
#'   members of a group share a coefficient. It is the matrix that
#'   \code{penalty_structure = "GROUP_CENTERING"} of
#'   \code{\link{trex_tikhonov_control}} stands for, so a selector with that
#'   structure needs the groups alone. A group with one member contributes
#'   nothing.
#'   \code{trex_build_group_centering_k()} is the old name of this function. It is deprecated, warns and calls
#'   \code{trex_build_group_centering_K()}.
#'
#' @param prior_groups Integer vector with the group of each variable,
#'   numbered 1 to M without gaps (length p).
#'
#' @return A sparse \code{Matrix::dgCMatrix} (p x p). Requires the Matrix
#'   package (Suggests) for the sparse return class.
#'
#' @examples
#' if (requireNamespace("Matrix", quietly = TRUE)) {
#'   K <- trex_build_group_centering_K(rep(1:2, each = 3))
#' }
#'
#' @aliases trex_build_group_centering_k
#' @family T-Rex selectors and controls
#' @export trex_build_group_centering_K trex_build_group_centering_k
trex_build_group_centering_K <- function(prior_groups) {
  .owns_texts("trex_build_group_centering_K")
  if (!requireNamespace("Matrix", quietly = TRUE)) {
    .stop_text("the result is a sparse Matrix::dgCMatrix, so the package Matrix must be installed.")
  }
  .check_group_numbers(prior_groups, "prior_groups")
  trex_tikhonov_group_centering_k(as.integer(prior_groups))
}
