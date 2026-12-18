# =========================================================================
# trex_selector.R - TRexSelector class definition
# =========================================================================

#' @name TRexSelector
#'
#' @title T-Rex Selector
#'
#' @description Variable selection algorithm that aims to control the FDR.
#'
#' @importFrom R6 R6Class
#'
#' @references
#' J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
#'   high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
#'   Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
#'
#' @examples
#' \donttest{
#' data(Gauss_data)
#' X <- Gauss_data$X
#' y <- Gauss_data$y
#' sel <- trex_selector(X, y, trex_control(tFDR = 0.1, verbose = FALSE))
#' sel$select()
#' sel$selected_indices
#' }
#' @family T-Rex selectors and controls
#' @field L The old name of \code{dummy_multiplier_L}, deprecated. It warns and gives the new field.
#' @field fdp_hat_mat The old name of \code{FDP_hat_mat}, deprecated. It warns and gives the new field.
#' @field phi_mat The old name of \code{Phi_mat}, deprecated. It warns and gives the new field.
#' @field r_mat The old name of \code{R_mat}, deprecated. It warns and gives the new field.
#' @field phi_prime The old name of \code{Phi_prime}, deprecated. It warns and gives the new field.
#' @field x_means The old name of \code{X_means}, deprecated. It warns and gives the new field.
#' @field x_l2_norms The old name of \code{X_scales}, deprecated. It warns and gives the new field.
#' @field max_num_dummies The old name of \code{max_dummy_multiplier}, deprecated. It warns and gives the new field.
#' @field max_T_stop The old name of \code{use_max_T_stop}, deprecated. It warns and gives the new field.
#' @field stagnation_check The old name of \code{tloop_stagnation_stop}, deprecated. It warns and gives the new field.
#' @export TRexSelector
.TRexSelector <- R6::R6Class("TRexSelector",
  public = list(
    #' @description Create a new TRexSelector object. Use \code{\link{trex_selector}()}, which calls
    #'   this constructor. \code{TRexSelector$new()} is deprecated. For one release it takes the
    #'   arguments of 2.0.3, such as \code{tFDR} and \code{seed}, and warns.
    #' @param X Feature matrix in memory, or an \code{mmap_matrix}, the handle
    #'   of a memory-mapped file. A numeric matrix of type double and a
    #'   memory-mapped file are bound without a copy. Any other matrix or a data
    #'   frame is converted first, which is a copy. The selector standardizes
    #'   the design in place, an R matrix as a memory-mapped one, and restores
    #'   it when \code{select()} ends, up to rounding (pass \code{X + 0} to keep
    #'   the bits). A memory-mapped design needs \code{"READ_WRITE"} mode for
    #'   it. Under \code{scaling_mode = "NONE"} it writes nothing and
    #'   \code{"READ_ONLY"} mode suffices.
    #' @param y Response vector. The selector works on a copy of it.
    #' @param trex_control A control list from \code{\link{trex_control}()}, with the target
    #'   \code{tFDR}, the \code{seed} and the output \code{verbose}. \code{NULL} (default) takes
    #'   \code{trex_control()}.
    initialize = function(X, y, trex_control = NULL) {
      .owns_texts("TRexSelector")
      # The argument is NULL here, so the call finds the function trex_control()
      if (is.null(trex_control)) trex_control <- trex_control()

      if (inherits(X, "MemoryMappedMatrix")) {
        y <- .as_double_vector(y)
        private$refs <- list(X = X, y = y)
        private$ptr <- .r_positions(trex_selector_mmap_create(get_ptr(X), y, trex_control))
      } else {
        X <- .as_double_matrix(X)
        y <- .as_double_vector(y)
        private$refs <- list(X = X, y = y)
        private$ptr <- .r_positions(trex_selector_create(X, y, trex_control))
      }
    },

    #' @description Give \code{X} back before \code{select()}: undo the
    #'   in-place normalization applied at construction and release the
    #'   buffer claim (idempotent; a no-op after \code{select()}, which
    #'   restores \code{X} itself). A restored selector cannot run:
    #'   \code{select()} then errors, construct a new one. Without it, an
    #'   unselected selector gives \code{X} back only when it is
    #'   garbage-collected.
    #' @return Invisibly returns \code{self}.
    restore = function() {
      trex_selector_restore(private$ptr)
      invisible(self)
    },

    #' @description The result of the run as a plain list of class \code{TRexResult}, with the
    #'   fields of the result of the C++ library in their order: \code{selected_var},
    #'   \code{selected_indices} (1-based), \code{v_thresh}, \code{R_mat}, \code{T_stop}, \code{T_star},
    #'   \code{num_dummies},
    #'   \code{dummy_multiplier_L}, \code{FDP_hat_mat}, \code{Phi_mat}, \code{Phi_prime},
    #'   \code{voting_grid}, \code{mean_FDP_hat} and \code{sd_FDP_hat}. It is assembled from the
    #'   fields at every call and holds no pointer, so it survives \code{saveRDS()} and the return
    #'   from a parallel worker. Before \code{select()} the matrices are empty, \code{T_stop} and
    #'   \code{T_star} are 0, and \code{mean_FDP_hat} and \code{sd_FDP_hat} are \code{NaN}.
    #' @return A list of class \code{TRexResult}.
    get_result = function() {
      .record(private$result_fields(), "TRexResult")
    },

    #' @description Whether \code{select()} can still run. A selector runs once.
    #' @return \code{TRUE} before a run. \code{FALSE} after \code{select()}, also one that
    #'   ended with an error, and after \code{restore()} gave \code{X} back. For T-Rex+Tikhonov also
    #'   \code{FALSE} after \code{run_pilot_only()}.
    can_select = function() {
      trex_selector_can_select(private$ptr)
    },

    #' @description Run the TRexSelector algorithm. A selector runs once:
    #'   \code{select()} gives \code{X} back when it ends, so a second call
    #'   is an error instead of a run on a design that is no longer
    #'   standardized. Construct a new selector to run again. The fields keep
    #'   the results of the run. A \code{select()} that ends with an error
    #'   gives \code{X} back at once (original scale) and retires the
    #'   selector as well.
    #'
    #'   The T-loop raises the stopping time until the FDP estimate at the
    #'   highest voting level exceeds \code{tFDR}, or until its bound or the
    #'   stagnation stop ends it, and \code{T_stop} is where it stopped. The
    #'   selection is the cell with the largest number of
    #'   selected variables among the stopping times 1 to \code{T_stop - 1}
    #'   (the stopping time 1 for \code{T_stop = 1}) and the voting levels
    #'   whose FDP estimate does not exceed \code{tFDR}. Among equal counts
    #'   the highest voting level wins, then the latest stopping time. The
    #'   stopping time of the selection is therefore below \code{T_stop},
    #'   mostly by one and sometimes by more.
    #'
    #'   After the selection a jackknife over the K random experiments gives
    #'   \code{mean_FDP_hat} and \code{sd_FDP_hat}: each experiment is left out
    #'   once, and the FDP estimate of the selected cell is formed again from
    #'   the others with the selection held. The step reads the outcomes of
    #'   the experiments and changes no other result.
    #' @return invisible(self)
    select = function() {
      trex_selector_select(private$ptr)
      invisible(self)
    }
  ),
  active = list(
    #' @field .ptr Get internal pointer.
    .ptr = function(value) {
      if (!missing(value)) .read_only(self, ".ptr")
      private$ptr
    },

    #' @field .ptr_X internal proxy for data size
    .ptr_X = function(value) {
      if (!missing(value)) .read_only(self, ".ptr_X")
      private$refs$X
    },

    #' @field selected_var Logical vector indicating which variables were selected.
    selected_var = function(value) {
      if (!missing(value)) .read_only(self, "selected_var")
      trex_selector_get_selected_var(private$ptr)
    },

    #' @field selected_indices Integer vector of selected 1-based indices.
    selected_indices = function(value) {
      if (!missing(value)) .read_only(self, "selected_indices")
      trex_selector_get_selected_indices(private$ptr)
    },

    #' @field v_thresh The chosen voting threshold.
    v_thresh = function(value) {
      if (!missing(value)) .read_only(self, "v_thresh")
      trex_selector_get_voting_threshold(private$ptr)
    },

    #' @field T_stop Stopping time: the number of included dummies at which
    #'   the T-loop stopped, so the random experiments ran until \code{T_stop}
    #'   dummies were included. For \code{T_stop > 1} it is not the stopping
    #'   time of the selection, which is \code{T_star}.
    T_stop = function(value) {
      if (!missing(value)) .read_only(self, "T_stop")
      trex_selector_get_t_stop(private$ptr)
    },

    #' @field T_star Stopping time of the selection: the selected variables are those whose
    #'   relative occurrence at \code{T_star} dummies exceeds \code{v_thresh}. It is the
    #'   stopping time of the cell (v*, T*) that the calibration picks, between 1 and
    #'   \code{max(T_stop - 1, 1)}, mostly \code{T_stop - 1} and sometimes an earlier one (see
    #'   \code{select()}). 0 before \code{select()} and when no cell satisfies the FDP
    #'   constraint: the selection is then empty and \code{v_thresh} is 1.
    T_star = function(value) {
      if (!missing(value)) .read_only(self, "T_star")
      trex_selector_get_t_star(private$ptr)
    },

    #' @field dummy_multiplier_L Calibrated dummy multiplier L (the selector uses
    #'   L * p dummies).
    dummy_multiplier_L = function(value) {
      if (!missing(value)) .read_only(self, "dummy_multiplier_L")
      trex_selector_get_dummy_multiplier_l(private$ptr)
    },

    #' @field voting_grid Voting levels 0.5, 0.5 + 1/K, ... up to the last level below 1
    #'   (1 - 1/K for an even K) that the selection searches.
    voting_grid = function(value) {
      if (!missing(value)) .read_only(self, "voting_grid")
      trex_selector_get_voting_grid(private$ptr)
    },

    #' @field FDP_hat_mat Estimated false discovery proportion per T step
    #'   (rows) and voting level (columns).
    FDP_hat_mat = function(value) {
      if (!missing(value)) .read_only(self, "FDP_hat_mat")
      trex_selector_get_fdp_hat_mat(private$ptr)
    },

    #' @field Phi_mat Relative occurrences of the original variables over
    #'   the K random experiments after each T step (rows).
    Phi_mat = function(value) {
      if (!missing(value)) .read_only(self, "Phi_mat")
      trex_selector_get_phi_mat(private$ptr)
    },

    #' @field R_mat Number of selected variables per stopping time (rows) and
    #'   voting level (columns). It has \code{T_stop - 1} rows, the stopping
    #'   time \code{T_stop} is not part of it, and one row for
    #'   \code{T_stop = 1}.
    R_mat = function(value) {
      if (!missing(value)) .read_only(self, "R_mat")
      trex_selector_get_r_mat(private$ptr)
    },

    #' @field Phi_prime Calibrated relative occurrences used by the FDP
    #'   estimate (length p), at most 1 and possibly negative.
    Phi_prime = function(value) {
      if (!missing(value)) .read_only(self, "Phi_prime")
      trex_selector_get_phi_prime(private$ptr)
    },

    #' @field mean_FDP_hat Mean of the FDP estimate of the selection over the K random
    #'   experiments: the mean of the K jackknife pseudo-values at the cell (\code{v_thresh},
    #'   \code{T_star}), cut to \code{[0, 1]}. Each pseudo-value leaves one experiment out and keeps the
    #'   selection of the run. 0 for an empty selection. It is no part of the selection rule and
    #'   can lie above \code{tFDR}. \code{NaN} before \code{select()} and in a selector that does
    #'   not compute it, which is T-Rex+Screening (see \code{\link{TRexScreeningSelector}}).
    mean_FDP_hat = function(value) {
      if (!missing(value)) .read_only(self, "mean_FDP_hat")
      trex_selector_get_mean_fdp_hat(private$ptr)
    },

    #' @field sd_FDP_hat Standard error of the FDP estimate of the selection with respect to the
    #'   K random experiments: the standard deviation of the pseudo-values over \code{sqrt(K)}.
    #'   It describes the influence of the dummies on the estimate and carries no confidence
    #'   level. It rests on K - 1 degrees of freedom. Under the permutation strategies of the
    #'   L-loop the experiments share one base matrix, and it covers the permutations only.
    #'   It is 0 when no left-out experiment moves the estimate, also for a selection that is
    #'   not empty. 0 for an empty selection, and \code{NaN} as \code{mean_FDP_hat}.
    sd_FDP_hat = function(value) {
      if (!missing(value)) .read_only(self, "sd_FDP_hat")
      trex_selector_get_sd_fdp_hat(private$ptr)
    },

    #' @field X_means Column means of \code{X} that the selector subtracted
    #'   (zeros under \code{scaling_mode = "NONE"}).
    X_means = function(value) {
      if (!missing(value)) .read_only(self, "X_means")
      trex_selector_get_x_means(private$ptr)
    },

    #' @field X_scales Scale divisors of the columns of \code{X}: the L2
    #'   norms of the centered columns under \code{scaling_mode = "L2"}, the
    #'   sample standard deviations under \code{"ZSCORE"}, ones under
    #'   \code{"NONE"}.
    X_scales = function(value) {
      if (!missing(value)) .read_only(self, "X_scales")
      trex_selector_get_x_l2_norms(private$ptr)
    },

    #' @field y_mean Mean of \code{y} that the selector subtracted (0 under
    #'   \code{scaling_mode = "NONE"}).
    y_mean = function(value) {
      if (!missing(value)) .read_only(self, "y_mean")
      trex_selector_get_y_mean(private$ptr)
    },

    #' @field tFDR The target FDR level.
    tFDR = function(value) {
      if (!missing(value)) .read_only(self, "tFDR")
      trex_selector_get_tfdr(private$ptr)
    },

    #' @field K The number of random experiments.
    K = function(value) {
      if (!missing(value)) .read_only(self, "K")
      trex_selector_get_k(private$ptr)
    },

    #' @field max_dummy_multiplier The cap of the dummy multiplier, the setting of the same name
    #'   of the control: the L-loop adds dummies up to this many times the number of variables.
    #'   The field holds a multiplier, not a number of dummies.
    max_dummy_multiplier = function(value) {
      if (!missing(value)) .read_only(self, "max_dummy_multiplier")
      trex_selector_get_max_num_dummies(private$ptr)
    },

    #' @field use_max_T_stop Whether the bound on the stopping time is on, the setting of the same
    #'   name of the control: the T-loop then ends at \code{ceiling(n / 2)} at the latest.
    use_max_T_stop = function(value) {
      if (!missing(value)) .read_only(self, "use_max_T_stop")
      trex_selector_get_max_t_stop(private$ptr)
    },

    #' @field tloop_stagnation_stop Whether the T-loop stops on stagnation, the setting of the
    #'   same name of the control after the default by the solver family is resolved.
    tloop_stagnation_stop = function(value) {
      if (!missing(value)) .read_only(self, "tloop_stagnation_stop")
      trex_selector_get_stagnation_check(private$ptr)
    },

    #' @field num_selected The number of selected variables.
    num_selected = function(value) {
      if (!missing(value)) .read_only(self, "num_selected")
      trex_selector_get_num_selected(private$ptr)
    },

    #' @field num_dummies The number of dummies used by the last select()
    #'   (the L-loop's calibration).
    num_dummies = function(value) {
      if (!missing(value)) .read_only(self, "num_dummies")
      trex_selector_get_num_dummies(private$ptr)
    }
  ),
  private = list(
    ptr = NULL,
    refs = NULL,
    # The fields of TRexResult, which every result of a derived selector starts with
    result_fields = function() {
      list(selected_var = self$selected_var, selected_indices = self$selected_indices, v_thresh = self$v_thresh,
           R_mat = self$R_mat, T_stop = self$T_stop,
           T_star = self$T_star, num_dummies = self$num_dummies, dummy_multiplier_L = self$dummy_multiplier_L,
           FDP_hat_mat = self$FDP_hat_mat, Phi_mat = self$Phi_mat, Phi_prime = self$Phi_prime,
           voting_grid = self$voting_grid, mean_FDP_hat = self$mean_FDP_hat, sd_FDP_hat = self$sd_FDP_hat)
    }
  )
)


#' Construct a T-Rex selector
#'
#' @description Constructs an object of the class [TRexSelector], whose page lists its methods and
#'   fields. The class name stays as the old way to construct it for one release:
#'   \code{TRexSelector$new()} is deprecated and warns. It takes the arguments of 2.0.3,
#'   \code{(X, y, tFDR, seed, verbose, control)}, and writes \code{tFDR}, \code{seed} and
#'   \code{verbose} into a copy of the control.
#'
#' @param X Feature matrix in memory, or an \code{mmap_matrix}, the handle of a memory-mapped file.
#'   A numeric matrix of type double and a memory-mapped file are bound without a copy. Any other
#'   matrix or a data frame is converted first, which is a copy. The selector standardizes the
#'   design in place, an R matrix as a memory-mapped one, and restores it when \code{select()}
#'   ends, up to rounding (pass \code{X + 0} to keep the bits). A memory-mapped design needs
#'   \code{"READ_WRITE"} mode for it. Under \code{scaling_mode = "NONE"} it writes nothing and
#'   \code{"READ_ONLY"} mode suffices.
#' @param y Response vector. The selector works on a copy of it.
#' @param trex_control A control list from \code{\link{trex_control}()}: the target \code{tFDR},
#'   the settings of the algorithm, the \code{seed} and the output \code{verbose}. \code{NULL}
#'   (default) takes \code{trex_control()}.
#'
#' @return An object of the class [TRexSelector].
#'
#' @examples
#' \donttest{
#' data(Gauss_data)
#' X <- Gauss_data$X
#' y <- Gauss_data$y
#' sel <- trex_selector(X, y, trex_control(tFDR = 0.1, verbose = FALSE))
#' sel$select()
#' sel$selected_indices
#' }
#'
#' @family T-Rex selectors and controls
#' @export
trex_selector <- function(X, y, trex_control = NULL) {
  .owns_texts("TRexSelector")
  .check_control_argument("trex_control", trex_control, "trex_control")
  .TRexSelector$new(X, y, trex_control = trex_control)
}
