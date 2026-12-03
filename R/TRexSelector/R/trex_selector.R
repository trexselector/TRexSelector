# =========================================================================
# trex_selector.R - TRexSelector class definition
# =========================================================================

#' @name TRexSelector
#'
#' @title T-Rex Selector
#'
#' @description FDR-controlled variable selection algorithm.
#'
#' @importFrom R6 R6Class
#'
#' @references
#' J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments Selector: Fast
#'   High-Dimensional Variable Selection with False Discovery Rate Control," Signal Process., vol. 231,
#'   Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
#'
#' @examples
#' \donttest{
#' data(Gauss_data)
#' X <- Gauss_data$X
#' y <- Gauss_data$y
#' sel <- trex_selector(X, y, tFDR = 0.1, verbose = FALSE)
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
    #' @description Create a new TRexSelector object.
    #' @param X Feature matrix in memory, or an \code{mmap_matrix}, the handle
    #'   of a memory-mapped file. A numeric matrix of type double and a
    #'   memory-mapped file are bound without a copy. Any other matrix or a
    #'   data frame is converted first, which is a copy. The selector
    #'   standardizes a memory-mapped design in place and restores it, which
    #'   needs \code{"READ_WRITE"} mode. Under \code{scaling_mode = "NONE"} it
    #'   writes nothing and \code{"READ_ONLY"} mode suffices.
    #' @param y Response vector. The selector works on a copy of it.
    #' @param tFDR Target FDR level in \code{[0, 1]} (default: 0.1).
    #' @param seed Random seed (default: -1). A seed of 0 or more makes the run
    #'   deterministic and reproducible: the same seed draws the same dummies.
    #'   A negative seed draws them from the hardware entropy source, and the
    #'   run is not reproducible bit by bit. A Monte Carlo study gives every
    #'   trial a seed of its own, or uses -1.
    #' @param verbose Whether to print progress (default: TRUE).
    #' @param trex_control A control list from \code{\link{trex_control}()}. \code{NULL} (default) takes
    #'   \code{trex_control()}.
    #' @param ... Takes the old name \code{control} of the argument \code{trex_control} for one release.
    #'   The old name is deprecated and warns.
    initialize = function(X, y,
                          tFDR = 0.1,
                          seed = -1,
                          verbose = TRUE,
                          trex_control = NULL,
                          ...) {
      old <- .constructor_arguments("TRexSelector", list(...), names(match.call()),
                                    renamed = c(control = "trex_control"))
      if (!is.null(old$trex_control)) trex_control <- old$trex_control
      # The argument is NULL here, so the call finds the function trex_control()
      if (is.null(trex_control)) trex_control <- trex_control()

      if (inherits(X, "MemoryMappedMatrix")) {
        y <- .as_double_vector(y)
        private$refs <- list(X = X, y = y)
        private$ptr <- .r_positions(trex_selector_mmap_create(
          get_ptr(X), y, tFDR, trex_control, seed, verbose
        ))
      } else {
        X <- .as_double_matrix(X)
        y <- .as_double_vector(y)
        private$refs <- list(X = X, y = y)
        private$ptr <- .r_positions(trex_selector_create(
          X, y, tFDR, trex_control, seed, verbose
        ))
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
    #'   \code{v_thresh}, \code{R_mat}, \code{T_stop}, \code{T_star}, \code{num_dummies},
    #'   \code{dummy_multiplier_L}, \code{FDP_hat_mat}, \code{Phi_mat}, \code{Phi_prime} and
    #'   \code{voting_grid}. It is assembled from the fields at every call and holds no pointer,
    #'   so it survives \code{saveRDS()} and the return from a parallel worker. Before
    #'   \code{select()} the matrices are empty and \code{T_stop} and \code{T_star} are 0.
    #' @return A list of class \code{TRexResult}.
    get_result = function() {
      .record(private$result_fields(), "TRexResult")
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
    #' @return invisible(self)
    select = function() {
      trex_selector_select(private$ptr)
      invisible(self)
    }
  ),
  active = list(
    #' @field .ptr Get internal pointer.
    .ptr = function(value) {
      if (!missing(value)) stop(".ptr is read-only")
      private$ptr
    },

    #' @field .ptr_X internal proxy for data size
    .ptr_X = function(value) {
      if (!missing(value)) stop(".ptr_X read-only")
      private$refs$X
    },

    #' @field selected_var Logical vector indicating which variables were selected.
    selected_var = function(value) {
      if (!missing(value)) stop("selected_var is read-only.")
      trex_selector_get_selected_var(private$ptr)
    },

    #' @field selected_indices Integer vector of selected 1-based indices.
    selected_indices = function(value) {
      if (!missing(value)) stop("selected_indices is read-only.")
      trex_selector_get_selected_indices(private$ptr)
    },

    #' @field v_thresh The chosen voting threshold.
    v_thresh = function(value) {
      if (!missing(value)) stop("v_thresh is read-only.")
      trex_selector_get_voting_threshold(private$ptr)
    },

    #' @field T_stop Stopping time: the number of included dummies at which
    #'   the T-loop stopped, so the random experiments ran until \code{T_stop}
    #'   dummies were included. For \code{T_stop > 1} it is not the stopping
    #'   time of the selection, which is \code{T_star}.
    T_stop = function(value) {
      if (!missing(value)) stop("T_stop is read-only.")
      trex_selector_get_t_stop(private$ptr)
    },

    #' @field T_star Stopping time of the selection: the selected variables are those whose
    #'   relative occurrence at \code{T_star} dummies exceeds \code{v_thresh}. It is the
    #'   stopping time of the cell (v*, T*) that the calibration picks, between 1 and
    #'   \code{max(T_stop - 1, 1)}, mostly \code{T_stop - 1} and sometimes an earlier one (see
    #'   \code{select()}). 0 before \code{select()} and when no cell satisfies the FDP
    #'   constraint: the selection is then empty and \code{v_thresh} is 1.
    T_star = function(value) {
      if (!missing(value)) stop("T_star is read-only.")
      trex_selector_get_t_star(private$ptr)
    },

    #' @field dummy_multiplier_L Calibrated dummy multiplier L (the selector uses
    #'   L * p dummies).
    dummy_multiplier_L = function(value) {
      if (!missing(value)) stop("dummy_multiplier_L is read-only.")
      trex_selector_get_dummy_multiplier_l(private$ptr)
    },

    #' @field voting_grid Voting levels 0.5, 0.5 + 1/K, ..., 1 - eps that the
    #'   selection searches.
    voting_grid = function(value) {
      if (!missing(value)) stop("voting_grid is read-only.")
      trex_selector_get_voting_grid(private$ptr)
    },

    #' @field FDP_hat_mat Estimated false discovery proportion per T step
    #'   (rows) and voting level (columns).
    FDP_hat_mat = function(value) {
      if (!missing(value)) stop("FDP_hat_mat is read-only")
      trex_selector_get_fdp_hat_mat(private$ptr)
    },

    #' @field Phi_mat Relative occurrences of the original variables over
    #'   the K random experiments after each T step (rows).
    Phi_mat = function(value) {
      if (!missing(value)) stop("Phi_mat is read-only")
      trex_selector_get_phi_mat(private$ptr)
    },

    #' @field R_mat Number of selected variables per stopping time (rows) and
    #'   voting level (columns). It has \code{T_stop - 1} rows, the stopping
    #'   time \code{T_stop} is not part of it, and one row for
    #'   \code{T_stop = 1}.
    R_mat = function(value) {
      if (!missing(value)) stop("R_mat is read-only")
      trex_selector_get_r_mat(private$ptr)
    },

    #' @field Phi_prime Calibrated relative occurrences used by the FDP
    #'   estimate (length p), at most 1 and possibly negative.
    Phi_prime = function(value) {
      if (!missing(value)) stop("Phi_prime is read-only")
      trex_selector_get_phi_prime(private$ptr)
    },

    #' @field X_means Column means of \code{X} that the selector subtracted
    #'   (zeros under \code{scaling_mode = "NONE"}).
    X_means = function(value) {
      if (!missing(value)) stop("X_means is read-only")
      trex_selector_get_x_means(private$ptr)
    },

    #' @field X_scales Scale divisors of the columns of \code{X}: the L2
    #'   norms of the centered columns under \code{scaling_mode = "L2"}, the
    #'   sample standard deviations under \code{"ZSCORE"}, ones under
    #'   \code{"NONE"}.
    X_scales = function(value) {
      if (!missing(value)) stop("X_scales is read-only")
      trex_selector_get_x_l2_norms(private$ptr)
    },

    #' @field y_mean Mean of \code{y} that the selector subtracted (0 under
    #'   \code{scaling_mode = "NONE"}).
    y_mean = function(value) {
      if (!missing(value)) stop("y_mean is read-only")
      trex_selector_get_y_mean(private$ptr)
    },

    #' @field tFDR The target FDR level.
    tFDR = function(value) {
      if (!missing(value)) stop("Field is read-only.")
      trex_selector_get_tfdr(private$ptr)
    },

    #' @field K The number of random experiments.
    K = function(value) {
      if (!missing(value)) stop("Field is read-only.")
      trex_selector_get_k(private$ptr)
    },

    #' @field max_dummy_multiplier The cap of the dummy multiplier, the setting of the same name
    #'   of the control: the L-loop adds dummies up to this many times the number of variables.
    #'   The field holds a multiplier, not a number of dummies.
    max_dummy_multiplier = function(value) {
      if (!missing(value)) stop("Field is read-only.")
      trex_selector_get_max_num_dummies(private$ptr)
    },

    #' @field use_max_T_stop Whether the bound on the stopping time is on, the setting of the same
    #'   name of the control: the T-loop then ends at \code{ceiling(n / 2)} at the latest.
    use_max_T_stop = function(value) {
      if (!missing(value)) stop("Field is read-only.")
      trex_selector_get_max_t_stop(private$ptr)
    },

    #' @field tloop_stagnation_stop Whether the T-loop stops on stagnation, the setting of the
    #'   same name of the control after the default by the solver family is resolved.
    tloop_stagnation_stop = function(value) {
      if (!missing(value)) stop("Field is read-only.")
      trex_selector_get_stagnation_check(private$ptr)
    },

    #' @field num_selected The number of selected variables.
    num_selected = function(value) {
      if (!missing(value)) stop("Field is read-only.")
      trex_selector_get_num_selected(private$ptr)
    },

    #' @field num_dummies The number of dummies used by the last select()
    #'   (the L-loop's calibration).
    num_dummies = function(value) {
      if (!missing(value)) stop("Field is read-only.")
      trex_selector_get_num_dummies(private$ptr)
    }
  ),
  private = list(
    ptr = NULL,
    refs = NULL,
    # The fields of TRexResult, which every result of a derived selector starts with
    result_fields = function() {
      list(selected_var = self$selected_var, v_thresh = self$v_thresh, R_mat = self$R_mat, T_stop = self$T_stop,
           T_star = self$T_star, num_dummies = self$num_dummies, dummy_multiplier_L = self$dummy_multiplier_L,
           FDP_hat_mat = self$FDP_hat_mat, Phi_mat = self$Phi_mat, Phi_prime = self$Phi_prime,
           voting_grid = self$voting_grid)
    }
  )
)


#' Construct a T-Rex selector
#'
#' @description Constructs an object of the class [TRexSelector], whose page lists its methods and
#'   fields. The class name stays as the old way to construct it for one release:
#'   \code{TRexSelector$new()} is deprecated and warns.
#'
#' @param X Feature matrix in memory, or an \code{mmap_matrix}, the handle of a memory-mapped file.
#'   A numeric matrix of type double and a memory-mapped file are bound without a copy. Any other
#'   matrix or a data frame is converted first, which is a copy. The selector standardizes a
#'   memory-mapped design in place and restores it, which needs \code{"READ_WRITE"} mode. Under
#'   \code{scaling_mode = "NONE"} it writes nothing and \code{"READ_ONLY"} mode suffices.
#' @param y Response vector. The selector works on a copy of it.
#' @param tFDR Target FDR level in \code{[0, 1]} (default: 0.1).
#' @param trex_control A control list from \code{\link{trex_control}()}. \code{NULL} (default) takes
#'   \code{trex_control()}.
#' @param seed Random seed (default: -1). A seed of 0 or more makes the run deterministic and
#'   reproducible: the same seed draws the same dummies. A negative seed draws them from the
#'   hardware entropy source, and the run is not reproducible bit by bit. A Monte Carlo study gives
#'   every trial a seed of its own, or uses -1.
#' @param verbose Whether to print progress (default: TRUE).
#'
#' @return An object of the class [TRexSelector].
#'
#' @examples
#' \donttest{
#' data(Gauss_data)
#' X <- Gauss_data$X
#' y <- Gauss_data$y
#' sel <- trex_selector(X, y, tFDR = 0.1, verbose = FALSE)
#' sel$select()
#' sel$selected_indices
#' }
#'
#' @family T-Rex selectors and controls
#' @export
trex_selector <- function(X, y, tFDR = 0.1, trex_control = NULL, seed = -1, verbose = TRUE) {
  .TRexSelector$new(X, y, tFDR = tFDR, trex_control = trex_control, seed = seed, verbose = verbose)
}
