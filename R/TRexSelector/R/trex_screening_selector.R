# =========================================================================
# trex_screening_selector.R - TRexScreeningSelector class definition
# =========================================================================

#' @name TRexScreeningSelector
#'
#' @title T-Rex Screening Selector (T-Rex+Screening)
#'
#' @description Fast variable screening with an FDR estimate, in one pass of the random experiments,
#'   until one dummy is included (T = 1), with as many dummies as variables.
#'
#' @section Fields inherited from TRexSelector:
#' The screening has no target FDR and no calibration, so the fields of \code{TRexSelector} hold fixed
#' values after a run: \code{T_stop} is 1, \code{dummy_multiplier_L} is 1, \code{num_dummies} is \code{p},
#' \code{v_thresh} is 0.5 and \code{tFDR} is 0. \code{R_mat} is a 1 x 1 matrix with the number of
#' selected variables, \code{Phi_prime} equals the relative occurrences, and \code{FDP_hat_mat} is a
#' 1 x 1 matrix with 0, because no FDP is estimated per voting level. The FDR estimate of the run is
#' \code{estimated_FDR}. \code{mean_FDP_hat} and \code{sd_FDP_hat} are \code{NaN} after a run as well,
#' because the estimate, one over the number of selected variables, cannot move over the random
#' experiments once the selection is held, so no jackknife runs.
#'
#' @section A response without signal:
#' The screening stops at the first dummy, so about one null variable is expected to enter before it.
#' On a response of pure noise it selected at least one variable in a quarter to a half of the runs in
#' simulations, with fewer than one selected variable on average. A small selection is therefore no
#' evidence of a signal. The estimate, one over the number of selected variables, rests on that
#' expected number of false discoveries and is no bound on the FDP of a run: with two or more
#' variables selected on noise it is 0.5 or less, while every one of them is false.
#' \code{\link{TRexBiobankScreeningSelector}} accepts a screening result only when the estimate lies
#' in its window and the selection is not empty, and runs the T-Rex selector otherwise, which
#' selected nothing on noise in about 99 % of the runs.
#'
#' @section L-loop strategies:
#' The screening takes the strategies \code{"STANDARD"} (default), \code{"SEEDED"},
#' \code{"PERMUTATION"} and \code{"PERMUTATION_SEEDED"} of \code{lloop_strategy}.
#' \code{"SEEDED"} gives the results of \code{"STANDARD"} and keeps one dummy matrix in memory at a
#' time. \code{"PERMUTATION_SEEDED"} gives the results of \code{"PERMUTATION"} without storing the base
#' dummy matrix. \code{"HCONCAT"} and \code{"SKIPL"} are refused, because they describe the growth of
#' the dummy matrix over the L-loop, and the screening is one pass at L = p.
#'
#' @importFrom R6 R6Class
#'
#' @references
#' J. Machkour, M. Muma, and D. P. Palomar, "False discovery rate control for fast screening of large-scale
#'   genomics biobanks," in Proc. 22nd IEEE Statist. Signal Process. Workshop (SSP), 2023, pp. 666–670,
#'   doi: 10.1109/SSP53291.2023.10207957.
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
#' sel <- trex_screening_selector(X, y, trex_screening_control(verbose = FALSE))
#' sel$select()
#' sel$selected_indices
#' }
#'
#' @family T-Rex selectors and controls
#' @field used_bootstrap The old name of \code{bootstrap_used}, deprecated. It warns and gives the new field.
#' @field estimated_correlation The old name of \code{corr_coef_used}, deprecated. It warns and gives the new field.
#' @field beta_mat The old name of \code{avg_beta}, deprecated. It warns and gives the new field.
#' @export TRexScreeningSelector
.TRexScreeningSelector <- R6::R6Class("TRexScreeningSelector",
  inherit = .TRexSelector,
  public = list(
    #' @description Create a new TRexScreeningSelector object. Use \code{\link{trex_screening_selector}()}, which calls
    #'   this constructor. \code{TRexScreeningSelector$new()} is deprecated. For one release it takes the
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
    #' @param screening_control A screen control list from \code{\link{trex_screening_control}()},
    #'   with the \code{seed} and the output \code{verbose}. \code{NULL} (default) takes
    #'   \code{trex_screening_control()}. See the section on the L-loop strategies for the values of
    #'   \code{lloop_strategy} that the screening takes.
    initialize = function(X, y, screening_control = NULL) {
      .owns_texts("TRexScreeningSelector")
      if (is.null(screening_control)) screening_control <- trex_screening_control()

      if (inherits(X, "MemoryMappedMatrix")) {
        y <- .as_double_vector(y)
        private$refs <- list(X = X, y = y)
        private$ptr <- .r_positions(trex_screening_mmap_create(get_ptr(X), y, screening_control))
      } else {
        X <- .as_double_matrix(X)
        y <- .as_double_vector(y)
        private$refs <- list(X = X, y = y)
        private$ptr <- .r_positions(trex_screening_create(X, y, screening_control))
      }
    },

    #' @description The result of the run as a plain list of class \code{TRexScreeningResult}: the fields of
    #'   \code{TRexResult} (see \code{\link{TRexSelector}}) and those of the screening, \code{estimated_FDR},
    #'   \code{bootstrap_used}, \code{confidence_level}, \code{avg_beta}, \code{dummy_betas} and
    #'   \code{corr_coef_used}, in the order of the C++ library. Before \code{select()} it holds the empty
    #'   state.
    #' @return A list of class \code{TRexScreeningResult}.
    get_result = function() {
      .record(c(private$result_fields(),
                list(estimated_FDR = self$estimated_FDR, bootstrap_used = self$bootstrap_used,
                     confidence_level = self$confidence_level, avg_beta = self$avg_beta,
                     dummy_betas = self$dummy_betas, corr_coef_used = self$corr_coef_used)),
              "TRexScreeningResult")
    },

    #' @description Run the Screening algorithm. A selector runs once: a second call is an
    #'   error, see \code{\link{TRexSelector}}.
    select = function() {
      trex_screening_select(private$ptr)
      invisible(self)
    }
  ),
  active = list(
    #' @field estimated_FDR The estimated FDR, one over the number of selected variables, and 0 for
    #'   an empty selection, which makes no false discovery. It rests on the expected number of
    #'   false discoveries, about one, and is no bound on the FDP of a run (see the section "A
    #'   response without signal").
    estimated_FDR = function(value) {
      if (!missing(value)) {
        .read_only(self, "estimated_FDR")
      }
      trex_screening_get_estimated_fdr(private$ptr)
    },

    #' @field bootstrap_used Whether the confidence-based screening (bootstrap) made the
    #'   selection.
    bootstrap_used = function(value) {
      if (!missing(value)) {
        .read_only(self, "bootstrap_used")
      }
      trex_screening_get_used_bootstrap(private$ptr)
    },

    #' @field confidence_level Confidence level that the grid search of the bootstrap picked.
    #'   0 without the bootstrap.
    confidence_level = function(value) {
      if (!missing(value)) {
        .read_only(self, "confidence_level")
      }
      trex_screening_get_confidence_level(private$ptr)
    },

    #' @field corr_coef_used Correlation coefficient of the dependency-aware variants:
    #'   the supplied value, or the estimate from the data. 0 for "TREX".
    corr_coef_used = function(value) {
      if (!missing(value)) {
        .read_only(self, "corr_coef_used")
      }
      trex_screening_get_estimated_correlation(private$ptr)
    },

    #' @field avg_beta Coefficients of the variables, averaged over the K experiments, a numeric
    #'   vector with one entry per variable.
    avg_beta = function(value) {
      if (!missing(value)) {
        .read_only(self, "avg_beta")
      }
      trex_screening_get_beta_mat(private$ptr)
    },

    #' @field dummy_betas Non-zero coefficients of the dummies, collected over the K
    #'   experiments, a numeric vector. They are the sample of the bootstrap.
    dummy_betas = function(value) {
      if (!missing(value)) {
        .read_only(self, "dummy_betas")
      }
      trex_screening_get_dummy_betas(private$ptr)
    }
  )
)


#' Construct a T-Rex+Screening selector
#'
#' @description Constructs an object of the class [TRexScreeningSelector], whose page lists its
#'   methods and fields. The class name stays as the old way to construct it for one release:
#'   \code{TRexScreeningSelector$new()} is deprecated and warns. It takes the arguments of 2.0.3,
#'   \code{(X, y, seed, verbose, screen_control)}, and writes \code{seed} and \code{verbose} into a
#'   copy of the control.
#'
#' @param X Feature matrix in memory, or an \code{mmap_matrix}, the handle of a memory-mapped file.
#'   Both are bound without a copy. The selector standardizes the design in place, an R matrix as a
#'   memory-mapped one, and restores it when \code{select()} ends, up to rounding (pass \code{X + 0}
#'   to keep the bits). A memory-mapped design needs \code{"READ_WRITE"} mode for it. Under
#'   \code{scaling_mode = "NONE"} it writes nothing and \code{"READ_ONLY"} mode suffices.
#' @param y Response vector.
#' @param screening_control A control list from \code{\link{trex_screening_control}()}: the settings
#'   of the algorithm and of the screening, the \code{seed} and the output \code{verbose}. Its
#'   \code{tFDR} has no effect, because the screening estimates the FDR. \code{NULL} (default) takes
#'   \code{trex_screening_control()}. See the section on the L-loop strategies for the values of
#'   \code{lloop_strategy} that the screening takes.
#'
#' @return An object of the class [TRexScreeningSelector].
#'
#' @examples
#' \donttest{
#' data(Gauss_data)
#' X <- Gauss_data$X
#' y <- Gauss_data$y
#' sel <- trex_screening_selector(X, y, trex_screening_control(verbose = FALSE))
#' sel$select()
#' sel$selected_indices
#' }
#'
#' @family T-Rex selectors and controls
#' @export
trex_screening_selector <- function(X, y, screening_control = NULL) {
  .owns_texts("TRexScreeningSelector")
  .check_control_argument("screening_control", screening_control, "trex_screening_control")
  .TRexScreeningSelector$new(X, y, screening_control = screening_control)
}
