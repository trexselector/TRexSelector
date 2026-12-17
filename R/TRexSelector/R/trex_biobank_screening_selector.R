# =============================================================================
# TRexBiobankScreeningSelector.R - Biobank Screening T-Rex Selector
# =============================================================================

#' @name TRexBiobankScreeningSelector
#'
#' @title Biobank Screening with the T-Rex Selector
#'
#' @description Per phenotype the fast screening (T-Rex+Screening), and the T-Rex selector as
#'   fallback when no FDR estimate of the screening lies in the accepted range or the accepted
#'   selection is empty.
#'
#' @section Decision rule per phenotype:
#' The screening gives two FDR estimates, the one of its ordinary variant and the one of its
#' bootstrap variant. A variant is accepted when its estimate lies in
#' \code{[lower_bound_FDR, upper_bound_FDR]} of \code{\link{trex_biobank_screening_control}()}. Of two
#' accepted variants the one with the larger estimate is taken, and the bootstrap variant on a tie.
#' With no accepted variant the T-Rex selector runs at the target \code{tFDR} of the control, and so
#' it does when the taken variant selected nothing (step 2.3 of Algorithm 1). The estimate of an
#' empty selection is 0.
#'
#' Both estimates come from one set of K experiments. The screening runs once, and the bootstrap
#' variant is derived from its coefficients.
#'
#' @section Warnings:
#' A warning of a run that the screening builds starts with the name of that run,
#' "TRexScreeningSelector: " for the screening of a phenotype and "TRexSelector: " for the fallback.
#' The checks at construction speak under the name of this selector.
#'
#' @importFrom R6 R6Class
#'
#' @references
#' J. Machkour, M. Muma, and D. P. Palomar, "False discovery rate control for fast screening of large-scale
#'   genomics biobanks," in Proc. 22nd IEEE Statist. Signal Process. Workshop (SSP), 2023, pp. 666–670,
#'   doi: 10.1109/SSP53291.2023.10207957.
#'
#' F. Scheidt, J. Machkour, and M. Muma, "Solving FDR-controlled sparse regression problems with five million
#'   variables on a laptop," in Proc. IEEE 9th Int. Workshop Comput. Adv. Multi-Sensor Adapt. Process.
#'   (CAMSAP), 2023, pp. 116–120, doi: 10.1109/CAMSAP58249.2023.10403478.
#'
#' J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
#'   high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
#'   Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
#'
#' @examples
#' \donttest{
#' data(Gauss_data)
#' X <- Gauss_data$X
#' # A vector is one phenotype and gives one record, a matrix gives a list of records
#' y <- drop(Gauss_data$y)
#' ctrl <- trex_biobank_screening_control(tFDR = 0.1, K = 10)
#' sel <- trex_biobank_screening_selector(X, y, ctrl)
#' res <- sel$select()
#' res$selected_indices
#' }
#'
#' @family T-Rex selectors and controls
#' @export TRexBiobankScreeningSelector
.TRexBiobankScreeningSelector <- R6::R6Class("TRexBiobankScreeningSelector",
  public = list(
    #' @description Create a new TRexBiobankScreeningSelector object. Use
    #'   \code{\link{trex_biobank_screening_selector}()}, which calls this constructor.
    #'   \code{TRexBiobankScreeningSelector$new()} is deprecated. For one release it takes the arguments
    #'   of 2.0.3, such as \code{tFDR} and \code{seed}, and warns.
    #' @param X Feature matrix (n x p) in memory, or an \code{mmap_matrix}, the
    #'   handle of a memory-mapped file. Both are bound without a copy. The
    #'   inner selectors standardize the design in place per call, an R matrix
    #'   as a memory-mapped one, and restore it, up to rounding (pass \code{X +
    #'   0} to keep the bits). A memory-mapped design needs \code{"READ_WRITE"}
    #'   mode for it. Under \code{scaling_mode = "NONE"} they write nothing and
    #'   \code{"READ_ONLY"} mode suffices.
    #' @param Y Response vector (1D) or matrix (2D). The matrix is in memory
    #'   or an \code{mmap_matrix}, the handle of a memory-mapped file, and is
    #'   bound without a copy. It is only read, so \code{"READ_ONLY"} mode
    #'   suffices for it. A logical response counts as 0 and 1.
    #' @param biobank_screening_control A control list from
    #'   \code{\link{trex_biobank_screening_control}()}: the accepted range of the FDR estimate, the
    #'   settings of the screening and the base settings. \code{NULL} (default) takes
    #'   \code{trex_biobank_screening_control()}. Its \code{use_bootstrap_ci} has no effect here: the
    #'   biobank screening computes the ordinary and the bootstrap variant for every phenotype. The
    #'   screening takes the values \code{"STANDARD"} (default), \code{"SEEDED"},
    #'   \code{"PERMUTATION"} and \code{"PERMUTATION_SEEDED"} of \code{lloop_strategy} and refuses
    #'   \code{"HCONCAT"} and \code{"SKIPL"}, as \code{\link{TRexScreeningSelector}} does. The control
    #'   holds the target \code{tFDR} of the fallback T-Rex selector, the \code{seed} (phenotype
    #'   \code{k}, the \code{k}-th column of \code{Y}, runs with \code{seed + k - 1}) and the output
    #'   \code{verbose}.
    initialize = function(X, Y, biobank_screening_control = NULL) {
      .owns_texts("TRexBiobankScreeningSelector")
      if (is.null(biobank_screening_control)) biobank_screening_control <- trex_biobank_screening_control()

      private$tFDR <- biobank_screening_control$tFDR
      y_mmap <- inherits(Y, "mmap_matrix")
      # a logical response counts as 0 and 1, as in the other selectors
      if (!is.numeric(Y) && !is.logical(Y) && !y_mmap) {
        .stop_text("Y must be a numeric or logical vector or matrix, or a memory-mapped matrix. Got: ", .what_is(Y))
      }

      # A memory-mapped X is bound directly. The inner selectors normalize
      # it in place per call and restore it ("READ_WRITE"), except under
      # scaling_mode = "NONE", where they only read it. An R matrix is bound
      # zero-copy in double storage.
      is_mmap <- inherits(X, "mmap_matrix")
      if (!is_mmap) X <- .as_double_matrix(X)
      n_x <- if (is_mmap) dim(X)[1] else nrow(X)

      if (is.vector(Y) || (is.array(Y) && length(dim(Y)) == 1)) {
        if (n_x != length(Y)) {
          .stop_text("Y must have one entry per row of X. Got: ", length(Y), " entries and ", n_x, " rows.")
        }
        Y <- .as_double_vector(Y)
        private$refs <- list(X = X, Y = Y)
        private$is_multi <- FALSE
        private$ptr <- if (is_mmap) {
          .r_positions(trex_biobank_screening_1d_mmap_create(
            X, Y, biobank_screening_control))
        } else {
          .r_positions(trex_biobank_screening_1d_create(
            X, Y, biobank_screening_control))
        }
      } else if (is.matrix(Y) || y_mmap) {
        n_y <- if (y_mmap) dim(Y)[1] else nrow(Y)
        if (n_x != n_y) {
          .stop_text("Y must have the rows of X. Got: ", n_y, " rows of Y and ", n_x, " rows of X.")
        }
        if (!y_mmap) Y <- .as_double_matrix(Y)
        private$refs <- list(X = X, Y = Y)
        private$is_multi <- TRUE
        private$ptr <- if (is_mmap) {
          .r_positions(trex_biobank_screening_2d_mmap_create(
            X, Y, biobank_screening_control))
        } else {
          .r_positions(trex_biobank_screening_2d_create(
            X, Y, biobank_screening_control))
        }
      } else {
        .stop_text("Y must be a numeric or logical vector or matrix, or a memory-mapped matrix. Got: ", .what_is(Y))
      }
    },

    #' @description Whether \code{select()} can still run. A selector runs once.
    #' @return \code{TRUE} before a run. \code{FALSE} after \code{select()}, also one that
    #'   ended with an error.
    can_select = function() {
      trex_biobank_screening_can_select(private$ptr)
    },

    #' @description Run the Biobank Screening algorithm. A selector runs once, as the other
    #'   T-Rex selectors: a second call stops with an error.
    #'
    #' @return For a vector \code{Y}, a single per-phenotype record: a list of class
    #'   \code{TRexBiobankScreeningResult} with \code{phenotype_index}, \code{selected_indices},
    #'   \code{estimated_FDR}, \code{method_used} (\code{"Screen-TRex (ordinary)"},
    #'   \code{"Screen-TRex (bootstrap-CI)"} or \code{"T-Rex (fallback)"}),
    #'   \code{estimated_FDR_ordinary}, \code{estimated_FDR_bootstrap},
    #'   \code{selected_indices_ordinary}, \code{selected_indices_bootstrap} and
    #'   \code{fallback_used} (indices are 1-based). The old element names, such as
    #'   \code{used_fallback_trex}, give their values for one release and warn.
    #'   \code{estimated_FDR} is the estimate of the accepted screening variant, or, for a
    #'   fallback result, the target level \code{tFDR}, at which the T-Rex selector aims to control
    #'   the FDR. An estimate can equal the target, so \code{fallback_used} tells the two cases
    #'   apart. The two screening estimates and
    #'   the two screening index vectors are stored for every phenotype, a fallback result
    #'   included. For a matrix \code{Y}, a plain list of such records,
    #'   one per column, so \code{res[[i]]} has the same shape as the vector case.
    #'   This mirrors the Python binding, which returns one result object (vector)
    #'   or a list of them (matrix). A tidy summary table is one line away, e.g.
    #'   \code{do.call(rbind, lapply(res, function(r)}
    #'   \code{as.data.frame(r[c("phenotype_index", "estimated_FDR", "method_used", "fallback_used")])))}.
    select = function() {
      if (private$is_multi) {
        return(.r_positions(trex_biobank_screening_screen_phenotypes(private$ptr)))
      } else {
        return(.r_positions(trex_biobank_screening_screen_phenotype(private$ptr)))
      }
    },

    #' @description Summary statistics of records of \code{select()}, as
    #'   \code{get_statistics()} of the C++ library and of the Python package computes them.
    #' @param results What \code{select()} returned: one record of class
    #'   \code{TRexBiobankScreeningResult} or a list of them.
    #' @return A list of class \code{TRexBiobankScreeningStatistics} with \code{num_phenotypes},
    #'   \code{num_ordinary_used}, \code{num_bootstrap_used} and \code{num_trex_used} (the
    #'   phenotypes whose result came from the ordinary screening, from its bootstrap variant and
    #'   from the fallback selector), \code{avg_estimated_FDR} and \code{avg_num_selected}.
    get_statistics = function(results) {
      .owns_texts("TRexBiobankScreeningSelector: get_statistics()")
      if (inherits(results, "TRexBiobankScreeningResult")) {
        results <- list(results)
      }
      if (!is.list(results) || !all(vapply(results, inherits, logical(1), "TRexBiobankScreeningResult"))) {
        .stop_text("results must be a record of select() or a list of them.")
      }
      trex_biobank_screening_get_statistics(private$ptr, results)
    }
  ),
  private = list(
    ptr = NULL,
    refs = NULL,
    is_multi = FALSE,
    tFDR = NULL
  )
)


#' Construct a biobank screening selector
#'
#' @description Constructs an object of the class [TRexBiobankScreeningSelector], whose page lists
#'   its methods and fields. The class name stays as the old way to construct it for one release:
#'   \code{TRexBiobankScreeningSelector$new()} is deprecated and warns. It takes the arguments of
#'   2.0.3, \code{(X, Y, tFDR, seed, verbose, biobank_control)}, and writes \code{tFDR},
#'   \code{seed} and \code{verbose} into a copy of the control. A \code{tFDR} of \code{NULL}, the
#'   default of 2.0.3, keeps the \code{tFDR} of the control.
#'
#' @param X Feature matrix (n x p) in memory, or an \code{mmap_matrix}, the handle of a
#'   memory-mapped file. Both are bound without a copy. The inner selectors standardize the
#'   design in place per call, an R matrix as a memory-mapped one, and restore it, up to rounding
#'   (pass \code{X + 0} to keep the bits). A memory-mapped design needs \code{"READ_WRITE"} mode
#'   for it. Under \code{scaling_mode = "NONE"} they write nothing and \code{"READ_ONLY"} mode
#'   suffices.
#' @param Y Response vector (1D) or matrix (2D). The matrix is in memory or an \code{mmap_matrix},
#'   the handle of a memory-mapped file, and is bound without a copy. It is only read, so
#'   \code{"READ_ONLY"} mode suffices for it. A logical response counts as 0 and 1.
#' @param biobank_screening_control A control list from
#'   \code{\link{trex_biobank_screening_control}()}: the target \code{tFDR} of the fallback T-Rex
#'   selector, the accepted range of the FDR estimate, the settings of the screening, the base
#'   settings, the \code{seed} and the output \code{verbose}. Phenotype \code{k} (the \code{k}-th
#'   column of \code{Y}) runs with \code{seed + k - 1}, so the phenotypes draw independent dummies
#'   and a single phenotype is reproduced by a single-phenotype run with that seed. \code{NULL} (default) takes
#'   \code{trex_biobank_screening_control()}. Its \code{use_bootstrap_ci} has no effect here: the
#'   biobank screening computes the ordinary and the bootstrap variant for every phenotype. The
#'   screening takes the values \code{"STANDARD"} (default), \code{"SEEDED"}, \code{"PERMUTATION"}
#'   and \code{"PERMUTATION_SEEDED"} of \code{lloop_strategy} and refuses \code{"HCONCAT"} and
#'   \code{"SKIPL"}, as \code{\link{TRexScreeningSelector}} does.
#'
#' @return An object of the class [TRexBiobankScreeningSelector].
#'
#' @examples
#' \donttest{
#' data(Gauss_data)
#' X <- Gauss_data$X
#' # A vector is one phenotype and gives one record, a matrix gives a list of records
#' y <- drop(Gauss_data$y)
#' ctrl <- trex_biobank_screening_control(tFDR = 0.1, K = 10)
#' sel <- trex_biobank_screening_selector(X, y, ctrl)
#' res <- sel$select()
#' res$selected_indices
#' }
#'
#' @family T-Rex selectors and controls
#' @export
trex_biobank_screening_selector <- function(X, Y, biobank_screening_control = NULL) {
  .owns_texts("TRexBiobankScreeningSelector")
  .check_control_argument("biobank_screening_control", biobank_screening_control,
                          "trex_biobank_screening_control")
  .TRexBiobankScreeningSelector$new(X, Y, biobank_screening_control = biobank_screening_control)
}
