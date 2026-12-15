# =============================================================================
# metrics.R - Metrics that evaluate a selection against the true support
# =============================================================================
#
# The functions carry the names of the C++ namespace trex::metrics behind the
# prefix "metric_". Each one hands its arguments to the library, so an empty
# selection and an empty true support have the value of the library.

# -----------------------------------------------------------------------------
# Counts
# -----------------------------------------------------------------------------

#' Number of true positives of a selection
#'
#' @description The number of selected variables that are active.
#'
#' @param selected_indices Integer vector of selected indices, every index once. The functions do not
#'   check this. A repeated index counts once as a true positive and each time as a false positive, so
#'   the precision and the FDP of such a selection no longer sum to one.
#' @param true_support Integer vector of true active indices, every index once. It is empty for the
#'   null model.
#'
#' @return The count, an integer.
#'
#' @examples
#' metric_true_positives(c(1L, 3L, 5L), c(1L, 2L, 3L))
#'
#' @family metrics
#' @export
metric_true_positives <- function(selected_indices, true_support) {
  .owns_texts("metric_true_positives")
  .no_flags(selected_indices = selected_indices, true_support = true_support)
  rcpp_metric_true_positives(selected_indices, true_support)
}


#' Number of false positives of a selection
#'
#' @description The number of selected variables that are not active.
#'
#' @inheritParams metric_true_positives
#'
#' @return The count, an integer.
#'
#' @examples
#' metric_false_positives(c(1L, 3L, 5L), c(1L, 2L, 3L))
#'
#' @family metrics
#' @export
metric_false_positives <- function(selected_indices, true_support) {
  .owns_texts("metric_false_positives")
  .no_flags(selected_indices = selected_indices, true_support = true_support)
  rcpp_metric_false_positives(selected_indices, true_support)
}


#' Number of false negatives of a selection
#'
#' @description The number of active variables that are not selected.
#'
#' @inheritParams metric_true_positives
#'
#' @return The count, an integer.
#'
#' @examples
#' metric_false_negatives(c(1L, 3L, 5L), c(1L, 2L, 3L))
#'
#' @family metrics
#' @export
metric_false_negatives <- function(selected_indices, true_support) {
  .owns_texts("metric_false_negatives")
  .no_flags(selected_indices = selected_indices, true_support = true_support)
  rcpp_metric_false_negatives(selected_indices, true_support)
}


# -----------------------------------------------------------------------------
# FDP and TPP of index sets
# -----------------------------------------------------------------------------

#' False discovery proportion (FDP) of a selection
#'
#' @description The number of false positives divided by the number of selected variables.
#'
#' @details
#' An empty selection has the FDP 0. Under an empty true support, the null model, every selected
#' variable is a false positive, so a non-empty selection has the FDP 1.
#'
#' @inheritParams metric_true_positives
#'
#' @return The FDP, a number between 0 and 1.
#'
#' @section Old name:
#' `trex_fdp()` is the old name of this function. It is deprecated, warns and calls `metric_fdp()`.
#'
#' @examples
#' metric_fdp(c(1L, 3L, 5L), c(1L, 2L, 3L))
#'
#' # Null model: both selected variables are false positives
#' metric_fdp(c(1L, 3L), integer(0))
#'
#' @family metrics
#' @aliases trex_fdp
#' @export metric_fdp trex_fdp
metric_fdp <- function(selected_indices, true_support) {
  .owns_texts("metric_fdp")
  .no_flags(selected_indices = selected_indices, true_support = true_support)
  rcpp_metric_fdp(selected_indices, true_support)
}


#' True positive proportion (TPP) of a selection
#'
#' @description The number of true positives divided by the number of active variables.
#'
#' @details
#' The TPP is 0 when the selection or the true support is empty. It equals the recall,
#' [metric_recall()].
#'
#' @inheritParams metric_true_positives
#'
#' @return The TPP, a number between 0 and 1.
#'
#' @section Old name:
#' `trex_tpp()` is the old name of this function. It is deprecated, warns and calls `metric_tpp()`.
#'
#' @examples
#' metric_tpp(c(1L, 3L, 5L), c(1L, 2L, 3L))
#'
#' @family metrics
#' @aliases trex_tpp
#' @export metric_tpp trex_tpp
metric_tpp <- function(selected_indices, true_support) {
  .owns_texts("metric_tpp")
  .no_flags(selected_indices = selected_indices, true_support = true_support)
  rcpp_metric_tpp(selected_indices, true_support)
}


# -----------------------------------------------------------------------------
# FDP and TPP of coefficient vectors
# -----------------------------------------------------------------------------

#' False discovery proportion (FDP) of an estimated coefficient vector
#'
#' @description The FDP of the selection that the non-zero entries of `beta_hat` form, against the
#'   non-zero entries of `beta`.
#'
#' @details
#' A vector `beta_hat` without a non-zero entry has the FDP 0.
#'
#' @param beta_hat Numeric vector of estimated coefficients.
#' @param beta Numeric vector of true coefficients, of the same length.
#' @param eps Magnitude threshold. A coefficient with an absolute value of at most `eps` counts as
#'   zero. The default is machine epsilon, `.Machine$double.eps`.
#'
#' @return The FDP, a number between 0 and 1.
#'
#' @section Old name:
#' `trex_fdp_dense()` is the old name of this function. It is deprecated, warns and calls
#' `metric_fdp_dense()`.
#'
#' @examples
#' metric_fdp_dense(c(1.5, 0, 0.8, 0, 0), c(2.0, 0, 1.0, 0, 0))
#'
#' @family metrics
#' @aliases trex_fdp_dense
#' @export metric_fdp_dense trex_fdp_dense
metric_fdp_dense <- function(beta_hat, beta, eps = .Machine$double.eps) {
  rcpp_metric_fdp_dense(as.numeric(beta_hat), as.numeric(beta), eps)
}


#' True positive proportion (TPP) of an estimated coefficient vector
#'
#' @description The TPP of the selection that the non-zero entries of `beta_hat` form, against the
#'   non-zero entries of `beta`.
#'
#' @details
#' A vector `beta` without a non-zero entry has the TPP 0.
#'
#' @inheritParams metric_fdp_dense
#'
#' @return The TPP, a number between 0 and 1.
#'
#' @section Old name:
#' `trex_tpp_dense()` is the old name of this function. It is deprecated, warns and calls
#' `metric_tpp_dense()`.
#'
#' @examples
#' metric_tpp_dense(c(1.5, 0, 0.8, 0, 0), c(2.0, 0, 1.0, 0, 0))
#'
#' @family metrics
#' @aliases trex_tpp_dense
#' @export metric_tpp_dense trex_tpp_dense
metric_tpp_dense <- function(beta_hat, beta, eps = .Machine$double.eps) {
  rcpp_metric_tpp_dense(as.numeric(beta_hat), as.numeric(beta), eps)
}


# -----------------------------------------------------------------------------
# Precision, recall and F1 score
# -----------------------------------------------------------------------------

#' Precision of a selection
#'
#' @description The number of true positives divided by the number of selected variables.
#'
#' @details
#' An empty selection has the precision 0. The precision and the FDP of a non-empty selection sum
#' to one.
#'
#' @inheritParams metric_true_positives
#'
#' @return The precision, a number between 0 and 1.
#'
#' @section Old name:
#' `trex_precision()` is the old name of this function. It is deprecated, warns and calls
#' `metric_precision()`.
#'
#' @examples
#' metric_precision(c(1L, 3L, 5L), c(1L, 2L, 3L))
#'
#' @family metrics
#' @aliases trex_precision
#' @export metric_precision trex_precision
metric_precision <- function(selected_indices, true_support) {
  .owns_texts("metric_precision")
  .no_flags(selected_indices = selected_indices, true_support = true_support)
  rcpp_metric_precision(selected_indices, true_support)
}


#' Recall of a selection
#'
#' @description The number of true positives divided by the number of active variables.
#'
#' @details
#' The recall is 0 when the selection or the true support is empty. It equals the TPP,
#' [metric_tpp()].
#'
#' @inheritParams metric_true_positives
#'
#' @return The recall, a number between 0 and 1.
#'
#' @section Old name:
#' `trex_recall()` is the old name of this function. It is deprecated, warns and calls
#' `metric_recall()`.
#'
#' @examples
#' metric_recall(c(1L, 3L, 5L), c(1L, 2L, 3L))
#'
#' @family metrics
#' @aliases trex_recall
#' @export metric_recall trex_recall
metric_recall <- function(selected_indices, true_support) {
  .owns_texts("metric_recall")
  .no_flags(selected_indices = selected_indices, true_support = true_support)
  rcpp_metric_recall(selected_indices, true_support)
}


#' F1 score of a precision and a recall
#'
#' @description The harmonic mean of a given precision and a given recall. [metric_f1()] computes
#'   the F1 score of a selection.
#'
#' @param precision The precision, a single number.
#' @param recall The recall, a single number.
#'
#' @return The F1 score, and 0 when both values are 0.
#'
#' @examples
#' metric_f1_score(0.8, 0.5)
#'
#' @family metrics
#' @export
metric_f1_score <- function(precision, recall) {
  .owns_texts("metric_f1_score")
  single <- function(value) is.numeric(value) && length(value) == 1L
  if (!single(precision) || !single(recall)) {
    .stop_text("precision and recall must each be a single number.")
  }
  rcpp_metric_f1_score(precision, recall)
}


#' F1 score of a selection
#'
#' @description The harmonic mean of the precision and the recall of a selection.
#'
#' @details
#' The F1 score is 0 when no selected variable is active.
#'
#' @inheritParams metric_true_positives
#'
#' @return The F1 score, a number between 0 and 1.
#'
#' @examples
#' metric_f1(c(1L, 3L, 5L), c(1L, 2L, 3L))
#'
#' @family metrics
#' @export
metric_f1 <- function(selected_indices, true_support) {
  .owns_texts("metric_f1")
  .no_flags(selected_indices = selected_indices, true_support = true_support)
  rcpp_metric_f1(selected_indices, true_support)
}


# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------

#' All counts and rates of a selection in one call
#'
#' @description The three counts, the FDP, the TPP, the precision and the F1 score of a selection,
#'   for the loop of a simulation study.
#'
#' @details
#' Every entry has the value of the function of its name, with the same values for an empty
#' selection and an empty true support. The TPP equals the recall.
#'
#' @inheritParams metric_true_positives
#'
#' @return A named numeric vector with the entries `true_positives`, `false_positives`,
#'   `false_negatives`, `fdp`, `tpp`, `precision` and `f1`.
#'
#' @examples
#' s <- metric_summary(c(1L, 3L, 5L), c(1L, 2L, 3L))
#' s[["fdp"]]
#'
#' # A study has one column per run, and its row means estimate the FDR and the TPR
#' set.seed(1)
#' runs <- replicate(5, metric_summary(sample(10, 4), 1:3))
#' rowMeans(runs)[c("fdp", "tpp")]
#'
#' @family metrics
#' @export
metric_summary <- function(selected_indices, true_support) {
  .owns_texts("metric_summary")
  .no_flags(selected_indices = selected_indices, true_support = true_support)
  rcpp_metric_summary(selected_indices, true_support)
}
