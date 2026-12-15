#' @title Z-Score Scaler
#'
#' @description Standardizes features by removing the mean and scaling to unit
#'   variance (Bessel-corrected, n - 1). The `center`/`scale` arguments follow
#'   R's \code{\link[base]{scale}()}: with \code{center = FALSE, scale = TRUE}
#'   columns are divided by the root-mean-square around 0.
#'
#' @details The \code{*_inplace} methods write into \code{X} itself (zero-copy),
#'   so \code{X} is a matrix in double storage. Another input, such as an
#'   integer matrix or a data frame, stops with an error, because a coerced
#'   copy would be scaled in place of the object of the caller.
#'   \code{transform_inplace()} and \code{inverse_transform_inplace()} return
#'   \code{NULL} invisibly and \code{fit_transform_inplace()} the scaler, as
#'   the C++ library and the Python package do. \code{transform()},
#'   \code{fit_transform()} and \code{inverse_transform()} take any numeric
#'   input and return a scaled copy. An in-place method writes into the memory
#'   of the matrix, so every name of that matrix changes: after
#'   \code{Y <- X} it scales \code{Y} as well, and a matrix that a function
#'   received as an argument is scaled for its caller. Copy first, for example
#'   with \code{X + 0}, where the unscaled matrix is still needed. \code{X} may
#'   also be an
#'   \code{mmap_matrix} created by \code{\link{mem_matrix}} /
#'   \code{\link{mem_matrix_from}}: the disk-backed buffer is then
#'   bound zero-copy through the same Eigen map interface and modified in
#'   place on disk. The methods that write need the handle open in
#'   \code{"READ_WRITE"} mode. \code{fit()} only reads and takes a handle
#'   opened in \code{"READ_ONLY"} mode as well.
#'
#'   A column whose scale statistic lies below \code{thresh} of \code{fit()}
#'   (an absolute bound, 1e-12 unless given) keeps the scale 1: it is centered
#'   and not divided, and \code{get_dropped_indices()} names it.
#'   \code{\link{ml_pca}()} and \code{\link{ml_ridge_cv}()} keep a constant
#'   column by rules of their own, which their help pages describe.
#'
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(50 * 5), 50, 5)
#' scaler <- ml_zscore_scaler()
#' scaler$fit(X)
#' scaler$transform_inplace(X)   # X itself is standardized now
#' scaler$get_centers()
#'
#' @family ML methods
#' @name MLZScoreScaler
#' @export MLZScoreScaler
.MLZScoreScaler <- R6::R6Class("MLZScoreScaler",
  private = list(
    cpp_ptr = NULL
  ),
  public = list(

    #' @description Initialize the MLZScoreScaler
    #'
    #' @param center Logical, whether to center columns to mean 0 (default: TRUE)
    #' @param scale Logical, whether to scale columns to unit SD (default: TRUE);
    #'   around 0 instead of the mean when \code{center = FALSE}, as in R's scale().
    #' @param n_threads Integer, the thread budget of the column passes
    #'   (\code{NULL}, the default: the library's default budget,
    #'   \code{\link{trex_get_num_threads}()}, initially 1).
    initialize = function(center = TRUE, scale = TRUE, n_threads = NULL) {
      .owns_texts("ZScoreScaler")
      private$cpp_ptr <- zscore_scaler_create(center, scale, resolve_n_threads(n_threads))
    },

    #' @description Return a scaled copy of \code{X}. \code{X} stays unchanged.
    #'
    #' @param X Numeric matrix, or an \code{mmap_matrix}, whose copy in memory is scaled.
    #'
    #' @return The scaled copy, a numeric matrix.
    transform = function(X) {
      Y <- .copy_to_scale(X)
      zscore_scaler_transform_inplace(private$cpp_ptr, Y)
      Y
    },

    #' @description Fit on \code{X} and return a scaled copy of it. \code{X} stays unchanged.
    #'
    #' @param X Numeric matrix, or an \code{mmap_matrix}, whose copy in memory is fitted and scaled.
    #' @param thresh Double, lower bound for the scale statistic (default: 1e-12).
    #' @param ... Takes the old name \code{threshold} of the argument \code{thresh} for one release.
    #'   The old name is deprecated and warns.
    #'
    #' @return The scaled copy, a numeric matrix.
    fit_transform = function(X, thresh = 1e-12, ...) {
      .owns_texts("ZScoreScaler: fit_transform()")
      thresh <- .old_argument("MLZScoreScaler$fit_transform", sys.call(), list(...), thresh)
      .no_flags_at_numbers()
      Y <- .copy_to_scale(X)
      zscore_scaler_fit_transform_inplace(private$cpp_ptr, Y, thresh)
      Y
    },

    #' @description Return an unscaled copy of \code{X_scaled}. \code{X_scaled} stays unchanged.
    #'
    #' @param X_scaled Numeric matrix, or an \code{mmap_matrix}, whose copy in memory is unscaled.
    #'
    #' @return The unscaled copy, a numeric matrix.
    inverse_transform = function(X_scaled) {
      Y <- .copy_to_scale(X_scaled)
      zscore_scaler_inverse_transform_inplace(private$cpp_ptr, Y)
      Y
    },

    #' @description The thread budget of the column passes.
    #'
    #' @return Integer, at least 1.
    get_num_threads = function() {
      zscore_scaler_get_num_threads(private$cpp_ptr)
    },

    #' @description Set the thread budget of the column passes.
    #'
    #' @param n_threads Integer, at least 1.
    #'
    #' @return The object, invisibly.
    set_num_threads = function(n_threads) {
      .owns_texts("ZScoreScaler")
      zscore_scaler_set_num_threads(private$cpp_ptr, .n_threads_value(n_threads))
      invisible(self)
    },

    #' @description Compute the centers and scales to be used for later scaling.
    #'
    #' @param X A numeric matrix (n x p) or an \code{mmap_matrix} in any mode:
    #'   \code{fit()} only reads.
    #' @param thresh Double, lower bound for the scale statistic (default: 1e-12).
    #' @param ... Takes the old name \code{threshold} of the argument \code{thresh} for one release.
    #'   The old name is deprecated and warns.
    #'
    #' @return The scaler, invisibly.
    fit = function(X, thresh = 1e-12, ...) {
      .owns_texts("ZScoreScaler: fit()")
      thresh <- .old_argument("MLZScoreScaler$fit", sys.call(), list(...), thresh)
      .no_flags_at_numbers()
      if (inherits(X, "mmap_matrix")) {
        zscore_scaler_fit_mmap(private$cpp_ptr, X, thresh)
      } else {
        X <- .as_double_matrix(X)
        zscore_scaler_fit(private$cpp_ptr, X, thresh)
      }
      invisible(self)
    },

    #' @description Perform standardization by centering and scaling in-place.
    #'
    #' @param X A numeric matrix (n x p) or an \code{mmap_matrix} in
    #'   \code{"READ_WRITE"} mode.
    #'
    #' @return Invisibly, \code{NULL}: \code{X} itself holds the scaled values.
    transform_inplace = function(X) {
      .owns_texts("ZScoreScaler: transform_inplace()")
      if (inherits(X, "mmap_matrix")) {
        zscore_scaler_transform_inplace_mmap(private$cpp_ptr, X)
      } else {
        .require_inplace_matrix(X, "X", "transform")
        zscore_scaler_transform_inplace(private$cpp_ptr, X)
      }
      invisible(NULL)
    },

    #' @description Inverse transform to original scale.
    #'
    #' @param X_scaled A numeric matrix (n x p) or an \code{mmap_matrix} in
    #'   \code{"READ_WRITE"} mode.
    #'
    #' @return Invisibly, \code{NULL}: \code{X_scaled} itself holds the unscaled values.
    inverse_transform_inplace = function(X_scaled) {
      .owns_texts("ZScoreScaler: inverse_transform_inplace()")
      .old_argument("MLZScoreScaler$inverse_transform_inplace", sys.call(), list(), NULL)
      if (inherits(X_scaled, "mmap_matrix")) {
        zscore_scaler_inverse_transform_inplace_mmap(private$cpp_ptr, X_scaled)
      } else {
        .require_inplace_matrix(X_scaled, "X_scaled", "inverse_transform")
        zscore_scaler_inverse_transform_inplace(private$cpp_ptr, X_scaled)
      }
      invisible(NULL)
    },

    #' @description Fit and transform in one call, like R's scale().
    #'
    #' @param X A numeric matrix (n x p) or an \code{mmap_matrix} in
    #'   \code{"READ_WRITE"} mode.
    #' @param thresh Double, lower bound for the scale statistic (default: 1e-12).
    #' @param ... Takes the old name \code{threshold} of the argument \code{thresh} for one release.
    #'   The old name is deprecated and warns.
    #'
    #' @return The object, invisibly: \code{X} itself holds the scaled values.
    fit_transform_inplace = function(X, thresh = 1e-12, ...) {
      .owns_texts("ZScoreScaler: fit_transform_inplace()")
      thresh <- .old_argument("MLZScoreScaler$fit_transform_inplace", sys.call(), list(...), thresh)
      .no_flags_at_numbers()
      if (inherits(X, "mmap_matrix")) {
        zscore_scaler_fit_transform_inplace_mmap(private$cpp_ptr, X, thresh)
      } else {
        .require_inplace_matrix(X, "X", "fit_transform")
        zscore_scaler_fit_transform_inplace(private$cpp_ptr, X, thresh)
      }
      invisible(self)
    },

    #' @description Check if scaler is fitted.
    #'
    #' @return \code{TRUE} if the scaler has been fitted.
    is_fitted = function() {
      zscore_scaler_is_fitted(private$cpp_ptr)
    },

    #' @description Get dropped (degenerate) column indices. These columns get
    #'   scale factor 1 and are still centered (sklearn semantics).
    #'
    #' @return Integer vector, the positions of the dropped columns, counted from 1.
    get_dropped_indices = function() {
      # Convert 0-based Cpp column indices to 1-based R convention
      as.integer(zscore_scaler_get_dropped_indices(private$cpp_ptr)) + 1L
    },

    #' @description Check if scaler centers data.
    #'
    #' @return \code{TRUE} if the scaler centers the columns.
    get_center = function() {
      zscore_scaler_get_center(private$cpp_ptr)
    },

    #' @description Check if scaler scales data to unit variance.
    #'
    #' @return \code{TRUE} if the scaler scales the columns.
    get_scale = function() {
      zscore_scaler_get_scale(private$cpp_ptr)
    },

    #' @description Get the learned centers (column means).
    #'
    #' @return A numeric vector with the center of each column (zeros if \code{center} is off).
    #'   Stops before \code{fit()}.
    get_centers = function() {
      zscore_scaler_get_centers(private$cpp_ptr)
    },

    #' @description Get the learned scales (standard deviations).
    #'
    #' @return A numeric vector with the scale factor of each column (ones if \code{scale} is off).
    #'   Stops before \code{fit()}.
    get_scales = function() {
      zscore_scaler_get_scales(private$cpp_ptr)
    },

    #' @description Save model state to file.
    #'
    #' @param filename String path to save output.
    #'
    #' @return The scaler, invisibly.
    save = function(filename) {
      .owns_texts("ZScoreScaler: save()")
      .filename_argument(filename)
      zscore_scaler_save(private$cpp_ptr, filename)
      invisible(self)
    },

    #' @description Load model state from file.
    #'
    #' @param filename String path to load input from.
    #'
    #' @return The scaler, invisibly.
    load = function(filename) {
      .owns_texts("ZScoreScaler: load()")
      .filename_argument(filename)
      zscore_scaler_load(private$cpp_ptr, filename)
      invisible(self)
    }
  )
)


#' Construct a z-score scaler
#'
#' @description Constructs an object of the class [MLZScoreScaler], whose page lists its methods.
#'   The class name stays as the old way to construct it for one release:
#'   \code{MLZScoreScaler$new()} is deprecated and warns.
#'
#' @param center Logical, whether to center columns to mean 0 (default: TRUE)
#' @param scale Logical, whether to scale columns to unit SD (default: TRUE);
#'   around 0 instead of the mean when \code{center = FALSE}, as in R's scale().
#' @param n_threads Integer, the thread budget of the column passes
#'   (\code{NULL}, the default: the library's default budget,
#'   \code{\link{trex_get_num_threads}()}, initially 1).
#'
#' @return An object of the class [MLZScoreScaler].
#'
#' @examples
#' scaler <- ml_zscore_scaler()
#' scaler$fit(matrix(rnorm(20), 5, 4))
#' scaler$get_scales()
#'
#' @family ML methods
#' @export
ml_zscore_scaler <- function(center = TRUE, scale = TRUE, n_threads = NULL) {
  .MLZScoreScaler$new(center = center, scale = scale, n_threads = n_threads)
}


#' @title Lp-Norm Scaler
#'
#' @description Scales input features to unit norm based on the chosen L1 or
#'   L2 formulation. The `center`/`scale` arguments follow R's
#'   \code{\link[base]{scale}()}: the norm is computed around the applied
#'   center (around 0 when \code{center = FALSE}).
#'
#' @details The \code{*_inplace} methods write into \code{X} itself (zero-copy),
#'   so \code{X} is a matrix in double storage. Another input, such as an
#'   integer matrix or a data frame, stops with an error, because a coerced
#'   copy would be scaled in place of the object of the caller.
#'   \code{transform_inplace()} and \code{inverse_transform_inplace()} return
#'   \code{NULL} invisibly and \code{fit_transform_inplace()} the scaler, as
#'   the C++ library and the Python package do. \code{transform()},
#'   \code{fit_transform()} and \code{inverse_transform()} take any numeric
#'   input and return a scaled copy. An in-place method writes into the memory
#'   of the matrix, so every name of that matrix changes: after
#'   \code{Y <- X} it scales \code{Y} as well, and a matrix that a function
#'   received as an argument is scaled for its caller. Copy first, for example
#'   with \code{X + 0}, where the unscaled matrix is still needed. \code{X} may
#'   also be an
#'   \code{mmap_matrix} created by \code{\link{mem_matrix}} /
#'   \code{\link{mem_matrix_from}}: the disk-backed buffer is then
#'   bound zero-copy through the same Eigen map interface and modified in
#'   place on disk. The methods that write need the handle open in
#'   \code{"READ_WRITE"} mode. \code{fit()} only reads and takes a handle
#'   opened in \code{"READ_ONLY"} mode as well.
#'
#'   A column whose scale statistic lies below \code{thresh} of \code{fit()}
#'   (an absolute bound, 1e-12 unless given) keeps the scale 1: it is centered
#'   and not divided, and \code{get_dropped_indices()} names it.
#'   \code{\link{ml_pca}()} and \code{\link{ml_ridge_cv}()} keep a constant
#'   column by rules of their own, which their help pages describe.
#'
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(50 * 5), 50, 5)
#' scaler <- ml_lp_norm_scaler(norm_type = "L2")
#' scaler$fit(X)
#' scaler$transform_inplace(X)   # X itself has unit columns now
#'
#' @family ML methods
#' @name MLLpNormScaler
#' @export MLLpNormScaler
.MLLpNormScaler <- R6::R6Class("MLLpNormScaler",
  private = list(
    cpp_ptr = NULL
  ),
  public = list(

    #' @description Initialize the MLLpNormScaler
    #'
    #' @param norm_type The norm, \code{"L1"} or \code{"L2"} (default), in any case. The numbers 1 and
    #'   2 of the versions before are deprecated.
    #' @param center Logical, whether to center columns to mean 0 (default: TRUE)
    #' @param scale Logical, whether to scale columns to unit Lp norm (default: TRUE)
    #' @param n_threads Integer, the thread budget of the column passes
    #'   (\code{NULL}, the default: the library's default budget,
    #'   \code{\link{trex_get_num_threads}()}, initially 1).
    initialize = function(norm_type = "L2", center = TRUE, scale = TRUE, n_threads = NULL) {
      .owns_texts("LpNormScaler")
      norm_type <- .match_enum(norm_type, c("L1", "L2"), "norm_type", .OLD_VALUES$ml_lp_norm_scaler$norm_type)
      private$cpp_ptr <- lpnorm_scaler_create(if (norm_type == "L1") 1L else 2L, center, scale,
                                              resolve_n_threads(n_threads))
    },

    #' @description Return a scaled copy of \code{X}. \code{X} stays unchanged.
    #'
    #' @param X Numeric matrix, or an \code{mmap_matrix}, whose copy in memory is scaled.
    #'
    #' @return The scaled copy, a numeric matrix.
    transform = function(X) {
      Y <- .copy_to_scale(X)
      lpnorm_scaler_transform_inplace(private$cpp_ptr, Y)
      Y
    },

    #' @description Fit on \code{X} and return a scaled copy of it. \code{X} stays unchanged.
    #'
    #' @param X Numeric matrix, or an \code{mmap_matrix}, whose copy in memory is fitted and scaled.
    #' @param thresh Double, lower bound for the scale statistic (default: 1e-12).
    #' @param ... Takes the old name \code{threshold} of the argument \code{thresh} for one release.
    #'   The old name is deprecated and warns.
    #'
    #' @return The scaled copy, a numeric matrix.
    fit_transform = function(X, thresh = 1e-12, ...) {
      .owns_texts("LpNormScaler: fit_transform()")
      thresh <- .old_argument("MLLpNormScaler$fit_transform", sys.call(), list(...), thresh)
      .no_flags_at_numbers()
      Y <- .copy_to_scale(X)
      lpnorm_scaler_fit_transform_inplace(private$cpp_ptr, Y, thresh)
      Y
    },

    #' @description Return an unscaled copy of \code{X_scaled}. \code{X_scaled} stays unchanged.
    #'
    #' @param X_scaled Numeric matrix, or an \code{mmap_matrix}, whose copy in memory is unscaled.
    #'
    #' @return The unscaled copy, a numeric matrix.
    inverse_transform = function(X_scaled) {
      Y <- .copy_to_scale(X_scaled)
      lpnorm_scaler_inverse_transform_inplace(private$cpp_ptr, Y)
      Y
    },

    #' @description The thread budget of the column passes.
    #'
    #' @return Integer, at least 1.
    get_num_threads = function() {
      lpnorm_scaler_get_num_threads(private$cpp_ptr)
    },

    #' @description Set the thread budget of the column passes.
    #'
    #' @param n_threads Integer, at least 1.
    #'
    #' @return The object, invisibly.
    set_num_threads = function(n_threads) {
      .owns_texts("LpNormScaler")
      lpnorm_scaler_set_num_threads(private$cpp_ptr, .n_threads_value(n_threads))
      invisible(self)
    },

    #' @description Compute the norm parameters.
    #'
    #' @param X A numeric matrix (n x p) or an \code{mmap_matrix} in any mode:
    #'   \code{fit()} only reads.
    #' @param thresh Double, lower bound for the scale statistic (default: 1e-12).
    #' @param ... Takes the old name \code{threshold} of the argument \code{thresh} for one release.
    #'   The old name is deprecated and warns.
    #'
    #' @return The scaler, invisibly.
    fit = function(X, thresh = 1e-12, ...) {
      .owns_texts("LpNormScaler: fit()")
      thresh <- .old_argument("MLLpNormScaler$fit", sys.call(), list(...), thresh)
      .no_flags_at_numbers()
      if (inherits(X, "mmap_matrix")) {
        lpnorm_scaler_fit_mmap(private$cpp_ptr, X, thresh)
      } else {
        X <- .as_double_matrix(X)
        lpnorm_scaler_fit(private$cpp_ptr, X, thresh)
      }
      invisible(self)
    },

    #' @description Perform standardization in-place.
    #'
    #' @param X A numeric matrix (n x p) or an \code{mmap_matrix} in
    #'   \code{"READ_WRITE"} mode.
    #'
    #' @return Invisibly, \code{NULL}: \code{X} itself holds the scaled values.
    transform_inplace = function(X) {
      .owns_texts("LpNormScaler: transform_inplace()")
      if (inherits(X, "mmap_matrix")) {
        lpnorm_scaler_transform_inplace_mmap(private$cpp_ptr, X)
      } else {
        .require_inplace_matrix(X, "X", "transform")
        lpnorm_scaler_transform_inplace(private$cpp_ptr, X)
      }
      invisible(NULL)
    },

    #' @description Inverse transform to original scale.
    #'
    #' @param X_scaled A numeric matrix (n x p) or an \code{mmap_matrix} in
    #'   \code{"READ_WRITE"} mode.
    #'
    #' @return Invisibly, \code{NULL}: \code{X_scaled} itself holds the unscaled values.
    inverse_transform_inplace = function(X_scaled) {
      .owns_texts("LpNormScaler: inverse_transform_inplace()")
      .old_argument("MLLpNormScaler$inverse_transform_inplace", sys.call(), list(), NULL)
      if (inherits(X_scaled, "mmap_matrix")) {
        lpnorm_scaler_inverse_transform_inplace_mmap(private$cpp_ptr, X_scaled)
      } else {
        .require_inplace_matrix(X_scaled, "X_scaled", "inverse_transform")
        lpnorm_scaler_inverse_transform_inplace(private$cpp_ptr, X_scaled)
      }
      invisible(NULL)
    },

    #' @description Fit and transform in one call, like R's scale().
    #'
    #' @param X A numeric matrix (n x p) or an \code{mmap_matrix} in
    #'   \code{"READ_WRITE"} mode.
    #' @param thresh Double, lower bound for the scale statistic (default: 1e-12).
    #' @param ... Takes the old name \code{threshold} of the argument \code{thresh} for one release.
    #'   The old name is deprecated and warns.
    #'
    #' @return The object, invisibly: \code{X} itself holds the scaled values.
    fit_transform_inplace = function(X, thresh = 1e-12, ...) {
      .owns_texts("LpNormScaler: fit_transform_inplace()")
      thresh <- .old_argument("MLLpNormScaler$fit_transform_inplace", sys.call(), list(...), thresh)
      .no_flags_at_numbers()
      if (inherits(X, "mmap_matrix")) {
        lpnorm_scaler_fit_transform_inplace_mmap(private$cpp_ptr, X, thresh)
      } else {
        .require_inplace_matrix(X, "X", "fit_transform")
        lpnorm_scaler_fit_transform_inplace(private$cpp_ptr, X, thresh)
      }
      invisible(self)
    },

    #' @description Check if scaler is fitted.
    #'
    #' @return \code{TRUE} if the scaler has been fitted.
    is_fitted = function() {
      lpnorm_scaler_is_fitted(private$cpp_ptr)
    },

    #' @description Get dropped (degenerate) column indices. These columns get
    #'   scale factor 1 and are still centered (sklearn semantics).
    #'
    #' @return Integer vector, the positions of the dropped columns, counted from 1.
    get_dropped_indices = function() {
      # Convert 0-based Cpp column indices to 1-based R convention
      as.integer(lpnorm_scaler_get_dropped_indices(private$cpp_ptr)) + 1L
    },

    #' @description Get the learned centers (column means).
    #'
    #' @return A numeric vector with the center of each column (zeros if \code{center} is off).
    #'   Stops before \code{fit()}.
    get_centers = function() {
      lpnorm_scaler_get_centers(private$cpp_ptr)
    },

    #' @description Get the learned scales.
    #'
    #' @return A numeric vector with the scale factor of each column (ones if \code{scale} is off).
    #'   Stops before \code{fit()}.
    get_scales = function() {
      lpnorm_scaler_get_scales(private$cpp_ptr)
    },

    #' @description Check if scaler centers data.
    #'
    #' @return \code{TRUE} if the scaler centers the columns.
    get_center = function() {
      lpnorm_scaler_get_center(private$cpp_ptr)
    },

    #' @description Check if scaler scales data to unit norm.
    #'
    #' @return \code{TRUE} if the scaler scales the columns.
    get_scale = function() {
      lpnorm_scaler_get_scale(private$cpp_ptr)
    },

    #' @description Get the norm of the scaler.
    #'
    #' @return \code{"L1"} or \code{"L2"}.
    get_norm_type = function() {
      if (lpnorm_scaler_get_norm_type(private$cpp_ptr) == 1L) "L1" else "L2"
    },

    #' @description Save model state to file.
    #'
    #' @param filename String path to save output.
    #'
    #' @return The scaler, invisibly.
    save = function(filename) {
      .owns_texts("LpNormScaler: save()")
      .filename_argument(filename)
      lpnorm_scaler_save(private$cpp_ptr, filename)
      invisible(self)
    },

    #' @description Load model state from file.
    #'
    #' @param filename String path to load input from.
    #'
    #' @return The scaler, invisibly.
    load = function(filename) {
      .owns_texts("LpNormScaler: load()")
      .filename_argument(filename)
      lpnorm_scaler_load(private$cpp_ptr, filename)
      invisible(self)
    }
  )
)


#' Construct an Lp-norm scaler
#'
#' @description Constructs an object of the class [MLLpNormScaler], whose page lists its methods.
#'   The class name stays as the old way to construct it for one release:
#'   \code{MLLpNormScaler$new()} is deprecated and warns.
#'
#' @param norm_type The norm, \code{"L1"} or \code{"L2"} (default), in any case. The numbers 1 and 2 of
#'   the versions before are deprecated.
#' @param center Logical, whether to center columns to mean 0 (default: TRUE)
#' @param scale Logical, whether to scale columns to unit Lp norm (default: TRUE)
#' @param n_threads Integer, the thread budget of the column passes
#'   (\code{NULL}, the default: the library's default budget,
#'   \code{\link{trex_get_num_threads}()}, initially 1).
#'
#' @return An object of the class [MLLpNormScaler].
#'
#' @examples
#' scaler <- ml_lp_norm_scaler(norm_type = "L2")
#' scaler$fit(matrix(rnorm(20), 5, 4))
#' scaler$get_scales()
#'
#' @family ML methods
#' @export
ml_lp_norm_scaler <- function(norm_type = "L2", center = TRUE, scale = TRUE, n_threads = NULL) {
  .MLLpNormScaler$new(norm_type = norm_type, center = center, scale = scale, n_threads = n_threads)
}



#' @title Ridge Regression with Cross-Validation
#'
#' @description Performs explicit K-Fold cross-validation for Ridge Regression model selection.
#'
#' @details A column whose L2 norm after centering lies below 1e-10 times the largest column norm keeps
#'   the scale 1, on the full data and in every fold, so it is centered and not divided. The bound is
#'   relative and fixed, and no method names such a column. The scalers
#'   (\code{\link{ml_zscore_scaler}()}, \code{\link{ml_lp_norm_scaler}()}) take an absolute bound from the
#'   caller and name the columns.
#'
#' @references
#' A. E. Hoerl and R. W. Kennard, "Ridge regression: Biased estimation for nonorthogonal problems,"
#'   Technometrics, vol. 42, no. 1, pp. 80–86, 2000, doi: 10.1080/00401706.2000.10485983 (Reprint of the 1970
#'   article in the Special 40th Anniversary Issue).
#'
#' G. Guennebaud, B. Jacob et al., Eigen v3, https://libeigen.gitlab.io/, 2010.
#'
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(50 * 5), 50, 5)
#' y <- X[, 1] * 2 + rnorm(50)
#' cv <- ml_ridge_cv()
#' cv$fit(X, y, n_folds = 5)
#' cv$get_cv_min()
#' cv$is_selection_at_grid_edge()   # FALSE: the picks are interior grid points
#'
#' @family ML methods
#' @name MLRidgeCV
#' @export MLRidgeCV
.MLRidgeCV <- R6::R6Class("MLRidgeCV",
  private = list(
    cpp_ptr = NULL
  ),
  public = list(
    #' @description Initialize the MLRidgeCV object.
    #' @param low_memory Logical (default \code{FALSE}). \code{FALSE}: each
    #'   fold gathers and standardizes its training rows and takes a thin SVD
    #'   (about three to four copies of X in flight). \code{TRUE}: the dual
    #'   (kernel) form — n x n kernels accumulated from column blocks of X read
    #'   in place (an \code{mmap_matrix} included, \code{"READ_ONLY"}
    #'   suffices), no p-dimensional coefficients; same estimator, grid and
    #'   rank rule, agreement to numerical precision; memory O(n^2) instead of
    #'   O(n p), the route for p >> n.
    #' @param n_threads Integer, the thread budget (\code{NULL}, the default:
    #'   the library's default budget, \code{\link{trex_get_num_threads}()},
    #'   initially 1). A fit runs its products at one thread, so its numbers
    #'   are the same for every budget.
    initialize = function(low_memory = FALSE, n_threads = NULL) {
      .owns_texts("RidgeCV")
      private$cpp_ptr <- ridge_cv_create(.flag(low_memory, "low_memory"), resolve_n_threads(n_threads))
    },

    #' @description The thread budget that \code{$set_num_threads()} stored. A fit runs at one thread.
    #'
    #' @return Integer, at least 1.
    get_num_threads = function() {
      ridge_cv_get_num_threads(private$cpp_ptr)
    },

    #' @description Set the thread budget. A fit runs its products at one thread, so the budget changes
    #'   nothing.
    #'
    #' @param n_threads Integer, at least 1.
    #'
    #' @return The object, invisibly.
    set_num_threads = function(n_threads) {
      .owns_texts("RidgeCV")
      ridge_cv_set_num_threads(private$cpp_ptr, .n_threads_value(n_threads))
      invisible(self)
    },

    #' @description Whether the next fit runs in the low-memory mode, see \code{low_memory} of
    #'   \code{\link{ml_ridge_cv}()}.
    #'
    #' @return Logical.
    is_low_memory = function() {
      ridge_cv_is_low_memory(private$cpp_ptr)
    },

    #' @description Set the low-memory mode of the next fit, see \code{low_memory} of
    #'   \code{\link{ml_ridge_cv}()}.
    #'
    #' @param low_memory Logical.
    #'
    #' @return The object, invisibly.
    set_low_memory = function(low_memory) {
      .owns_texts("RidgeCV")
      low_memory <- .flag(low_memory, "low_memory")
      ridge_cv_set_low_memory(private$cpp_ptr, low_memory)
      invisible(self)
    },

    #' @description Fit the CV model.
    #'
    #' @param X Predictor matrix, or an \code{mmap_matrix} created by
    #'   \code{\link{mem_matrix}} / \code{\link{mem_matrix_from}}
    #'   (bound zero-copy; \code{"READ_ONLY"} mode suffices since the fit does
    #'   not modify \code{X}).
    #' @param y Response vector.
    #' @param n_folds Number of folds (default 10).
    #' @param n_lambda Number of lambdas in the path (default 100).
    #' @param lambda_ratio Ratio of max to min lambda (default 1000).
    #' @param seed Random seed for CV splits (default 0), a whole number from 0 to 4294967295.
    #'
    #' @return The object, invisibly.
    fit = function(X, y, n_folds = 10, n_lambda = 100, lambda_ratio = 1000.0, seed = 0) {
      .owns_texts("RidgeCV: fit()")
      .no_flags_at_numbers()
      if (inherits(X, "mmap_matrix")) {
        .numeric_arguments(y = y)
        ridge_cv_fit_mmap(private$cpp_ptr, X, as.numeric(y), .whole_number(n_folds, "n_folds"),
                          .whole_number(n_lambda, "n_lambda"), as.numeric(lambda_ratio), as.numeric(seed))
        return(invisible(self))
      }
      X <- .as_double_matrix(X)
      .numeric_arguments(y = y)
      ridge_cv_fit(private$cpp_ptr, X, as.numeric(y), .whole_number(n_folds, "n_folds"),
                   .whole_number(n_lambda, "n_lambda"), as.numeric(lambda_ratio), as.numeric(seed))

      invisible(self)
    },

    #' @description Get lambda that minimizes CV error.
    #'
    #' @return The lambda, a single number on the scale of the grid of \code{get_lambdas()}. It is not the
    #'   \code{lambda2} of a T-Rex selector: T-Rex+GVS multiplies the pick of its rule by \code{p / 2} to
    #'   get its \code{lambda2}, and by \code{n - 1} as well under \code{scaling_mode = "ZSCORE"}.
    get_cv_min = function() {
      ridge_cv_min(private$cpp_ptr)
    },

    #' @description Deprecated. Use \code{get_cv_min()}.
    #'
    #' @return The value of \code{get_cv_min()}.
    cv_min = function() {
      .warn_deprecated("MLRidgeCV$cv_min()", "get_cv_min()")
      self$get_cv_min()
    },

    #' @description Get 1SE rule lambda.
    #'
    #' @return The lambda, a single number on the scale of \code{get_cv_min()}.
    get_cv_1se = function() {
      ridge_cv_1se(private$cpp_ptr)
    },

    #' @description Deprecated. Use \code{get_cv_1se()}.
    #'
    #' @return The value of \code{get_cv_1se()}.
    cv_1se = function() {
      .warn_deprecated("MLRidgeCV$cv_1se()", "get_cv_1se()")
      self$get_cv_1se()
    },

    #' @description Get index of minimum CV error.
    #'
    #' @return The position of that lambda in \code{get_lambdas()}, counted from 1.
    get_index_min = function() {
      # Add 1 since R is 1-indexed
      ridge_cv_index_min(private$cpp_ptr) + 1L
    },

    #' @description Deprecated. Use \code{get_index_min()}.
    #'
    #' @return The value of \code{get_index_min()}.
    index_min = function() {
      .warn_deprecated("MLRidgeCV$index_min()", "get_index_min()")
      self$get_index_min()
    },

    #' @description Get index of 1SE rule lambda.
    #'
    #' @return The position of that lambda in \code{get_lambdas()}, counted from 1.
    get_index_1se = function() {
      # Add 1 since R is 1-indexed
      ridge_cv_index_1se(private$cpp_ptr) + 1L
    },

    #' @description Deprecated. Use \code{get_index_1se()}.
    #'
    #' @return The value of \code{get_index_1se()}.
    index_1se = function() {
      .warn_deprecated("MLRidgeCV$index_1se()", "get_index_1se()")
      self$get_index_1se()
    },

    #' @description Get the sequence of lambdas used, in ascending order.
    #'
    #' @return Numeric vector, the grid of the penalty weights.
    get_lambdas = function() {
      ridge_cv_get_lambdas(private$cpp_ptr)
    },

    #' @description Get the CV mean squared errors for each lambda.
    #'
    #' @return A numeric vector with the mean CV error of each lambda of \code{get_lambdas()}.
    get_cv_mse = function() {
      ridge_cv_get_cv_errors(private$cpp_ptr)
    },

    #' @description Deprecated. Use \code{get_cv_mse()}.
    #'
    #' @return The value of \code{get_cv_mse()}.
    get_cv_errors = function() {
      .warn_deprecated("MLRidgeCV$get_cv_errors()", "get_cv_mse()")
      self$get_cv_mse()
    },

    #' @description Get the standard error of the CV errors.
    #'
    #' @return A numeric vector with the standard error of the mean CV error of each lambda.
    get_cv_sem = function() {
      ridge_cv_get_cv_std(private$cpp_ptr)
    },

    #' @description Deprecated. Use \code{get_cv_sem()}.
    #'
    #' @return The value of \code{get_cv_sem()}.
    get_cv_std = function() {
      .warn_deprecated("MLRidgeCV$get_cv_std()", "get_cv_sem()")
      self$get_cv_sem()
    },

    #' @description Whether the smallest training fold has p >= n_train, so
    #'   the lambda -> 0 end of the grid tends to the minimum-norm
    #'   interpolator instead of an ordinary least-squares fit. The curve
    #'   still has a genuine interior minimum in that regime; together with
    #'   \code{is_selection_at_grid_edge()} it tells whether \code{get_cv_min()} is
    #'   a real minimum or the grid running out.
    #'
    #' @return Logical.
    is_interpolating = function() {
      ridge_cv_interpolates(private$cpp_ptr)
    },

    #' @description Deprecated. Use \code{is_interpolating()}.
    #'
    #' @return The value of \code{is_interpolating()}.
    interpolates = function() {
      .warn_deprecated("MLRidgeCV$interpolates()", "is_interpolating()")
      self$is_interpolating()
    },

    #' @description Whether \code{get_cv_min()} or \code{get_cv_1se()} landed on the
    #'   first or the last grid point. The pick is then the grid boundary,
    #'   not an optimum, and \code{lambda_ratio} or \code{n_lambda} need
    #'   widening.
    #'
    #' @return Logical.
    is_selection_at_grid_edge = function() {
      ridge_cv_selection_at_grid_edge(private$cpp_ptr)
    },

    #' @description Deprecated. Use \code{is_selection_at_grid_edge()}.
    #'
    #' @return The value of \code{is_selection_at_grid_edge()}.
    selection_at_grid_edge = function() {
      .warn_deprecated("MLRidgeCV$selection_at_grid_edge()", "is_selection_at_grid_edge()")
      self$is_selection_at_grid_edge()
    }
  )
)


#' Construct a ridge regression with cross-validation
#'
#' @description Constructs an object of the class [MLRidgeCV], whose page lists its methods.
#'   The class name stays as the old way to construct it for one release:
#'   \code{MLRidgeCV$new()} is deprecated and warns.
#'
#' @param low_memory Logical (default \code{FALSE}). \code{FALSE}: each
#'   fold gathers and standardizes its training rows and takes a thin SVD
#'   (about three to four copies of X in flight). \code{TRUE}: the dual
#'   (kernel) form — n x n kernels accumulated from column blocks of X read
#'   in place (an \code{mmap_matrix} included, \code{"READ_ONLY"}
#'   suffices), no p-dimensional coefficients; same estimator, grid and
#'   rank rule, agreement to numerical precision; memory O(n^2) instead of
#'   O(n p), the route for p >> n.
#' @param n_threads Integer, the thread budget (\code{NULL}, the default: the library's default budget,
#'   \code{\link{trex_get_num_threads}()}, initially 1). A fit runs its products at one thread, so its
#'   numbers are the same for every budget.
#'
#' @return An object of the class [MLRidgeCV].
#'
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(50 * 5), 50, 5)
#' y <- X[, 1] * 2 + rnorm(50)
#' cv <- ml_ridge_cv()
#' cv$fit(X, y, n_folds = 5)
#' cv$get_cv_min()
#'
#' @family ML methods
#' @export
ml_ridge_cv <- function(low_memory = FALSE, n_threads = NULL) {
  .MLRidgeCV$new(low_memory = low_memory, n_threads = n_threads)
}


# Internal: a new matrix in memory with the values of X, which a transform of a scaler
# scales in place. X stays unchanged, and a memory-mapped matrix is read into memory.
.copy_to_scale <- function(X) {
  if (inherits(X, "mmap_matrix")) {
    return(as.matrix(X))
  }
  .as_double_matrix(X) + 0
}

# An in-place method writes into the memory of its argument, so it takes a matrix in double storage
# alone: a coerced copy would be scaled in place of the object of the caller.
.require_inplace_matrix <- function(X, arg, copying) {
  if (is.matrix(X) && is.double(X)) return(invisible(NULL))
  got <- if (is.matrix(X)) paste0("a matrix in ", storage.mode(X), " storage") else paste0("a ", class(X)[1L])
  .stop_text(arg, " must be a matrix in double storage or a memory-mapped matrix, because it is scaled in ",
             "place. Got: ", got, ". Call ", copying, "() for a scaled copy, or convert ", arg, " first.")
}


# ==============================================================================
# MLElasticNet
# ==============================================================================

#' @title Elastic Net (coordinate-descent path)
#'
#' @description Fits the elastic-net coefficient path via coordinate descent
#'   over a glmnet-style lambda grid (or an explicit grid). Reports coefficients
#'   in the original predictor scale, intercepts, the deviance-ratio path, and
#'   predictions for new data. The mixing parameter \code{alpha} interpolates
#'   between lasso (\code{alpha = 1}) and ridge (\code{alpha = 0}).
#'
#' @references
#' H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R. Stat. Soc. Ser. B
#'   Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005, doi: 10.1111/j.1467-9868.2005.00503.x.
#'
#' J. Friedman, T. Hastie, and R. Tibshirani, "Regularization paths for generalized linear models via
#'   coordinate descent," J. Stat. Softw., vol. 33, no. 1, pp. 1–22, 2010, doi: 10.18637/jss.v033.i01.
#'
#' @examples
#' set.seed(1)
#' n <- 50; p <- 8
#' X <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 + X[, 3] - X[, 5] + rnorm(n)
#' en <- ml_elastic_net()
#' en$fit(X, y, alpha = 1.0)
#' dim(en$get_coef())        # p x n_lambda
#' en$predict(X[1:5, ])
#'
#' @family ML methods
#' @name MLElasticNet
#' @export MLElasticNet
.MLElasticNet <- R6::R6Class("MLElasticNet",
  private = list(
    cpp_ptr = NULL
  ),
  public = list(
    #' @description Initialize the MLElasticNet object.
    #' @param low_memory Logical (default \code{FALSE}). \code{FALSE}: the
    #'   coordinate descent runs on a centered and standardized working copy of
    #'   X (one n x p matrix while fitting). \code{TRUE}: it runs on X itself
    #'   (an \code{mmap_matrix} is read in place, \code{"READ_ONLY"} suffices)
    #'   with no allocation of the size of X; same estimator and grid, the two
    #'   engines agree to rounding (about 1e-12 in the coefficients).
    #' @param n_threads Integer, the thread budget of the fit's matrix products
    #'   (\code{NULL}, the default: the library's default budget,
    #'   \code{\link{trex_get_num_threads}()}, initially 1).
    initialize = function(low_memory = FALSE, n_threads = NULL) {
      .owns_texts("ElasticNet")
      private$cpp_ptr <- enet_create(.flag(low_memory, "low_memory"), resolve_n_threads(n_threads))
    },

    #' @description The thread budget of the matrix products of the fit.
    #'
    #' @return Integer, at least 1.
    get_num_threads = function() {
      enet_get_num_threads(private$cpp_ptr)
    },

    #' @description Set the thread budget of the matrix products of the fit.
    #'
    #' @param n_threads Integer, at least 1.
    #'
    #' @return The object, invisibly.
    set_num_threads = function(n_threads) {
      .owns_texts("ElasticNet")
      enet_set_num_threads(private$cpp_ptr, .n_threads_value(n_threads))
      invisible(self)
    },

    #' @description Whether the next fit runs in the low-memory mode, see \code{low_memory} of
    #'   \code{\link{ml_elastic_net}()}.
    #'
    #' @return Logical.
    is_low_memory = function() {
      enet_is_low_memory(private$cpp_ptr)
    },

    #' @description Set the low-memory mode of the next fit, see \code{low_memory} of
    #'   \code{\link{ml_elastic_net}()}.
    #'
    #' @param low_memory Logical.
    #'
    #' @return The object, invisibly.
    set_low_memory = function(low_memory) {
      .owns_texts("ElasticNet")
      low_memory <- .flag(low_memory, "low_memory")
      enet_set_low_memory(private$cpp_ptr, low_memory)
      invisible(self)
    },

    #' @description Fit the EN path over an auto-generated glmnet-style grid.
    #'
    #' @param X Predictor matrix (n x p), or an \code{mmap_matrix} (bound
    #'   zero-copy; \code{"READ_ONLY"} suffices, the fit does not modify X).
    #' @param y Response vector (n).
    #' @param alpha Mixing in \code{[0, 1]}: 1 = lasso, 0 = ridge (default 1).
    #' @param n_lambda Grid size (default 100).
    #' @param lambda_min_ratio Ratio lambda_min/lambda_max; negative (default)
    #'   auto-selects glmnet's rule.
    #' @param standardize Standardize columns to unit SD (default TRUE).
    #' @param intercept Fit an unpenalized intercept (default TRUE).
    #' @param use_strong_rule Enable the sequential strong rule (default FALSE).
    #' @param max_iter Max CD sweeps per lambda (default 100000).
    #' @param tol Convergence tolerance (default 1e-7).
    #' @return Invisibly returns \code{self}.
    fit = function(X, y, alpha = 1.0, n_lambda = 100, lambda_min_ratio = -1.0,
                   standardize = TRUE, intercept = TRUE, use_strong_rule = FALSE,
                   max_iter = 100000, tol = 1e-7) {
      .owns_texts("ElasticNet: fit()")
      .no_flags_at_numbers()
      if (inherits(X, "mmap_matrix")) {
        .numeric_arguments(y = y)
        enet_fit_mmap(private$cpp_ptr, X, as.numeric(y), as.numeric(alpha),
                      .whole_number(n_lambda, "n_lambda"), as.numeric(lambda_min_ratio),
                      as.logical(standardize), as.logical(intercept),
                      as.logical(use_strong_rule), .whole_number(max_iter, "max_iter"), as.numeric(tol))
        return(invisible(self))
      }
      X <- .as_double_matrix(X)
      .numeric_arguments(y = y)
      enet_fit(private$cpp_ptr, X, as.numeric(y), as.numeric(alpha),
               .whole_number(n_lambda, "n_lambda"), as.numeric(lambda_min_ratio),
               as.logical(standardize), as.logical(intercept),
               as.logical(use_strong_rule), .whole_number(max_iter, "max_iter"), as.numeric(tol))
      invisible(self)
    },

    #' @description Fit the EN path at an explicit lambda grid (sorted
    #'   descending internally); use to evaluate at exactly glmnet's sequence.
    #'
    #' @param X Predictor matrix (n x p), or an \code{mmap_matrix} (zero-copy).
    #' @param y Response vector (n).
    #' @param lambda_grid Explicit lambda values (any order, > 0).
    #' @param alpha Mixing in \code{[0, 1]} (default 1).
    #' @param standardize Standardize columns to unit SD (default TRUE).
    #' @param intercept Fit an unpenalized intercept (default TRUE).
    #' @param use_strong_rule Enable the sequential strong rule (default FALSE).
    #' @param max_iter Max CD sweeps per lambda (default 100000).
    #' @param tol Convergence tolerance (default 1e-7).
    #' @return Invisibly returns \code{self}.
    fit_grid = function(X, y, lambda_grid, alpha = 1.0, standardize = TRUE,
                        intercept = TRUE, use_strong_rule = FALSE,
                        max_iter = 100000, tol = 1e-7) {
      .owns_texts("ElasticNet: fit_grid()")
      .no_flags_at_numbers()
      if (inherits(X, "mmap_matrix")) {
        .numeric_arguments(y = y, lambda_grid = lambda_grid)
        enet_fit_grid_mmap(private$cpp_ptr, X, as.numeric(y), as.numeric(lambda_grid),
                           as.numeric(alpha), as.logical(standardize),
                           as.logical(intercept), as.logical(use_strong_rule),
                           .whole_number(max_iter, "max_iter"), as.numeric(tol))
        return(invisible(self))
      }
      X <- .as_double_matrix(X)
      .numeric_arguments(y = y, lambda_grid = lambda_grid)
      enet_fit_grid(private$cpp_ptr, X, as.numeric(y), as.numeric(lambda_grid),
                    as.numeric(alpha), as.logical(standardize),
                    as.logical(intercept), as.logical(use_strong_rule),
                    .whole_number(max_iter, "max_iter"), as.numeric(tol))
      invisible(self)
    },

    #' @description Coefficient path in original predictor scale (p x n_lambda).
    #' @return Numeric matrix.
    get_coef = function() {
      enet_get_coef(private$cpp_ptr)
    },

    #' @description Intercept per lambda (zero if \code{intercept = FALSE}).
    #' @return Numeric vector.
    get_intercepts = function() {
      enet_get_intercepts(private$cpp_ptr)
    },

    #' @description Lambda grid actually used (descending).
    #' @return Numeric vector.
    get_lambdas = function() {
      enet_get_lambdas(private$cpp_ptr)
    },

    #' @description Fraction of null deviance explained per lambda (glmnet %Dev).
    #' @return Numeric vector.
    get_dev_ratio = function() {
      enet_get_dev_ratio(private$cpp_ptr)
    },

    #' @description Whether every lambda reached the convergence tolerance.
    #' @return Logical scalar.
    get_converged = function() {
      enet_converged(private$cpp_ptr)
    },

    #' @description Deprecated. Use \code{get_converged()}.
    #'
    #' @return The value of \code{get_converged()}.
    converged = function() {
      .warn_deprecated("MLElasticNet$converged()", "get_converged()")
      self$get_converged()
    },

    #' @description Number of lambdas whose coordinate descent hit \code{max_iter}.
    #' @return Integer.
    get_num_nonconverged = function() {
      enet_n_nonconverged(private$cpp_ptr)
    },

    #' @description Deprecated. Use \code{get_num_nonconverged()}.
    #'
    #' @return The value of \code{get_num_nonconverged()}.
    n_nonconverged = function() {
      .warn_deprecated("MLElasticNet$n_nonconverged()", "get_num_nonconverged()")
      self$get_num_nonconverged()
    },

    #' @description Predictions per lambda for new data.
    #' @param X_new Predictor matrix with the same number of columns as the
    #'   fit, or an \code{mmap_matrix} (zero-copy).
    #' @return Numeric matrix (nrow(X_new) x n_lambda).
    predict = function(X_new) {
      if (inherits(X_new, "mmap_matrix")) return(enet_predict_mmap(private$cpp_ptr, X_new))
      enet_predict(private$cpp_ptr, .as_double_matrix(X_new, arg = "X_new"))
    }
  )
)


#' Construct an elastic-net path fit
#'
#' @description Constructs an object of the class [MLElasticNet], whose page lists its methods.
#'   The class name stays as the old way to construct it for one release:
#'   \code{MLElasticNet$new()} is deprecated and warns.
#'
#' @param low_memory Logical (default \code{FALSE}). \code{FALSE}: the
#'   coordinate descent runs on a centered and standardized working copy of
#'   X (one n x p matrix while fitting). \code{TRUE}: it runs on X itself
#'   (an \code{mmap_matrix} is read in place, \code{"READ_ONLY"} suffices)
#'   with no allocation of the size of X; same estimator and grid, the two
#'   engines agree to rounding (about 1e-12 in the coefficients).
#' @param n_threads Integer, the thread budget of the fit's matrix products
#'   (\code{NULL}, the default: the library's default budget,
#'   \code{\link{trex_get_num_threads}()}, initially 1).
#'
#' @return An object of the class [MLElasticNet].
#'
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(50 * 8), 50, 8)
#' y <- X[, 1] * 2 - X[, 5] + rnorm(50)
#' en <- ml_elastic_net()
#' en$fit(X, y, alpha = 1.0)
#' dim(en$get_coef())
#'
#' @family ML methods
#' @export
ml_elastic_net <- function(low_memory = FALSE, n_threads = NULL) {
  .MLElasticNet$new(low_memory = low_memory, n_threads = n_threads)
}


# ==============================================================================
# MLElasticNetCV
# ==============================================================================

#' @title Elastic Net with Cross-Validation
#'
#' @description Selects the elastic-net penalty by K-fold cross-validation over
#'   a shared glmnet-style lambda grid (coordinate descent per fold), returning
#'   \code{lambda.min} and \code{lambda.1se}. The mixing parameter \code{alpha}
#'   interpolates between lasso (\code{alpha = 1}) and ridge (\code{alpha = 0}).
#'
#' @references
#' H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R. Stat. Soc. Ser. B
#'   Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005, doi: 10.1111/j.1467-9868.2005.00503.x.
#'
#' J. Friedman, T. Hastie, and R. Tibshirani, "Regularization paths for generalized linear models via
#'   coordinate descent," J. Stat. Softw., vol. 33, no. 1, pp. 1–22, 2010, doi: 10.18637/jss.v033.i01.
#'
#' R. Tibshirani, J. Bien, J. Friedman, T. Hastie, N. Simon, J. Taylor, and R. J. Tibshirani, "Strong rules
#'   for discarding predictors in lasso-type problems," J. R. Stat. Soc. Ser. B Stat. Methodol., vol. 74,
#'   no. 2, pp. 245–266, 2012, doi: 10.1111/j.1467-9868.2011.01004.x.
#'
#' L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, Classification and regression trees. Wadsworth,
#'   Belmont, CA, 1984.
#'
#' @examples
#' set.seed(1)
#' n <- 60; p <- 10
#' X <- matrix(rnorm(n * p), n, p)
#' y <- X[, 1] * 2 - X[, 4] + rnorm(n)
#' cv <- ml_elastic_net_cv()
#' cv$fit(X, y, alpha = 0.5)
#' cv$get_cv_min()
#'
#' @family ML methods
#' @name MLElasticNetCV
#' @export MLElasticNetCV
.MLElasticNetCV <- R6::R6Class("MLElasticNetCV",
  private = list(
    cpp_ptr = NULL
  ),
  public = list(
    #' @description Initialize the MLElasticNetCV object.
    #' @param low_memory Logical (default \code{FALSE}); \code{TRUE} runs the
    #'   full-data fit and every fold on X itself with a 0/1 training mask
    #'   (no allocation of the size of X; an \code{mmap_matrix} is read in
    #'   place). See \code{\link{MLElasticNet}}.
    #' @param n_threads Integer, the thread budget (\code{NULL}, the default:
    #'   the library's default budget, \code{\link{trex_get_num_threads}()},
    #'   initially 1). The fit and its folds run their products at one thread,
    #'   so the numbers are the same for every budget.
    initialize = function(low_memory = FALSE, n_threads = NULL) {
      .owns_texts("ElasticNetCV")
      private$cpp_ptr <- enet_cv_create(.flag(low_memory, "low_memory"), resolve_n_threads(n_threads))
    },

    #' @description The thread budget that \code{$set_num_threads()} stored. The fit and its folds run at
    #'   one thread.
    #'
    #' @return Integer, at least 1.
    get_num_threads = function() {
      enet_cv_get_num_threads(private$cpp_ptr)
    },

    #' @description Set the thread budget. The fit and its folds run their products at one thread, so the
    #'   budget changes nothing.
    #'
    #' @param n_threads Integer, at least 1.
    #'
    #' @return The object, invisibly.
    set_num_threads = function(n_threads) {
      .owns_texts("ElasticNetCV")
      enet_cv_set_num_threads(private$cpp_ptr, .n_threads_value(n_threads))
      invisible(self)
    },

    #' @description Whether the next fit runs in the low-memory mode, see \code{low_memory} of
    #'   \code{\link{ml_elastic_net_cv}()}.
    #'
    #' @return Logical.
    is_low_memory = function() {
      enet_cv_is_low_memory(private$cpp_ptr)
    },

    #' @description Set the low-memory mode of the next fit, see \code{low_memory} of
    #'   \code{\link{ml_elastic_net_cv}()}.
    #'
    #' @param low_memory Logical.
    #'
    #' @return The object, invisibly.
    set_low_memory = function(low_memory) {
      .owns_texts("ElasticNetCV")
      low_memory <- .flag(low_memory, "low_memory")
      enet_cv_set_low_memory(private$cpp_ptr, low_memory)
      invisible(self)
    },

    #' @description Whether the deviance rules of glmnet truncated the grid of the full-data fit, so
    #'   \code{get_lambdas()} is shorter than \code{n_lambda}. Read it together with
    #'   \code{is_selection_at_grid_edge()}: a pick at the last grid point of a truncated grid is
    #'   benign, while without truncation the range of the grid ran out and \code{lambda_min_ratio}
    #'   needs widening.
    #'
    #' @return Logical.
    is_grid_truncated = function() {
      enet_cv_is_grid_truncated(private$cpp_ptr)
    },

    #' @description Whether \code{get_cv_min()} or \code{get_cv_1se()} landed on the first or the
    #'   last grid point. The pick is then the grid boundary and not an optimum, see
    #'   \code{is_grid_truncated()}.
    #'
    #' @return Logical.
    is_selection_at_grid_edge = function() {
      enet_cv_is_selection_at_grid_edge(private$cpp_ptr)
    },

    #' @description Fit K-fold CV over a glmnet-style grid.
    #'
    #' @param X Predictor matrix (n x p), or an \code{mmap_matrix} (bound
    #'   zero-copy; \code{"READ_ONLY"} suffices, the fit does not modify X).
    #' @param y Response vector (n).
    #' @param alpha Mixing in \code{[0, 1]}: 1 = lasso, 0 = ridge (default 0).
    #' @param n_folds Number of folds (default 10).
    #' @param n_lambda Grid size (default 100).
    #' @param lambda_min_ratio Ratio lambda_min/lambda_max; negative (default)
    #'   auto-selects glmnet's rule.
    #' @param seed Fold-permutation RNG seed (default 0), a whole number from 0 to 4294967295.
    #' @param standardize Standardize columns to unit SD (default TRUE).
    #' @param intercept Fit an unpenalized intercept (default TRUE).
    #' @param max_iter Max CD sweeps per lambda (default 100000).
    #' @param tol Convergence tolerance (default 1e-7).
    #' @return Invisibly returns \code{self}.
    fit = function(X, y, alpha = 0.0, n_folds = 10, n_lambda = 100,
                   lambda_min_ratio = -1.0, seed = 0, standardize = TRUE,
                   intercept = TRUE, max_iter = 100000, tol = 1e-7) {
      .owns_texts("ElasticNetCV: fit()")
      .no_flags_at_numbers()
      if (inherits(X, "mmap_matrix")) {
        .numeric_arguments(y = y)
        enet_cv_fit_mmap(private$cpp_ptr, X, as.numeric(y), as.numeric(alpha),
                         .whole_number(n_folds, "n_folds"), .whole_number(n_lambda, "n_lambda"),
                         as.numeric(lambda_min_ratio), as.numeric(seed),
                         as.logical(standardize), as.logical(intercept),
                         .whole_number(max_iter, "max_iter"), as.numeric(tol))
        return(invisible(self))
      }
      X <- .as_double_matrix(X)
      .numeric_arguments(y = y)
      enet_cv_fit(private$cpp_ptr, X, as.numeric(y), as.numeric(alpha),
                  .whole_number(n_folds, "n_folds"), .whole_number(n_lambda, "n_lambda"),
                  as.numeric(lambda_min_ratio), as.numeric(seed),
                  as.logical(standardize), as.logical(intercept),
                  .whole_number(max_iter, "max_iter"), as.numeric(tol))
      invisible(self)
    },

    #' @description Lambda that minimizes the mean CV error.
    #' @return Scalar numeric, on the scale of glmnet. At \code{alpha = 0} the same holds as for
    #'   \code{MLRidgeCV}: it is not the \code{lambda2} of a T-Rex selector, and T-Rex+GVS multiplies
    #'   the pick of its rule by \code{p / 2} to get its \code{lambda2}, and by \code{n - 1} as well
    #'   under \code{scaling_mode = "ZSCORE"}.
    get_cv_min = function() {
      enet_cv_min(private$cpp_ptr)
    },

    #' @description Deprecated. Use \code{get_cv_min()}.
    #'
    #' @return The value of \code{get_cv_min()}.
    cv_min = function() {
      .warn_deprecated("MLElasticNetCV$cv_min()", "get_cv_min()")
      self$get_cv_min()
    },

    #' @description Largest lambda within one SE of the minimum (1SE rule).
    #' @return Scalar numeric, on the scale of \code{get_cv_min()}.
    get_cv_1se = function() {
      enet_cv_1se(private$cpp_ptr)
    },

    #' @description Deprecated. Use \code{get_cv_1se()}.
    #'
    #' @return The value of \code{get_cv_1se()}.
    cv_1se = function() {
      .warn_deprecated("MLElasticNetCV$cv_1se()", "get_cv_1se()")
      self$get_cv_1se()
    },

    #' @description Index (1-based) of \code{lambda.min}.
    #' @return Integer.
    get_index_min = function() {
      enet_cv_index_min(private$cpp_ptr) + 1L
    },

    #' @description Deprecated. Use \code{get_index_min()}.
    #'
    #' @return The value of \code{get_index_min()}.
    index_min = function() {
      .warn_deprecated("MLElasticNetCV$index_min()", "get_index_min()")
      self$get_index_min()
    },

    #' @description Index (1-based) of \code{lambda.1se}.
    #' @return Integer.
    get_index_1se = function() {
      enet_cv_index_1se(private$cpp_ptr) + 1L
    },

    #' @description Deprecated. Use \code{get_index_1se()}.
    #'
    #' @return The value of \code{get_index_1se()}.
    index_1se = function() {
      .warn_deprecated("MLElasticNetCV$index_1se()", "get_index_1se()")
      self$get_index_1se()
    },

    #' @description Lambda grid used (descending).
    #' @return Numeric vector.
    get_lambdas = function() {
      enet_cv_get_lambdas(private$cpp_ptr)
    },

    #' @description Mean CV MSE per lambda.
    #' @return Numeric vector.
    get_cv_mse = function() {
      enet_cv_get_cv_errors(private$cpp_ptr)
    },

    #' @description Deprecated. Use \code{get_cv_mse()}.
    #'
    #' @return The value of \code{get_cv_mse()}.
    get_cv_errors = function() {
      .warn_deprecated("MLElasticNetCV$get_cv_errors()", "get_cv_mse()")
      self$get_cv_mse()
    },

    #' @description Standard error of the CV MSE per lambda.
    #' @return Numeric vector.
    get_cv_sem = function() {
      enet_cv_get_cv_std(private$cpp_ptr)
    },

    #' @description Deprecated. Use \code{get_cv_sem()}.
    #'
    #' @return The value of \code{get_cv_sem()}.
    get_cv_std = function() {
      .warn_deprecated("MLElasticNetCV$get_cv_std()", "get_cv_sem()")
      self$get_cv_sem()
    }
  )
)


#' Construct an elastic net with cross-validation
#'
#' @description Constructs an object of the class [MLElasticNetCV], whose page lists its methods.
#'   The class name stays as the old way to construct it for one release:
#'   \code{MLElasticNetCV$new()} is deprecated and warns.
#'
#' @param low_memory Logical (default \code{FALSE}); \code{TRUE} runs the
#'   full-data fit and every fold on X itself with a 0/1 training mask
#'   (no allocation of the size of X; an \code{mmap_matrix} is read in
#'   place). See \code{\link{MLElasticNet}}.
#' @param n_threads Integer, the thread budget (\code{NULL}, the default: the library's default budget,
#'   \code{\link{trex_get_num_threads}()}, initially 1). The fit and its folds run their products at one
#'   thread, so the numbers are the same for every budget.
#'
#' @return An object of the class [MLElasticNetCV].
#'
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(60 * 8), 60, 8)
#' y <- X[, 1] * 2 - X[, 5] + rnorm(60)
#' cv <- ml_elastic_net_cv()
#' cv$fit(X, y, alpha = 1.0, n_folds = 5)
#' cv$get_cv_min()
#'
#' @family ML methods
#' @export
ml_elastic_net_cv <- function(low_memory = FALSE, n_threads = NULL) {
  .MLElasticNetCV$new(low_memory = low_memory, n_threads = n_threads)
}


# ==============================================================================
# MLSVD
# ==============================================================================
# The thread budget of the SVD, which R holds until compute(): the refusal of the library, raised where the
# value is set, so the object never stores a budget below 1.
.svd_n_threads <- function(n_threads) {
  if (n_threads < 1L) {
    .library_error(paste0("SVD: n_threads must be >= 1. Got: ", n_threads), "std::invalid_argument")
  }
  n_threads
}

#' @title SVD Solver
#'
#' @description Computes the top-M truncated SVD of a matrix. Dispatches
#'   internally between a direct (tall matrices), Gram (wide matrices), and
#'   randomized path based on the shape of \code{X}.
#'
#' @details Wraps \code{compute(X, M)} of the C++ class \code{SVD}.
#'
#' @references
#' G. Guennebaud, B. Jacob et al., Eigen v3, https://libeigen.gitlab.io/, 2010.
#'
#' @examples
#' set.seed(42)
#' X <- matrix(rnorm(50 * 10), 50, 10)
#' solver <- ml_svd()
#' res <- solver$compute(X, M = 3)
#' dim(res$U)  # 50 x 3
#'
#' @family ML methods
#' @name MLSVD
#' @export MLSVD
.MLSVD <- R6::R6Class("MLSVD",
  private = list(
    n_threads_ = 1L,
    min_dim_thresh_ = 10000,
    block_size_     = 1024
  ),
  public = list(

    #' @description Initialize the solver with its dispatch thresholds.
    #' @param min_dim_thresh Integer (default 10000). The direct path (a
    #'   Jacobi SVD that copies X and computes every singular triplet) is
    #'   taken while \code{min(n, p)} is below it; above it, and when
    #'   \code{M < min(n, p) / 10}, the randomized path runs two block-wise
    #'   passes over X without a copy (the route for a large
    #'   \code{mmap_matrix}). \code{p > 2 n} always takes the Gram path.
    #' @param block_size Integer (default 1024): the column block of the
    #'   block-wise passes.
    #' @param n_threads Integer, the thread budget of the matrix products
    #'   (\code{NULL}, the default: the library's default budget,
    #'   \code{\link{trex_get_num_threads}()}, initially 1).
    initialize = function(min_dim_thresh = 10000, block_size = 1024, n_threads = NULL) {
      .owns_texts("SVD")
      # Eigen::Index in C++, so whole numbers up to 2^53 as in the glue
      private$min_dim_thresh_ <- .whole_number(min_dim_thresh, "min_dim_thresh", limit = 2^53)
      private$block_size_     <- .whole_number(block_size, "block_size", limit = 2^53)
      # R holds the settings until compute(), so it raises the refusals of the C++ constructor here
      if (private$min_dim_thresh_ < 0) {
        .library_error(paste0("SVD: min_dim_thresh must be >= 0. Got: ", private$min_dim_thresh_),
                       "std::invalid_argument")
      }
      if (private$block_size_ < 1) {
        .library_error(paste0("SVD: block_size must be >= 1. Got: ", format(private$block_size_)),
                       "std::invalid_argument")
      }
      private$n_threads_      <- .svd_n_threads(resolve_n_threads(n_threads))
    },

    #' @description The thread budget of the matrix products of \code{compute()}.
    #'
    #' @return Integer, at least 1.
    get_num_threads = function() {
      private$n_threads_
    },

    #' @description Set the thread budget of the matrix products of \code{compute()}.
    #'
    #' @param n_threads Integer, at least 1.
    #'
    #' @return The object, invisibly.
    set_num_threads = function(n_threads) {
      .owns_texts("SVD")
      private$n_threads_ <- .svd_n_threads(.n_threads_value(n_threads))
      invisible(self)
    },

    #' @description Compute top-M singular value decomposition of \code{X}.
    #'
    #' @param X A numeric matrix (n x p), or an \code{mmap_matrix} (bound
    #'   zero-copy; \code{"READ_ONLY"} suffices).
    #' @param M Integer, number of singular components to retain.
    #'
    #' @return Named list with:
    #'   \itemize{
    #'     \item \code{U} Left singular vectors (n x M).
    #'     \item \code{S} Singular values (M).
    #'     \item \code{V} Right singular vectors (p x M).
    #'   }
    compute = function(X, M) {
      .owns_texts("SVD: compute()")
      if (inherits(X, "mmap_matrix")) {
        return(.record(svd_compute_mmap(X, .whole_number(M, "M"), private$min_dim_thresh_, private$block_size_,
                                        private$n_threads_), "SVDResult"))
      }
      X <- .as_double_matrix(X)
      .record(svd_compute(X, .whole_number(M, "M"), private$min_dim_thresh_, private$block_size_,
                          private$n_threads_), "SVDResult")
    }
  )
)


#' Construct an SVD solver
#'
#' @description Constructs an object of the class [MLSVD], whose page lists its methods.
#'   The class name stays as the old way to construct it for one release:
#'   \code{MLSVD$new()} is deprecated and warns.
#'
#' @param min_dim_thresh Integer (default 10000). The direct path (a
#'   Jacobi SVD that copies X and computes every singular triplet) is
#'   taken while \code{min(n, p)} is below it; above it, and when
#'   \code{M < min(n, p) / 10}, the randomized path runs two block-wise
#'   passes over X without a copy (the route for a large
#'   \code{mmap_matrix}). \code{p > 2 n} always takes the Gram path.
#' @param block_size Integer (default 1024): the column block of the
#'   block-wise passes.
#' @param n_threads Integer, the thread budget of the matrix products
#'   (\code{NULL}, the default: the library's default budget,
#'   \code{\link{trex_get_num_threads}()}, initially 1).
#'
#' @return An object of the class [MLSVD].
#'
#' @examples
#' set.seed(1)
#' svd_solver <- ml_svd()
#' res <- svd_solver$compute(matrix(rnorm(40 * 6), 40, 6), 2)
#' res$S
#'
#' @family ML methods
#' @export
ml_svd <- function(min_dim_thresh = 10000, block_size = 1024, n_threads = NULL) {
  .MLSVD$new(min_dim_thresh = min_dim_thresh, block_size = block_size, n_threads = n_threads)
}


# ==============================================================================
# PCA
# ==============================================================================

# The arguments of a call as they were written, each evaluated once in the frame of the caller.
.call_arguments <- function(call, frame) {
  call[[1L]] <- quote(list)
  eval(call, frame)
}

# The values of the arguments of a call by the names of formal_names: names first, a start of a name
# as R completes it, then the arguments without a name in their order.
.match_arguments <- function(owner, arguments, formal_names) {
  given <- names(arguments)
  if (is.null(given)) {
    given <- rep("", length(arguments))
  }
  out <- list()
  for (i in which(given != "")) {
    name <- formal_names[pmatch(given[i], formal_names)]
    if (is.na(name)) {
      stop(owner, " got an unused argument: ", given[i], call. = FALSE)
    }
    if (name %in% names(out)) {
      stop(owner, " got the argument '", name, "' twice.", call. = FALSE)
    }
    out[name] <- list(arguments[[i]])
  }
  free <- setdiff(formal_names, names(out))
  unnamed <- which(given == "")
  if (length(unnamed) > length(free)) {
    stop(owner, " got an unused argument.", call. = FALSE)
  }
  for (k in seq_along(unnamed)) {
    out[free[k]] <- list(arguments[[unnamed[k]]])
  }
  out
}

# The arguments of ml_pca() and of MLPCA$new(). The call shape of the versions before, with the data in
# the first place, is read for one release: it warns and gives X and M beside the settings.
.pca_arguments <- function(arguments) {
  given <- names(arguments)
  if (is.null(given)) {
    given <- rep("", length(arguments))
  }
  first <- if (any(given == "")) arguments[[which(given == "")[1L]]] else NULL
  old <- any(c("X", "M") %in% given) || is.matrix(first) || is.data.frame(first) ||
    inherits(first, "mmap_matrix")
  settings <- list(center = TRUE, normalize = TRUE, n_threads = NULL)
  formal_names <- names(settings)
  if (old) {
    shape <- .OLD_CALL_SHAPES$ml_pca
    .warn_deprecated(shape[["old"]], shape[["new"]])
    formal_names <- c("X", "M", formal_names)
  }
  matched <- .match_arguments("ml_pca()", arguments, formal_names)
  if (old && !all(c("X", "M") %in% names(matched))) {
    stop("ml_pca(X, M) needs the two arguments X and M.", call. = FALSE)
  }
  for (name in names(matched)) {
    settings[name] <- list(matched[[name]])
  }
  settings
}


#' @title Principal Component Analysis
#'
#' @description Fits a principal component analysis (PCA) to a data matrix and keeps
#'   the top \code{M} principal components. The constructor takes the settings, and
#'   \code{fit(X, M)} takes the data. \code{fit()} centers and normalizes \code{X}
#'   in place (the R matrix or the memory-mapped file itself, no copy), and
#'   \code{restore()} undoes it. An object that is garbage-collected without
#'   \code{restore()} writes \code{X} back in its finalizer (the same rule as the
#'   T-solvers).
#'
#' @details Wraps the C++ \code{PCA} class. \code{fit(X, M)} returns the result, a
#'   \code{PCAResult}, and the \code{get_*()} methods read it from the object. A second
#'   \code{fit()} gives the matrix of the first one back and fits the new data. Pass
#'   \code{X_new} to \code{transform()} for the scores of new rows.
#'
#'   With \code{normalize = TRUE} a column whose L2 norm after centering lies below 1e-10
#'   keeps the norm 1, so it is not divided. The bound is absolute and fixed, and no
#'   method names such a column. The scalers (\code{\link{ml_zscore_scaler}()},
#'   \code{\link{ml_lp_norm_scaler}()}) take their bound from the caller and name the
#'   columns.
#'
#'   The call shape of the versions before, \code{ml_pca(X, M)} with \code{fit()}
#'   without arguments, stays for one release. It is deprecated and warns. The
#'   getters of such an object return \code{NULL} before \code{fit()}, as they did.
#'
#' @references
#' G. Guennebaud, B. Jacob et al., Eigen v3, https://libeigen.gitlab.io/, 2010.
#'
#' @examples
#' set.seed(42)
#' X <- matrix(rnorm(50 * 8), 50, 8)
#' pca <- ml_pca(center = TRUE)
#' res <- pca$fit(X, M = 3)
#' res$explained_variance
#' X_new <- matrix(rnorm(10 * 8), 10, 8)
#' pca$transform(X_new)
#' pca$restore()
#'
#' @family ML methods
#' @name MLPCA
#' @export MLPCA
.MLPCA <- R6::R6Class("MLPCA",
  private = list(
    cpp_ptr = NULL,
    X_      = NULL,
    result_ = NULL,
    # The old call shape: the result that fit() without arguments hands out, and whether it did
    pending_    = NULL,
    old_fitted_ = FALSE,

    # Fit X in place and give the PCAResult
    fit_ = function(X, M) {
      .owns_texts("PCA: fit()")
      if (inherits(X, "mmap_matrix")) {
        result <- pca_fit_mmap(private$cpp_ptr, X, .whole_number(M, "M"))
      } else {
        # Double storage, so the zero-copy view of the fit aliases this buffer: it is centered in
        # place here and given back by restore()
        X <- .as_double_matrix(X)
        result <- pca_fit(private$cpp_ptr, X, .whole_number(M, "M"))
      }
      private$X_ <- X
      .record(result, "PCAResult")
    },

    # The result of the fit for a getter, which stops before fit() as the C++ library does. An object
    # of the old call shape has a fit that waits for fit() and gives NULL, as it did.
    result_for_ = function(getter) {
      if (is.null(private$result_) && is.null(private$pending_)) {
        .library_error(paste0("PCA: ", getter, "() called before fit()."), "std::logic_error")
      }
      private$result_
    }
  ),
  public = list(

    #' @description Initialize a PCA with its settings. The data arrive in \code{fit()}.
    #'
    #' @param center Logical, whether \code{fit()} centers \code{X} in-place
    #'   (default: \code{TRUE}).
    #' @param normalize Logical, whether \code{fit()} scales the columns of \code{X}
    #'   in-place (default: \code{TRUE}).
    #' @param n_threads Integer, the thread budget of the matrix products of
    #'   \code{fit()} and \code{transform()} (\code{NULL}, the default: the
    #'   library's default budget, \code{\link{trex_get_num_threads}()},
    #'   initially 1).
    #' @param ... Takes the call shape of the versions before for one release,
    #'   \code{X} and \code{M} in front of the settings. It is deprecated and warns.
    initialize = function(center = TRUE, normalize = TRUE, n_threads = NULL, ...) {
      .owns_texts("PCA")
      # The arguments are read as they were written, because a matrix in the first place is the old shape
      arguments <- .pca_arguments(.call_arguments(sys.call(), parent.frame()))
      private$cpp_ptr <- pca_create(as.logical(arguments$center), as.logical(arguments$normalize),
                                    resolve_n_threads(arguments$n_threads))
      if (!is.null(arguments$X)) {
        # The old shape preprocessed X at construction, so the fit runs here and fit() hands it out
        private$pending_ <- private$fit_(arguments$X, arguments$M)
      }
      invisible(self)
    },

    #' @description The thread budget of the matrix products of \code{fit()} and \code{transform()}.
    #'
    #' @return Integer, at least 1.
    get_num_threads = function() {
      pca_get_num_threads(private$cpp_ptr)
    },

    #' @description Set the thread budget of the matrix products of \code{fit()} and \code{transform()}.
    #'
    #' @param n_threads Integer, at least 1.
    #'
    #' @return The object, invisibly.
    set_num_threads = function(n_threads) {
      .owns_texts("PCA")
      pca_set_num_threads(private$cpp_ptr, .n_threads_value(n_threads))
      invisible(self)
    },

    #' @description Center and normalize \code{X} in place and fit the top \code{M}
    #'   components. A second call gives the matrix of the first one back and fits
    #'   the new data.
    #'
    #' @param X A numeric matrix (n x p), or an \code{mmap_matrix}. A matrix and a
    #'   file opened in \code{"READ_WRITE"} mode are modified in place when
    #'   centering or normalizing, and \code{restore()} undoes it. A file opened
    #'   in \code{"READ_ONLY"} mode is fitted without a write, which requires
    #'   \code{center = FALSE} and \code{normalize = FALSE}.
    #' @param M Integer, number of principal components.
    #'
    #' @return The result, a list of the class \code{PCAResult} with the scores
    #'   \code{Z} (n x M), the loadings \code{V} (p x M) and
    #'   \code{explained_variance} (length M). An object of the old call shape
    #'   \code{ml_pca(X, M)} takes \code{fit()} without arguments, once, and
    #'   returns itself invisibly.
    fit = function(X, M) {
      .owns_texts("PCA: fit()")
      if (missing(X) && missing(M)) {
        if (private$old_fitted_) {
          stop("PCA: fit() called on an already-fitted instance.", call. = FALSE)
        }
        if (is.null(private$pending_)) {
          stop("PCA: fit() has no data. Use fit(X, M).", call. = FALSE)
        }
        private$result_ <- private$pending_
        private$pending_ <- NULL
        private$old_fitted_ <- TRUE
        return(invisible(self))
      }
      result <- private$fit_(X, M)
      private$pending_ <- NULL
      private$old_fitted_ <- FALSE
      private$result_ <- result
      result
    },

    #' @description Project new data onto the fitted principal subspace.
    #'
    #' @param X_new A numeric matrix (n_new x p), or an \code{mmap_matrix}
    #'   (zero-copy). The stored training means/norms are applied before
    #'   projection.
    #'
    #' @return Score matrix (n_new x M). The method stops before \code{fit()}.
    transform = function(X_new) {
      .owns_texts("PCA: transform()")
      if (is.null(private$result_)) {
        stop("PCA: transform() called before fit().", call. = FALSE)
      }
      if (inherits(X_new, "mmap_matrix")) return(pca_transform_mmap(private$cpp_ptr, X_new))
      pca_transform(private$cpp_ptr, .as_double_matrix(X_new, arg = "X_new"))
    },

    #' @description Restore \code{X} to its original values (un-center/un-scale). A
    #'   second call does nothing, and so does a call before \code{fit()} or after
    #'   the fit of a file opened in \code{"READ_ONLY"} mode.
    #'
    #' @return Invisible \code{self}.
    restore = function() {
      pca_restore(private$cpp_ptr)
      invisible(self)
    },

    #' @description Get the PC score matrix from the \code{fit()} call. The method
    #'   stops before \code{fit()}.
    #'
    #' @return Score matrix (n x M).
    get_scores = function() {
      private$result_for_("get_scores")$Z
    },

    #' @description Get loading matrix from the \code{fit()} call. The method stops
    #'   before \code{fit()}.
    #'
    #' @return Loading matrix (p x M).
    get_loadings = function() {
      private$result_for_("get_loadings")$V
    },

    #' @description Get explained variance per component from the \code{fit()} call.
    #'   The method stops before \code{fit()}.
    #'
    #' @return Numeric vector of length M.
    get_explained_variance = function() {
      private$result_for_("get_explained_variance")$explained_variance
    },

    #' @description Get the column means used for centering.
    #'
    #' @return Numeric vector of length p. Zero-vector when \code{center = FALSE}.
    get_means = function() {
      pca_get_means(private$cpp_ptr)
    },

    #' @description Get the column scaling factors used for normalization.
    #'
    #' @return Numeric vector of length p. Ones when \code{normalize = FALSE}.
    get_norms = function() {
      pca_get_norms(private$cpp_ptr)
    }
  )
)


#' Construct a principal component analysis
#'
#' @description Constructs an object of the class [MLPCA], whose page lists its methods.
#'   The settings go to the constructor, and the data go to \code{$fit(X, M)}.
#'   The class name stays as the old way to construct it for one release:
#'   \code{MLPCA$new()} is deprecated and warns.
#'
#' @param center Logical, whether \code{$fit()} centers \code{X} in-place
#'   (default: \code{TRUE}).
#' @param normalize Logical, whether \code{$fit()} scales the columns of \code{X}
#'   in-place (default: \code{TRUE}).
#' @param n_threads Integer, the thread budget of the matrix products of
#'   \code{fit()} and \code{transform()} (\code{NULL}, the default: the
#'   library's default budget, \code{\link{trex_get_num_threads}()},
#'   initially 1).
#' @param ... Takes the call shape of the versions before for one release,
#'   \code{ml_pca(X, M, center, normalize, n_threads)} with \code{$fit()} without
#'   arguments. It is deprecated and warns.
#'
#' @return An object of the class [MLPCA].
#'
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(40 * 6), 40, 6)
#' pca <- ml_pca()
#' res <- pca$fit(X, M = 2)
#' dim(res$V)
#' pca$restore()
#'
#' @family ML methods
#' @export
ml_pca <- function(center = TRUE, normalize = TRUE, n_threads = NULL, ...) {
  # The call goes on as it was written: a matrix in the first place is the old shape, which the class reads
  call <- sys.call()
  call[[1L]] <- quote(.new)
  eval(call, .named_scope(".new", .MLPCA$new, parent.frame()))
}


# ==============================================================================
# MLRidge
# ==============================================================================

#' @title Ridge Regression Solver
#'
#' @description Solves the ridge regression problem
#'   \eqn{\min_\beta \|y - X\beta\|^2 + \lambda \|\beta\|^2}
#'   for a single regularization value. Dispatches internally between primal
#'   (\eqn{n \ge p}) and dual (\eqn{n < p}) Cholesky paths.
#'
#' @details Wraps the static method \code{solve(X, y, lambda)} of the C++ class \code{Ridge}.
#'
#' @references
#' A. E. Hoerl and R. W. Kennard, "Ridge regression: Biased estimation for nonorthogonal problems,"
#'   Technometrics, vol. 42, no. 1, pp. 80–86, 2000, doi: 10.1080/00401706.2000.10485983 (Reprint of the 1970
#'   article in the Special 40th Anniversary Issue).
#'
#' @examples
#' set.seed(42)
#' n <- 40; p <- 5
#' X <- matrix(rnorm(n * p), n, p)
#' beta_true <- c(1, -2, 0, 0.5, 0)
#' y <- X %*% beta_true + rnorm(n, sd = 0.1)
#' solver <- ml_ridge()
#' beta_hat <- solver$solve(X, y, lambda = 0.01)
#'
#' @family ML methods
#' @name MLRidge
#' @export MLRidge
.MLRidge <- R6::R6Class("MLRidge",
  public = list(

    #' @description Solve ridge regression for a single \code{lambda}.
    #'
    #' @param X A numeric matrix (n x p), or an \code{mmap_matrix} (bound
    #'   zero-copy; \code{"READ_ONLY"} suffices).
    #' @param y Numeric response vector of length n.
    #' @param lambda Non-negative regularization parameter.
    #' @param n_threads Integer, the thread budget of the matrix products
    #'   (\code{NULL}, the default: the library's default budget,
    #'   \code{\link{trex_get_num_threads}()}, initially 1).
    #'
    #' @return Coefficient vector of length p.
    solve = function(X, y, lambda, n_threads = NULL) {
      .owns_texts("Ridge: solve()")
      .numeric_arguments(y = y, lambda = lambda)
      n_threads <- resolve_n_threads(n_threads)
      if (inherits(X, "mmap_matrix")) {
        return(ridge_solve_mmap(X, as.numeric(y), as.numeric(lambda), n_threads))
      }
      X <- .as_double_matrix(X)
      ridge_solve(X, as.numeric(y), as.numeric(lambda), n_threads)
    }
  )
)


#' Construct a ridge regression solver
#'
#' @description Constructs an object of the class [MLRidge], whose page lists its methods.
#'   The class name stays as the old way to construct it for one release:
#'   \code{MLRidge$new()} is deprecated and warns.
#'
#' @return An object of the class [MLRidge].
#'
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(40 * 5), 40, 5)
#' y <- X[, 1] - X[, 4] + rnorm(40, sd = 0.1)
#' ridge <- ml_ridge()
#' ridge$solve(X, y, lambda = 0.01)
#'
#' @family ML methods
#' @export
ml_ridge <- function() {
  .MLRidge$new()
}
