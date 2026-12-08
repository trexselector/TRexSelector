# =============================================================================
# trex_spca_selector.R - TRexSPCASelector class and control parameter constructor
# =============================================================================

#' @name trex_spca_control
#'
#' @title T-Rex+SPCA Control Parameters
#'
#' @description Build the control list of the T-Rex sparse PCA selector (T-Rex+SPCA),
#'   \code{\link{TRexSPCASelector}}. It takes the arguments of \code{\link{trex_gvs_control}()} and of
#'   \code{\link{trex_control}()} behind its own, so every setting of the T-Rex+GVS run of each
#'   component sits in this one list.
#'
#' @param spca_mode Assembly of the sparse loading vectors. \code{"ACTIVE_SET"} (default) is the
#'   ridge regression of the component on the selected variables, normalized to unit length
#'   (the T-Rex PCA of the paper). \code{"THRESHOLDED"} keeps the largest ordinary PCA
#'   loadings in absolute value, as many as variables were selected, normalized to unit
#'   length (the T-Rex Thresholded PCA of the paper).
#' @param lambda2_ridge_loadings Ridge penalty of the loading assembly in
#'   \code{"ACTIVE_SET"} mode (default: \code{1e-6}). Not used in \code{"THRESHOLDED"} mode.
#' @param gvs_type Penalty of the T-Rex+GVS runs. Only \code{"EN"} (default, elastic net) is
#'   accepted: the method is defined on the elastic net, and \code{"IEN"} is refused.
#' @param lambda2 Ridge part of the elastic net of the T-Rex+GVS runs. A negative value
#'   (default: \code{-1}) lets the rule \code{lambda2_method} choose it, \code{0} is the
#'   T-LASSO without the ridge part, and a positive value is used as it is. A supplied
#'   value refers to the scale of the standardized columns.
#' @param lambda2_method Rule that chooses \code{lambda2} when \code{lambda2 < 0}:
#'   \code{"CV_1SE_CCD"} (default), \code{"CV_MIN_CCD"}, \code{"CV_1SE_SVD"} or
#'   \code{"CV_MIN_SVD"}. The rules of the informed elastic net are refused.
#' @param en_solver_type Elastic net solver of the T-Rex+GVS runs. \code{"TENET_AUG"} (default) is
#'   the elastic net as a LASSO on row-augmented data, the form of the paper.
#'   \code{"TENET"} is the elastic net on the Gram matrix. Both solve the same elastic net
#'   problem.
#' @param tenet_aug_use_lars Logical. For \code{en_solver_type = "TENET_AUG"}: run the augmented
#'   system with a pure-LARS inner path that never drops variables (\code{TRUE}) instead of
#'   the LASSO inner path that can (\code{FALSE}, default). Ignored for \code{"TENET"}.
#' @param K Number of random experiments of each T-Rex+GVS run (default: 20).
#' @param max_dummy_multiplier Cap of the dummy multiplier of each T-Rex+GVS run: the L-loop
#'   adds dummies up to this many times the number of variables (default: 10).
#' @param solver_type Solver of the random experiments (default: "TENET"). The T-Rex+GVS runs
#'   take their elastic net solver from \code{en_solver_type}.
#' @param precentered No effect here: T-Rex+SPCA centers \code{X} in every run, so its T-Rex+GVS runs
#'   always take centered data.
#'
#' @param ... Takes the old names \code{lambda_2}, \code{en_solver} and \code{mode} of the arguments \code{lambda2},
#'   \code{en_solver_type} and \code{spca_mode} for one release. The old names are deprecated
#'   and warn.
#'
#' @inheritParams trex_gvs_control
#' @inheritParams trex_control
#'
#' @return A named list for passing to \code{trex_spca_selector()}.
#'
#' @examples
#' trex_spca_control()
#' trex_spca_control(spca_mode = "THRESHOLDED", K = 10)
#' trex_spca_control(lambda2 = 0.01)
#'
#' @family T-Rex selectors and controls
#' @export
trex_spca_control <- function(spca_mode = "ACTIVE_SET",
                              lambda2_ridge_loadings = 1e-6,
                              gvs_type = "EN",
                              corr_max = 0.5,
                              hc_linkage = "SINGLE",
                              lambda2 = -1.0,
                              lambda2_method = "CV_1SE_CCD",
                              en_solver_type = "TENET_AUG",
                              tenet_aug_use_lars = FALSE,
                              prior_groups = NULL,
                              cv_n_folds = 10,
                              cv_n_lambda = 1000,
                              cv_n_lambda1 = 40,
                              cv_n_lambda2 = 100,
                              cv_dfmax_ratio = 0.8,
                              cv_seed = -1,
                              group_labels = NULL,
                              solver_type = "TENET",
                              K = 20,
                              tloop_stagnation_stop = NULL,
                              tloop_max_stagnant_steps = 5,
                              parallel_rnd_experiments = FALSE,
                              use_memory_mapping = FALSE,
                              max_outer_threads = 1,
                              max_inner_threads = 1,
                              max_dummy_multiplier = 10,
                              use_max_T_stop = TRUE,
                              opt_thresh = 0.75,
                              lloop_strategy = "STANDARD",
                              tol = 1e-6,
                              rho_afs = 0.3,
                              ncgmp_variant = 0,
                              exch_tie_alpha = -1,
                              exch_tie_floor = 0.5,
                              dummy_distribution = trex_dummy_distribution(),
                              scaling_mode = "L2",
                              precentered = FALSE) {
  spca_mode <- .match_enum(spca_mode, c("ACTIVE_SET", "THRESHOLDED"), "spca_mode",
                           .OLD_VALUES$trex_spca_control$spca_mode)
  # T-Rex+SPCA is defined on the elastic net, so an IEN request is an error
  if (!identical(toupper(gvs_type), "EN"))
    stop("trex_spca_control: gvs_type must be \"EN\". T-Rex+SPCA is ",
         "defined on the elastic net, and the informed elastic net (IEN) is ",
         "not supported. Got: ", format(gvs_type))
  lambda2_method <- .match_enum(lambda2_method,
                                c("CV_1SE_CCD", "CV_MIN_CCD", "CV_1SE_SVD", "CV_MIN_SVD"),
                                "lambda2_method")
  stopifnot(
    is.numeric(lambda2_ridge_loadings), lambda2_ridge_loadings >= 0,
    is.numeric(lambda2),
    is.numeric(K),                      K >= 1L,
    is.numeric(max_dummy_multiplier),   max_dummy_multiplier >= 1L
  )
  # The settings of the T-Rex+GVS run of each component and the base settings
  gvs <- trex_gvs_control(gvs_type = gvs_type, corr_max = corr_max, hc_linkage = hc_linkage, lambda2 = lambda2,
                          lambda2_method = lambda2_method, en_solver_type = en_solver_type,
                          tenet_aug_use_lars = tenet_aug_use_lars, prior_groups = prior_groups, cv_n_folds = cv_n_folds,
                          cv_n_lambda = cv_n_lambda, cv_n_lambda1 = cv_n_lambda1, cv_n_lambda2 = cv_n_lambda2,
                          cv_dfmax_ratio = cv_dfmax_ratio, cv_seed = cv_seed, group_labels = group_labels,
                          solver_type = solver_type, K = K, tloop_stagnation_stop = tloop_stagnation_stop,
                          tloop_max_stagnant_steps = tloop_max_stagnant_steps,
                          parallel_rnd_experiments = parallel_rnd_experiments, use_memory_mapping = use_memory_mapping,
                          max_outer_threads = max_outer_threads, max_inner_threads = max_inner_threads,
                          max_dummy_multiplier = max_dummy_multiplier, use_max_T_stop = use_max_T_stop,
                          opt_thresh = opt_thresh, lloop_strategy = lloop_strategy, tol = tol, rho_afs = rho_afs,
                          ncgmp_variant = ncgmp_variant, exch_tie_alpha = exch_tie_alpha,
                          exch_tie_floor = exch_tie_floor, dummy_distribution = dummy_distribution,
                          scaling_mode = scaling_mode,
                          precentered = precentered)
  c(list(spca_mode = spca_mode, lambda2_ridge_loadings = as.numeric(lambda2_ridge_loadings)), gvs)
}


#' @name TRexSPCASelector
#'
#' @title T-Rex Sparse PCA Selector (T-Rex+SPCA)
#'
#' @description Sparse principal components whose non-zero loadings come from selections that aim
#'   to control the FDR. Each ordinary principal component is the response of a T-Rex+GVS run with the
#'   elastic net.
#'
#' @details
#' Steps:
#' \enumerate{
#'   \item \code{X} is centered and its first \code{M} ordinary principal components are
#'     computed (a PCA of the covariance, the columns are not scaled).
#'   \item For each component, a T-Rex+GVS run with the elastic net and the component as
#'     response selects its variables at the target FDR.
#'   \item The sparse loading vector is assembled from the selected set (see \code{spca_mode} of
#'     \code{\link{trex_spca_control}()}), and the scores of the sparse component are the
#'     centered \code{X} times the loading vector.
#'   \item The explained variance is adjusted for components that are not orthogonal, by
#'     the QR decomposition of the scores.
#' }
#'
#' A component without a selected variable has a zero column in \code{V} and \code{Z} and
#' the explained variance 0.
#'
#' @importFrom R6 R6Class
#'
#' @references
#' J. Machkour, A. Breloy, M. Muma, D. P. Palomar, and F. Pascal, "Sparse PCA with false discovery rate
#'   controlled variable selection," in Proc. IEEE 49th Int. Conf. Acoust., Speech, Signal Process. (ICASSP),
#'   2024, pp. 9716–9720, doi: 10.1109/ICASSP48485.2024.10448237.
#'
#' J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
#'   high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
#'   Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
#'
#' @examples
#' \donttest{
#' set.seed(1)
#' n <- 100; p <- 30
#' X <- matrix(rnorm(n * p), n, p)
#' sel <- trex_spca_selector(X, M = 2, tFDR = 0.2,
#'                           spca_control = trex_spca_control(K = 5))
#' sel$select()
#' sel$adjusted_explained_variance
#' sel$active_sets
#' }
#'
#' @family T-Rex selectors and controls
#' @field adjusted_ev The old name of \code{adjusted_explained_variance}, deprecated. It warns and gives the new field.
#' @field cumulative_ev The old name of \code{cumulative_explained_variance}, deprecated. It warns and gives
#'   the new field.
#' @export TRexSPCASelector
.TRexSPCASelector <- R6::R6Class("TRexSPCASelector",
  private = list(
    X_ref   = NULL,
    M_      = NULL,
    tFDR_   = NULL,
    seed_   = NULL,
    verbose_ = NULL,
    ctrl    = NULL,
    result_ = NULL
  ),
  public = list(

    #' @description Create a new TRexSPCASelector.
    #'
    #' @param X Design matrix (n x p) in memory, or an \code{mmap_matrix} opened in
    #'   \code{"READ_WRITE"} mode. Both are bound without a copy. \code{X} is centered in place
    #'   during \code{select()} and restored on return.
    #' @param M Number of sparse principal components, 1 to \code{min(n, p)}.
    #' @param tFDR Target FDR level of each component, in \code{[0, 1]}.
    #' @param spca_control A control list from \code{\link{trex_spca_control}()}
    #'   (default: \code{trex_spca_control()}).
    #' @param seed Random seed. A negative value (default: -1) gives a run that is not
    #'   reproducible. Each component runs with its own seed derived from it.
    #' @param verbose Whether to print one line per component (default: \code{FALSE}). The
    #'   T-Rex+GVS runs stay quiet.
    #' @param ... Takes the old name \code{control} of the argument \code{spca_control} for one release.
    #'   The old name is deprecated and warns.
    initialize = function(X, M, tFDR,
                          spca_control = trex_spca_control(),
                          seed    = -1L,
                          verbose = FALSE,
                          ...) {
      old <- .constructor_arguments("TRexSPCASelector", list(...), names(match.call()))
      if (!is.null(old$spca_control)) spca_control <- old$spca_control
      # A memory-mapped X is centered in the file during select() and
      # restored ("READ_WRITE"); an R matrix is bound zero-copy.
      is_mmap <- inherits(X, "mmap_matrix")
      if (!is_mmap && !is.matrix(X)) X <- as.matrix(X)
      stopifnot(
        is_mmap || is.numeric(X),
        is.numeric(M),    length(M) == 1L,
        is.numeric(tFDR), length(tFDR) == 1L,
        is.numeric(spca_control$lambda2_ridge_loadings),
        is.logical(verbose)
      )
      # The bounds of the C++ constructor, checked here so that the error comes
      # at construction: the C++ object is built in select().
      if (is.na(M) || M < 1 || M > min(dim(X))) {
        stop("M must be a whole number from 1 to min(n, p) = ", min(dim(X)), ". Got: ", M)
      }
      if (is.na(tFDR) || tFDR < 0 || tFDR > 1) {
        stop("tFDR must be in [0, 1]. Got: ", tFDR)
      }
      # lambda2 == 0 is the degenerate no-ridge case, NOT automatic CV
      # (the sentinel for that is lambda2 < 0). Warn so a user who passed 0
      # expecting CV is not silently handed pure T-LASSO.
      if (isTRUE(spca_control$lambda2 == 0)) {
        warning("spca_control$lambda2 = 0 is the degenerate no-ridge case ",
                "(pure T-LASSO), not automatic cross-validation. ",
                "Use lambda2 < 0 (e.g. -1) to auto-determine lambda2 via CV.")
      }
      # Double storage so the zero-copy select() view aliases this buffer
      # instead of a silent integer->double copy (see .as_double_matrix).
      private$X_ref    <- if (is_mmap) X else .as_double_matrix(X)
      private$M_       <- as.integer(M)
      private$tFDR_    <- as.numeric(tFDR)
      private$seed_    <- as.integer(seed)
      private$verbose_ <- as.logical(verbose)
      private$ctrl     <- spca_control
    },

    #' @description The result of the run as a plain list of class \code{TRexSPCAResult}, with
    #'   \code{Z}, \code{V}, \code{active_sets}, \code{adjusted_explained_variance} and
    #'   \code{cumulative_explained_variance}, in the order of the C++ library. Before \code{select()}
    #'   the matrices and vectors are empty.
    #' @return A list of class \code{TRexSPCAResult}.
    get_result = function() {
      r <- private$result_
      if (is.null(r)) {
        r <- list(Z = matrix(numeric(0), 0, 0), V = matrix(numeric(0), 0, 0), active_sets = list(),
                  adjusted_explained_variance = numeric(0), cumulative_explained_variance = numeric(0))
      }
      .record(r[c("Z", "V", "active_sets", "adjusted_explained_variance", "cumulative_explained_variance")],
              "TRexSPCAResult")
    },

    #' @description Run the T-Rex sparse PCA selection.
    #'
    #' @return Invisible \code{self} for method chaining. The results are in the fields
    #'   \code{Z}, \code{V}, \code{active_sets}, \code{adjusted_explained_variance} and
    #'   \code{cumulative_explained_variance}.
    select = function() {
      selector <- if (inherits(private$X_ref, "mmap_matrix")) trex_spca_select_mmap
                  else trex_spca_select
      private$result_ <- .r_positions(selector(
        private$X_ref,
        private$M_,
        private$tFDR_,
        private$ctrl,
        private$seed_,
        private$verbose_
      ))
      invisible(self)
    }
  ),
  active = list(

    #' @field Z Scores of the sparse components (n x M): column m is the centered \code{X}
    #'   times column m of \code{V}. Before \code{select()} this field and the four that follow
    #'   are empty, as \code{get_result()} gives them.
    Z = function(value) {
      if (!missing(value)) stop("Field is read-only.")
      self$get_result()$Z
    },

    #' @field V Sparse loadings (p x M), each column of unit L2 norm. In \code{"ACTIVE_SET"}
    #'   mode the non-zero entries of column m are the variables of \code{active_sets[[m]]}.
    #'   In \code{"THRESHOLDED"} mode they are the largest ordinary PCA loadings, as many as
    #'   \code{active_sets[[m]]} has entries, which can be other variables.
    V = function(value) {
      if (!missing(value)) stop("Field is read-only.")
      self$get_result()$V
    },

    #' @field active_sets Selected variables per component, a list of M integer vectors
    #'   (1-based), the result of the T-Rex+GVS runs, which aim to control the FDR. In
    #'   \code{"THRESHOLDED"} mode they can differ from the non-zero entries of \code{V}.
    active_sets = function(value) {
      if (!missing(value)) stop("Field is read-only.")
      self$get_result()$active_sets
    },

    #' @field adjusted_explained_variance Adjusted explained variance per component (length M):
    #'   \code{r_mm^2 / (n - 1)}, with \code{r_mm} the m-th diagonal element of R in the QR
    #'   decomposition \code{Z = QR}. The adjustment accounts for sparse components that are
    #'   not orthogonal.
    adjusted_explained_variance = function(value) {
      if (!missing(value)) stop("Field is read-only.")
      self$get_result()$adjusted_explained_variance
    },

    #' @field cumulative_explained_variance Cumulative adjusted explained variance as a fraction of the total
    #'   variance of the centered \code{X} (length M), between 0 and 1. It is not the PEV of
    #'   Definition 1 of the paper, whose denominator (signal EV plus mixed EV) needs the true
    #'   support.
    cumulative_explained_variance = function(value) {
      if (!missing(value)) stop("Field is read-only.")
      self$get_result()$cumulative_explained_variance
    }
  )
)


#' Construct a T-Rex+SPCA selector
#'
#' @description Constructs an object of the class [TRexSPCASelector], whose page lists its methods
#'   and fields. The class name stays as the old way to construct it for one release:
#'   \code{TRexSPCASelector$new()} is deprecated and warns.
#'
#' @param X Design matrix (n x p) in memory, or an \code{mmap_matrix} opened in \code{"READ_WRITE"}
#'   mode. Both are bound without a copy. \code{X} is centered in place during \code{select()} and
#'   restored on return.
#' @param M Number of sparse principal components, 1 to \code{min(n, p)}.
#' @param tFDR Target FDR level of each component, in \code{[0, 1]}.
#' @param spca_control A control list from \code{\link{trex_spca_control}()}. \code{NULL} (default)
#'   takes \code{trex_spca_control()}.
#' @param seed Random seed. A negative value (default: -1) gives a run that is not reproducible.
#'   Each component runs with its own seed derived from it.
#' @param verbose Whether to print one line per component (default: \code{FALSE}). The T-Rex+GVS
#'   runs stay quiet.
#'
#' @return An object of the class [TRexSPCASelector].
#'
#' @examples
#' \donttest{
#' set.seed(1)
#' n <- 100; p <- 30
#' X <- matrix(rnorm(n * p), n, p)
#' sel <- trex_spca_selector(X, M = 2, tFDR = 0.2,
#'                           spca_control = trex_spca_control(K = 5))
#' sel$select()
#' sel$adjusted_explained_variance
#' sel$active_sets
#' }
#'
#' @family T-Rex selectors and controls
#' @export
trex_spca_selector <- function(X, M, tFDR, spca_control = NULL, seed = -1, verbose = FALSE) {
  if (is.null(spca_control)) spca_control <- trex_spca_control()
  .TRexSPCASelector$new(X, M, tFDR, spca_control = spca_control, seed = seed, verbose = verbose)
}
