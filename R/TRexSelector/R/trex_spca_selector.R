# =============================================================================
# trex_spca_selector.R - TRexSPCASelector class and control parameter constructor
# =============================================================================

#' @name trex_spca_control
#'
#' @title T-Rex+SPCA Control Parameters
#'
#' @description Build the control list of the T-Rex sparse PCA selector (T-Rex+SPCA),
#'   \code{\link{trex_spca_selector}()}. It takes the arguments of \code{\link{trex_gvs_control}()} and of
#'   \code{\link{trex_control}()} behind its own, so every setting of the T-Rex+GVS run of each
#'   component sits in this one list. The selector takes the two solvers of \code{solver_type}
#'   alone, and three inherited settings follow a rule of it: \code{gvs_type} and
#'   \code{lambda2_method} state theirs below, and the L-loop strategies "PERMUTATION" and
#'   "PERMUTATION_SEEDED" of \code{lloop_strategy} are refused.
#'
#' @param tFDR Target FDR level of each component in \code{[0, 1]} (default: 0.1).
#' @param M Number of sparse principal components, 1 to \code{min(n, p)} (default: 2).
#' @param seed Random seed (default: -1). A seed of 0 or more makes the run reproducible, and
#'   component m runs its T-Rex+GVS selection with \code{seed + m - 1}, so the first component
#'   takes the seed itself. A negative seed gives a run that is not reproducible.
#' @param verbose Whether to print one line per component (default: FALSE). The T-Rex+GVS runs stay
#'   quiet. The lines go to the console one at a time, so \code{capture.output()} and \code{sink()}
#'   take them in their order.
#' @param spca_mode Assembly of the sparse loading vectors. \code{"ACTIVE_SET"} (default) is the
#'   ridge regression of the component on the selected variables, normalized to unit length
#'   (the T-Rex PCA of the paper). \code{"THRESHOLDED"} keeps the largest ordinary PCA
#'   loadings in absolute value, as many as variables were selected, normalized to unit
#'   length (the T-Rex Thresholded PCA of the paper).
#' @param lambda2_ridge_loadings Ridge penalty of the loading assembly in
#'   \code{"ACTIVE_SET"} mode (default: \code{1e-6}), at least 0. The selector refuses a negative
#'   value in both modes. Not used in \code{"THRESHOLDED"} mode.
#' @param gvs_type Penalty of the T-Rex+GVS runs. Only \code{"EN"} (default, elastic net) is
#'   accepted: the method is defined on the elastic net, and \code{"IEN"} is refused.
#' @param lambda2 Ridge part of the elastic net of the T-Rex+GVS runs. A negative value
#'   (default: \code{-1}) lets the rule \code{lambda2_method} choose it, \code{0} is the
#'   T-LASSO without the ridge part (the selector warns once), and a positive value is used
#'   as it is. The value must
#'   be finite. A supplied value refers to the scale of the standardized columns. Under
#'   \code{scaling_mode = "ZSCORE"} the columns have the squared norm \code{n - 1}, so the
#'   same shrinkage needs the value times \code{n - 1}.
#' @param lambda2_method Rule that chooses \code{lambda2} when \code{lambda2 < 0}:
#'   \code{"CV_1SE_CCD"} (default), \code{"CV_MIN_CCD"}, \code{"CV_1SE_SVD"} or
#'   \code{"CV_MIN_SVD"}. The rules of the informed elastic net are refused.
#' @param tenet_aug_use_lars Logical. For \code{solver_type = "TENET_AUG"}: run the augmented
#'   system with a pure-LARS inner path that never drops variables (\code{TRUE}) instead of
#'   the LASSO inner path that can (\code{FALSE}, default). Ignored for \code{"TENET"}.
#' @param K Number of random experiments of each T-Rex+GVS run (default: 20, at least 2).
#' @param max_dummy_multiplier Cap of the dummy multiplier of each T-Rex+GVS run: the L-loop
#'   adds dummies up to this many times the number of variables (default: 10).
#' @param solver_type Elastic net solver of the T-Rex+GVS runs. \code{"TENET_AUG"} (default) is
#'   the elastic net as a LASSO on row-augmented data, the form of the paper.
#'   \code{"TENET"} is the elastic net on the Gram matrix. Both solve the same elastic net
#'   problem and select the same variables. Any other solver is refused.
#' @param precentered No effect here: T-Rex+SPCA centers \code{X} in every run, so its T-Rex+GVS runs
#'   always take centered data.
#' @param cv_n_lambda Number of points on the \code{lambda2} grid of the rules \code{"CV_1SE_CCD"},
#'   \code{"CV_MIN_CCD"}, \code{"CV_1SE_SVD"} and \code{"CV_MIN_SVD"} (default: 1000, where
#'   \code{trex_gvs_control()} has 100). A component regresses its PCA score, a response without noise,
#'   so the CV error falls toward the floor of the grid, and the finer grid keeps the 1SE pick off its
#'   last point. Ignored when \code{lambda2 >= 0}.
#'
#' @param ... Takes the old names \code{lambda_2}, \code{en_solver} and \code{mode} of the arguments \code{lambda2},
#'   \code{solver_type} and \code{spca_mode} for one release. The old names are deprecated
#'   and warn.
#'
#' @inheritParams trex_gvs_control
#' @inheritParams trex_control
#'
#' @return A named list for \code{\link{trex_spca_selector}()}.
#'
#' @examples
#' trex_spca_control()
#' trex_spca_control(spca_mode = "THRESHOLDED", K = 10)
#' trex_spca_control(lambda2 = 0.01)
#'
#' @family T-Rex selectors and controls
#' @export
trex_spca_control <- function(tFDR = 0.1,
                              M = 2,
                              spca_mode = "ACTIVE_SET",
                              lambda2_ridge_loadings = 1e-6,
                              gvs_type = "EN",
                              corr_max = 0.5,
                              hc_linkage = "SINGLE",
                              lambda2 = -1.0,
                              lambda2_method = "CV_1SE_CCD",
                              tenet_aug_use_lars = FALSE,
                              prior_groups = NULL,
                              cv_n_folds = 10,
                              cv_n_lambda = 1000,
                              cv_n_lambda1 = 40,
                              cv_n_lambda2 = 100,
                              cv_dfmax_ratio = 0.8,
                              cv_seed = -1,
                              group_labels = NULL,
                              solver_type = "TENET_AUG",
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
                              precentered = FALSE,
                              seed = -1,
                              verbose = FALSE) {
  .owns_texts("trex_spca_control")
  .check_run_fields(tFDR, seed, verbose)
  # the glue would read TRUE as 1 at a number
  .no_flags_at_numbers()
  spca_mode <- .match_enum(spca_mode, c("ACTIVE_SET", "THRESHOLDED"), "spca_mode",
                           .OLD_VALUES$trex_spca_control$spca_mode)
  # T-Rex+SPCA is defined on the elastic net, so an IEN request is an error
  if (!identical(toupper(gvs_type), "EN"))
    .stop_text("gvs_type must be \"EN\". T-Rex+SPCA is ",
               "defined on the elastic net, and the informed elastic net (IEN) is ",
               "not supported. Got: ", .shown(gvs_type))
  lambda2_method <- .match_enum(lambda2_method,
                                c("CV_1SE_CCD", "CV_MIN_CCD", "CV_1SE_SVD", "CV_MIN_SVD"),
                                "lambda2_method")
  solver_type <- .match_enum(solver_type, c("TENET_AUG", "TENET"), "solver_type")
  .numeric_arguments(lambda2_ridge_loadings = lambda2_ridge_loadings, lambda2 = lambda2, K = K)
  .at_least(max_dummy_multiplier, "max_dummy_multiplier", 1)
  # The settings of the T-Rex+GVS run of each component and the base settings
  gvs <- trex_gvs_control(gvs_type = gvs_type, corr_max = corr_max, hc_linkage = hc_linkage, lambda2 = lambda2,
                          lambda2_method = lambda2_method,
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
                          precentered = precentered, tFDR = tFDR, seed = seed, verbose = verbose)
  .whole_number(M, "M")
  c(list(M = M, spca_mode = spca_mode, lambda2_ridge_loadings = as.numeric(lambda2_ridge_loadings)), gvs)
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
#' A warning of the T-Rex+GVS run of a component starts with the name of that run,
#' "TRexGVSSelector: ". The checks at construction speak under the name of this selector.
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
#' sel <- trex_spca_selector(X, trex_spca_control(tFDR = 0.2, M = 2, K = 5))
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
    ctrl    = NULL,
    ptr     = NULL,
    result_ = NULL
  ),
  public = list(

    #' @description Create a new TRexSPCASelector object. Use \code{\link{trex_spca_selector}()}, which calls
    #'   this constructor. \code{TRexSPCASelector$new()} is deprecated. For one release it takes the
    #'   arguments of 2.0.3, such as \code{tFDR} and \code{seed}, and warns.
    #'
    #' @param X Design matrix (n x p) in memory, or an \code{mmap_matrix} opened in
    #'   \code{"READ_WRITE"} mode. Both are bound without a copy. \code{X} is centered in place
    #'   during \code{select()}, an R matrix as a memory-mapped one, and restored on return, up
    #'   to rounding (pass \code{X + 0} to keep the bits). The construction reads \code{X} and
    #'   stops for a non-finite entry or a constant column.
    #' @param spca_control A control list from \code{\link{trex_spca_control}()}, with the target
    #'   \code{tFDR} of each component, the number of components \code{M}, the \code{seed} and the
    #'   output \code{verbose}. \code{NULL} (default) takes \code{trex_spca_control()}. A value
    #'   that the selector refuses stops the construction.
    initialize = function(X, spca_control = NULL) {
      .owns_texts("TRexSPCASelector")
      if (is.null(spca_control)) spca_control <- trex_spca_control()
      # The group numbers 1 to M without gaps, also of a list changed by hand behind trex_spca_control()
      if (!is.null(spca_control$prior_groups)) {
        .check_group_numbers(spca_control$prior_groups, "prior_groups")
      }
      # A memory-mapped X is centered in the file during select() and
      # restored ("READ_WRITE"); an R matrix is bound zero-copy.
      is_mmap <- inherits(X, "mmap_matrix")
      if (!is_mmap && !is.matrix(X)) X <- as.matrix(X)
      M <- spca_control$M
      tFDR <- spca_control$tFDR
      if (!is_mmap && !is.numeric(X)) {
        .stop_text("X must be a numeric matrix or a memory-mapped matrix. Got: ", .what_is(X))
      }
      .numeric_arguments(lambda2_ridge_loadings = spca_control$lambda2_ridge_loadings)
      # The library checks the bounds of M and tFDR. A whole number is checked here, so NA and a
      # fraction of a list changed by hand never reach the library.
      .whole_number(M, "M")
      # Double storage so the zero-copy select() view aliases this buffer
      # instead of a silent integer->double copy (see .as_double_matrix).
      private$X_ref <- if (is_mmap) X else .as_double_matrix(X)
      private$ctrl  <- spca_control
      # The C++ selector checks the rest of the control and the design
      private$ptr <- if (is_mmap) {
        .r_positions(trex_spca_mmap_create(get_ptr(private$X_ref), spca_control))
      } else {
        .r_positions(trex_spca_create(private$X_ref, spca_control))
      }
    },

    #' @description The result of the run as a plain list of class \code{TRexSPCAResult}, with
    #'   \code{Z}, \code{V}, \code{active_sets}, \code{adjusted_explained_variance},
    #'   \code{cumulative_explained_variance}, \code{mean_FDP_hat} and \code{sd_FDP_hat}, in the order
    #'   of the C++ library. Before \code{select()} the matrices and vectors are empty.
    #' @return A list of class \code{TRexSPCAResult}.
    get_result = function() {
      r <- private$result_
      if (is.null(r)) {
        r <- list(Z = matrix(numeric(0), 0, 0), V = matrix(numeric(0), 0, 0), active_sets = list(),
                  adjusted_explained_variance = numeric(0), cumulative_explained_variance = numeric(0),
                  mean_FDP_hat = numeric(0), sd_FDP_hat = numeric(0))
      }
      .record(r[c("Z", "V", "active_sets", "adjusted_explained_variance", "cumulative_explained_variance",
                  "mean_FDP_hat", "sd_FDP_hat")],
              "TRexSPCAResult")
    },

    #' @description Whether \code{select()} can still run. A selector runs once.
    #' @return \code{TRUE} before a run. \code{FALSE} after \code{select()}, also one that
    #'   ended with an error.
    can_select = function() {
      trex_spca_can_select(private$ptr)
    },

    #' @description Run the T-Rex sparse PCA selection. A selector runs once, as the other
    #'   T-Rex selectors: a second call stops with an error.
    #'
    #' @return Invisible \code{self} for method chaining. The results are in the fields
    #'   \code{Z}, \code{V}, \code{active_sets}, \code{adjusted_explained_variance},
    #'   \code{cumulative_explained_variance}, \code{mean_FDP_hat} and \code{sd_FDP_hat}.
    select = function() {
      private$result_ <- .r_positions(trex_spca_select(private$ptr))
      invisible(self)
    }
  ),
  active = list(

    #' @field Z Scores of the sparse components (n x M): column m is the centered \code{X}
    #'   times column m of \code{V}. Before \code{select()} this field and the six that follow
    #'   are empty, as \code{get_result()} gives them.
    Z = function(value) {
      if (!missing(value)) .read_only(self, "Z")
      self$get_result()$Z
    },

    #' @field V Sparse loadings (p x M), each column of unit L2 norm. In \code{"ACTIVE_SET"}
    #'   mode the non-zero entries of column m are the variables of \code{active_sets[[m]]}.
    #'   In \code{"THRESHOLDED"} mode they are the largest ordinary PCA loadings, as many as
    #'   \code{active_sets[[m]]} has entries, which can be other variables.
    V = function(value) {
      if (!missing(value)) .read_only(self, "V")
      self$get_result()$V
    },

    #' @field active_sets Selected variables per component, a list of M integer vectors
    #'   (1-based), the result of the T-Rex+GVS runs, which aim to control the FDR. In
    #'   \code{"THRESHOLDED"} mode they can differ from the non-zero entries of \code{V}.
    active_sets = function(value) {
      if (!missing(value)) .read_only(self, "active_sets")
      self$get_result()$active_sets
    },

    #' @field adjusted_explained_variance Adjusted explained variance per component (length M):
    #'   \code{r_mm^2 / (n - 1)}, with \code{r_mm} the m-th diagonal element of R in the QR
    #'   decomposition \code{Z = QR}. The adjustment accounts for sparse components that are
    #'   not orthogonal.
    adjusted_explained_variance = function(value) {
      if (!missing(value)) .read_only(self, "adjusted_explained_variance")
      self$get_result()$adjusted_explained_variance
    },

    #' @field cumulative_explained_variance Cumulative adjusted explained variance as a fraction of the total
    #'   variance of the centered \code{X} (length M), between 0 and 1. It is not the PEV of
    #'   Definition 1 of the paper, whose denominator (signal EV plus mixed EV) needs the true
    #'   support.
    cumulative_explained_variance = function(value) {
      if (!missing(value)) .read_only(self, "cumulative_explained_variance")
      self$get_result()$cumulative_explained_variance
    },

    #' @field mean_FDP_hat Mean of the FDP estimate of the selection of each component over the K
    #'   random experiments (length M): \code{mean_FDP_hat} of the T-Rex+GVS run of the component
    #'   (see \code{\link{TRexSelector}}), the mean of its jackknife pseudo-values. 0 for a
    #'   component without a selected variable.
    mean_FDP_hat = function(value) {
      if (!missing(value)) .read_only(self, "mean_FDP_hat")
      self$get_result()$mean_FDP_hat
    },

    #' @field sd_FDP_hat Standard error of the FDP estimate of each component with respect to the
    #'   K random experiments (length M): \code{sd_FDP_hat} of the T-Rex+GVS run of the component.
    #'   It carries no confidence level. The M components belong to M responses, so the entries
    #'   are not pooled.
    sd_FDP_hat = function(value) {
      if (!missing(value)) .read_only(self, "sd_FDP_hat")
      self$get_result()$sd_FDP_hat
    }
  )
)


#' Construct a T-Rex+SPCA selector
#'
#' @description Constructs an object of the class [TRexSPCASelector], whose page lists its methods
#'   and fields. The class name stays as the old way to construct it for one release:
#'   \code{TRexSPCASelector$new()} is deprecated and warns. It takes the arguments of 2.0.3,
#'   \code{(X, M, tFDR, control, seed, verbose)}, and writes \code{M}, \code{tFDR}, \code{seed} and
#'   \code{verbose} into a copy of the control.
#'
#' @param X Design matrix (n x p) in memory, or an \code{mmap_matrix} opened in \code{"READ_WRITE"}
#'   mode. Both are bound without a copy. \code{X} is centered in place during \code{select()}, an
#'   R matrix as a memory-mapped one, and restored on return, up to rounding (pass \code{X + 0} to
#'   keep the bits). The construction reads \code{X} and stops for a non-finite entry or a constant
#'   column.
#' @param spca_control A control list from \code{\link{trex_spca_control}()}: the target \code{tFDR}
#'   of each component, the number of components \code{M}, the settings of the T-Rex+GVS runs and of
#'   the loading assembly, the \code{seed} (component m runs with \code{seed + m - 1})
#'   and the output \code{verbose}. \code{NULL} (default) takes \code{trex_spca_control()}. A value
#'   that the selector refuses stops the construction, as for the other T-Rex selectors.
#'
#' @return An object of the class [TRexSPCASelector].
#'
#' @examples
#' \donttest{
#' set.seed(1)
#' n <- 100; p <- 30
#' X <- matrix(rnorm(n * p), n, p)
#' sel <- trex_spca_selector(X, trex_spca_control(tFDR = 0.2, M = 2, K = 5))
#' sel$select()
#' sel$adjusted_explained_variance
#' sel$active_sets
#' }
#'
#' @family T-Rex selectors and controls
#' @export
trex_spca_selector <- function(X, spca_control = NULL) {
  .owns_texts("TRexSPCASelector")
  .check_control_argument("spca_control", spca_control, "trex_spca_control")
  .TRexSPCASelector$new(X, spca_control = spca_control)
}
