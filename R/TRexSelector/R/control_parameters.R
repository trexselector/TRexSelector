# =============================================================================
# Control parameter constructor functions for the T-Rex selector variants.
#
# These mirror the Cpp struct hierarchy:
#   trex_control()                   -> TRexControl
#   trex_da_control()                -> TRexDAControl
#   trex_gvs_control()               -> TRexGVSControl
#   trex_screening_control()         -> TRexScreeningControl
#   trex_biobank_screening_control() -> TRexBiobankScreeningControl
# A string of an enumeration is matched in any case.
# =============================================================================

#' @name trex_control
#'
#' @title T-Rex Control Parameters
#'
#' @description Build a control list for the T-Rex selectors. The strings of the enumerated arguments
#'   are the enumerators of the C++ library and the Python package, matched in any case.
#'
#' @note **Seeds.** The seed is a field of the control, so a selector takes it with the other settings,
#'   for example \code{trex_selector(X, y, trex_control(seed = 42))}. A seed of 0 or more makes a run
#'   deterministic and reproducible: the same seed draws the same dummies. A negative seed (the default
#'   -1) draws them from the hardware entropy source, and the run is not reproducible bit by bit. A Monte
#'   Carlo study gives every trial a seed of its own, or uses -1.
#'
#' @param tFDR Target FDR level in \code{[0, 1]} (default: 0.1). The selector checks the range.
#' @param seed Random seed (default: -1). A seed of 0 or more makes the run deterministic and
#'   reproducible: the same seed draws the same dummies. A negative seed draws them from the hardware
#'   entropy source, and the run is not reproducible bit by bit.
#' @param verbose Whether to print progress (default: TRUE), one line at a time to the console, so
#'   \code{capture.output()} and \code{sink()} take the lines in their order.
#' @param solver_type Solver algorithm: "TLARS", "TLASSO", "TENET", "TENET_AUG",
#'   "TSTAGEWISE", "TSTEPWISE", "TOMP", "TGP", "TACGP", "TMP", "TNCGMP",
#'   "TOOLS", "TAFS" (default: "TLARS"). "TENET_AUG"
#'   is the row-augmented formulation of the TENET elastic net (proved
#'   equivalent for \code{lambda2 >= 0}) and is accepted wherever TENET
#'   runs; it solves with the standard LASSO inner path unless the optional
#'   \code{tenet_aug_use_lars} is set. The IEN-family names "TIENET" and
#'   "TIENET_AUG" are accepted by the parser but only dispatchable inside
#'   \code{\link{trex_gvs_selector}()} with \code{gvs_type = "IEN"}; "TIKNET" needs a
#'   penalty matrix and is dispatchable only inside
#'   \code{\link{trex_tikhonov_selector}()}. The other selectors refuse both families
#'   at construction.
#' @param K Number of random experiments (default: 20, at least 2).
#' @param tloop_stagnation_stop Whether to stop the T-loop on stagnation. NULL
#'   (default) leaves the choice to the C++ core, the same rule on every
#'   surface: FALSE for the path solvers (TLARS, TLASSO, TENET, TENET_AUG,
#'   TIENET, TIENET_AUG and TIKNET), TRUE for the greedy ones (the OMP family,
#'   TSTEPWISE, TSTAGEWISE, TAFS, TNCGMP, TOOLS).
#' @param tloop_max_stagnant_steps Number of T steps in a row without a growing
#'   selection that ends the T-loop under the stagnation stop (default: 5, at
#'   least 1). The selection is counted at the highest voting level whose FDP
#'   estimate does not exceed \code{tFDR}.
#' @param parallel_rnd_experiments Run the K random experiments in parallel
#'   (default: \code{FALSE}, the experiments run in sequence). Inside a
#'   parallel run every solver runs serially; the lean L-loop strategies
#'   (\code{"SEEDED"}, \code{"PERMUTATION"}, \code{"PERMUTATION_SEEDED"})
#'   always run their experiments in sequence. Was \code{use_openmp}.
#' @param use_memory_mapping Keep the dummy matrices in memory-mapped files
#'   instead of in memory (default: FALSE).
#' @param max_outer_threads Threads of the parallel K-loop (default: 1; a
#'   whole number of at least 1), capped at \code{K}. Ignored while
#'   \code{parallel_rnd_experiments} is \code{FALSE}.
#' @param max_inner_threads Thread budget of the solvers' own passes over
#'   the design (default: 1, serial; a whole number of at least 1). Live
#'   when the experiments run in sequence; inside a parallel run the
#'   solvers stay serial. A pass splits only above about a million entries
#'   of the design, so small problems run serially whatever the budget.
#' @param max_dummy_multiplier Cap of the dummy multiplier: the L-loop adds dummies up to
#'   this many times the number of variables (default: 10).
#' @param use_max_T_stop Whether the T-loop ends at \code{ceiling(n / 2)} at the latest
#'   (default: TRUE). Without the bound it can run up to the number of dummies.
#' @param opt_thresh Reference voting level of the L-loop (default: 0.75, in
#'   \code{[0, 1]}). The L-loop raises L until the FDP estimate at the largest
#'   voting level that does not exceed \code{opt_thresh} is at or below
#'   \code{tFDR}.
#' @param lloop_strategy L-loop strategy (default: "STANDARD", as in C++ and
#'   Python). "STANDARD" draws fresh dummies at every L step, as the 1.x
#'   versions do. "HCONCAT" keeps the dummies of the earlier steps and appends
#'   p columns per step, which is faster. The two gave nearly the same FDR in
#'   simulations and can select differently. "PERMUTATION" stores one base
#'   dummy matrix and permutes its rows per experiment. "SKIPL" skips the
#'   L-loop and runs with \code{max_dummy_multiplier} times p dummies at once.
#'   The seeded variants re-derive the dummies from the seed at every step and
#'   store nothing: "SEEDED" is the storage-free twin of "STANDARD"
#'   (bit-identical to "STANDARD" for the same seed) and "PERMUTATION_SEEDED"
#'   the storage-free twin of "PERMUTATION".
#' @param tol Numerical tolerance of the selector (default: 1e-6), positive and finite: the
#'   threshold of its own comparisons and the tolerance of the solvers in its random experiments.
#'   A stand-alone solver defaults to machine epsilon (\code{\link{tsolver_options}}).
#'   The two tolerances serve different purposes and differ on purpose.
#' @param lambda2 Elastic-net L2 penalty (TENET hyperparameter, default: 0.1).
#' @param rho_afs Shrinkage step of TAFS in (0, 1] (default: 0.3); 1 is forward stepwise.
#' @param ncgmp_variant NCGMP variant: 0 is \code{LINE_SEARCH} and 1 is \code{FULLY_CORRECTIVE}
#'   (default: 0).
#' @param exch_tie_alpha Exchangeable-tie band width of the greedy solvers
#'   (TOMP, TOOLS, TGP, TACGP, TMP, TNCGMP and TAFS), in units of the pairwise
#'   ranking-noise sd. When > 0, statistically indistinguishable top
#'   candidates within highly correlated clusters are picked uniformly at
#'   random per step, restoring the within-experiment occurrence spread that
#'   the dependency-aware (DA) deflation relies on.
#'   \code{-1} (default): the selector decides. \code{\link{trex_da_selector}()} runs
#'   with 0.25, every other selector without the band. \code{0} turns the
#'   band off, also under T-Rex+DA. The path solvers and the stepwise and stagewise solvers ignore
#'   the option.
#' @param exch_tie_floor Minimum absolute correlation for exchangeable-tie
#'   candidates, in [0, 1) (default: 0.5). A value outside the range is
#'   clamped into it. Ignored unless \code{exch_tie_alpha > 0}.
#' @param tenet_aug_use_lars Logical, for \code{solver_type = "TENET_AUG"} in the
#'   plain/DA/screening selectors. The default \code{FALSE} runs the
#'   STANDARD LASSO inner path (variables can be dropped); \code{TRUE}
#'   opts into the pure-LARS inner path that never drops variables.
#'   \code{\link{trex_gvs_control}()} has the argument of the same name for
#'   \code{\link{trex_gvs_selector}()}. Ignored by every other solver.
#' @param dummy_distribution Dummy variable distribution, created with
#'   \code{\link{trex_dummy_distribution}} (default: standard Normal).
#' @param scaling_mode Working-design convention, one of \code{"L2"}
#'   (default), \code{"ZSCORE"} or \code{"NONE"}. \code{"L2"} centers
#'   \code{X} and \code{y} inside the selector and divides each column of
#'   \code{X} by its L2 norm; \code{"ZSCORE"} centers and divides by the
#'   sample SD (glmnet \code{standardize = TRUE} convention); the dummies
#'   follow the same convention. \code{"NONE"} takes \code{X} and \code{y}
#'   exactly as supplied (no centering, no scaling): pre-center and
#'   pre-scale as the model demands (\code{\link{trex_normalize_design}}
#'   reproduces the selector's own preprocessing), or supply an
#'   intercept-free dictionary (steering vectors, Vandermonde, Fourier
#'   atoms) whose columns must not be centered. The dummies keep the
#'   unit-L2 standard, so a \code{"NONE"} design should be
#'   unit-L2-commensurate (a warning names columns whose L2 norm leaves
#'   \[0.25, 4\]). Non-finite entries and dead columns (constant under
#'   \code{"L2"} / \code{"ZSCORE"}, all-zero under \code{"NONE"}) are
#'   rejected in every mode with the column named. \code{"L2"} and
#'   \code{"ZSCORE"} standardize the design in place and restore it, so a
#'   memory-mapped design must be open in \code{"READ_WRITE"} mode; under
#'   \code{"NONE"} nothing is written and \code{"READ_ONLY"} mode suffices.
#' @param precentered Logical (default \code{FALSE}). Under \code{scaling_mode = "NONE"}: the caller
#'   centered \code{X} and \code{y}. The solvers then count the intercept, so the active set is capped at
#'   \code{n - 1} as under \code{"L2"} and \code{"ZSCORE"}, and a design pre-normalized with
#'   \code{\link{trex_normalize_design}} selects exactly what the raw design selects under \code{"L2"}. The
#'   selector warns once if a column of \code{X} or \code{y} is not centered. \code{FALSE} takes \code{X}
#'   and \code{y} as supplied, for example a dictionary whose columns must not be centered. Under
#'   \code{"L2"} and \code{"ZSCORE"} the selector centers itself and the field has no effect.
#'
#' @param ... Takes the old names \code{solver} and \code{opt_threshold} of the arguments \code{solver_type} and
#'   \code{opt_thresh} for one release. The old names are deprecated
#'   and warn.
#'
#' @return A named list for \code{\link{trex_selector}()}.
#'
#' @examples
#' trex_control()
#' trex_control(solver_type = "TLASSO", K = 10)
#' trex_control(scaling_mode = "NONE")  # user-managed centering and scaling
#'
#' @family T-Rex selectors and controls
#' @export
trex_control <- function(tFDR = 0.1,
                         solver_type = "TLARS",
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
                         lambda2 = 0.1,
                         rho_afs = 0.3,
                         ncgmp_variant = 0,
                         exch_tie_alpha = -1,
                         exch_tie_floor = 0.5,
                         tenet_aug_use_lars = FALSE,
                         dummy_distribution = trex_dummy_distribution(),
                         scaling_mode = "L2",
                         precentered = FALSE,
                         seed = -1,
                         verbose = TRUE) {
  .owns_texts("trex_control")

  .check_run_fields(tFDR, seed, verbose)
  # the glue would read TRUE as 1 at a number
  .no_flags_at_numbers()
  .at_least(max_dummy_multiplier, "max_dummy_multiplier", 1)
  solver_type <- .match_enum(solver_type,
                             c("TLARS", "TLASSO", "TENET", "TSTEPWISE", "TSTAGEWISE", "TOMP", "TGP", "TACGP", "TMP",
                               "TNCGMP", "TOOLS", "TAFS", "TENET_AUG", "TIENET", "TIENET_AUG", "TIKNET"),
                             "solver_type")
  lloop_strategy <- .match_enum(lloop_strategy, c("SKIPL", "STANDARD", "HCONCAT", "PERMUTATION",
                                                 "PERMUTATION_SEEDED", "SEEDED"), "lloop_strategy")
  scaling_mode <- .match_enum(scaling_mode, c("L2", "ZSCORE", "NONE"), "scaling_mode")
  .flag(precentered, "precentered")
  .at_least(tloop_max_stagnant_steps, "tloop_max_stagnant_steps", 1)
  .at_least(max_outer_threads, "max_outer_threads", 1)
  .at_least(max_inner_threads, "max_inner_threads", 1)

  # NULL stays NULL: the C++ core resolves it by its own solver rule, the one
  # source of the default for the three surfaces
  if (!is.null(tloop_stagnation_stop)) {
    tloop_stagnation_stop <- as.logical(tloop_stagnation_stop)
  }

  list(
    tFDR                    = tFDR,
    solver_type             = solver_type,
    K                       = K,
    max_dummy_multiplier    = max_dummy_multiplier,
    use_max_T_stop          = use_max_T_stop,
    opt_thresh              = opt_thresh,
    lloop_strategy          = lloop_strategy,
    tloop_stagnation_stop   = tloop_stagnation_stop,
    tloop_max_stagnant_steps = tloop_max_stagnant_steps,
    parallel_rnd_experiments = as.logical(parallel_rnd_experiments),
    use_memory_mapping      = use_memory_mapping,
    max_outer_threads       = max_outer_threads,
    max_inner_threads       = max_inner_threads,
    tol                     = tol,
    lambda2                 = lambda2,
    rho_afs                 = rho_afs,
    ncgmp_variant           = ncgmp_variant,
    exch_tie_alpha          = exch_tie_alpha,
    exch_tie_floor          = exch_tie_floor,
    tenet_aug_use_lars      = tenet_aug_use_lars,
    dummy_distribution      = dummy_distribution,
    scaling_mode            = scaling_mode,
    precentered             = precentered,
    seed                    = seed,
    verbose                 = verbose
  )
}


# tFDR, seed and verbose of a control: a number, a whole number and a flag. A positional call of a
# release before 2.1.0 put a string or a flag where tFDR stands now and stops here. The selector of
# the C++ library checks the range of tFDR, with one text on the three surfaces.
.check_run_fields <- function(tFDR, seed, verbose) {
  if (!is.numeric(tFDR) || length(tFDR) != 1L) {
    .stop_text("tFDR must be in [0, 1]. Got: ", paste(format(tFDR), collapse = ", "))
  }
  # A seed of the library is an int of C++, so R's integer range bounds it
  if (!is.numeric(seed) || length(seed) != 1L || !is.finite(seed) || seed != round(seed) ||
      abs(seed) > .Machine$integer.max) {
    .stop_text("seed must be a whole number between -", .Machine$integer.max, " and ", .Machine$integer.max,
               ". Got: ", paste(format(seed), collapse = ", "))
  }
  .flag(verbose, "verbose")
  invisible(NULL)
}


# A field that only the lists of one control function of a method hold, so that .check_control_argument()
# knows the kind of a list. The base control has none: a list built by hand with a few of its fields reaches
# the checks of the library.
.CONTROL_MARKERS <- c(
  trex_da_control = "da_method", trex_gvs_control = "gvs_type", trex_screening_control = "screening_method",
  trex_biobank_screening_control = "lower_bound_FDR", trex_spca_control = "spca_mode",
  trex_tikhonov_control = "penalty_structure"
)

# The control function that built a list: the most special one whose field the list holds. The control
# of T-Rex+SPCA holds the fields of T-Rex+GVS, and the one of the biobank screening those of the screening.
.control_kind <- function(value) {
  for (maker in c("trex_spca_control", "trex_biobank_screening_control", "trex_gvs_control",
                  "trex_screening_control", "trex_da_control", "trex_tikhonov_control")) {
    if (.CONTROL_MARKERS[[maker]] %in% names(value)) return(maker)
  }
  "trex_control"
}

# The control argument of a selector function or a power rule: a control list of maker() or NULL. A
# number in its place, the target of a call of a release before 2.1.0, stops with the way of today, and
# so does a list of another kind, whose text ends with what the function got.
.check_control_argument <- function(name, value, maker) {
  if (is.null(value)) {
    return(invisible(NULL))
  }
  way <- if (maker == "trex_spca_control") {
    paste0(" The number of components M, the target tFDR, the seed and the output verbose are arguments of ",
           maker, "(), such as ", maker, "(M = 2, tFDR = 0.05).")
  } else {
    paste0(" The target tFDR, the seed and the output verbose are arguments of ", maker, "(), such as ", maker,
           "(tFDR = 0.05).")
  }
  if (is.list(value) && !is.null(names(value)) && all(names(value) != "")) {
    kind <- .control_kind(value)
    marker <- .CONTROL_MARKERS[maker]
    if (kind == maker || (kind == "trex_control" && is.na(marker))) {
      return(invisible(NULL))
    }
    got <- if (kind == "trex_control") {
      paste("a list without the field", marker)
    } else {
      # A derived control or the control of another method: the selector would drop its own fields
      paste0("a list of ", kind, "(), which belongs to ", sub("_control$", "_selector", kind), "()")
    }
    way <- ""
  } else if (is.list(value) && length(value) == 0L) {
    got <- "an empty list"
  } else if (is.atomic(value) && length(value) == 1L) {
    got <- format(value)
  } else {
    got <- paste("an object of class", class(value)[1L])
  }
  .stop_text(name, " must be a list from ", maker, "() or NULL. Got: ", got, ".", way)
}


# The base part of the control of a method: the list of trex_control() without the fields that belong
# to the method in its own list (lambda2 and tenet_aug_use_lars of GVS, SPCA and Tikhonov).
.base_part <- function(base, own) {
  base[setdiff(names(base), own)]
}


# Group numbers of an R argument: 1 to M without gaps, one whole number per
# variable. The core counts from 0, so its own messages would not fit R.
.check_group_numbers <- function(groups, name) {
  whole <- is.numeric(groups) && length(groups) > 0 && !anyNA(groups) &&
    all(groups == round(groups))
  if (!whole || min(groups) < 1 || length(unique(groups)) != max(groups)) {
    .stop_text(name, " must number the groups 1 to M without gaps, with one whole ",
               "number per variable.")
  }
  invisible(NULL)
}


# The linkage of the clustering of a control, in any case. Every linkage of the library is a name, and the
# library refuses the ones that a selector cannot use where it reads the linkage.
.match_linkage <- function(hc_linkage) {
  .match_enum(hc_linkage, .LINKAGE_METHODS, "hc_linkage")
}


#' @name trex_da_control
#'
#' @title T-Rex+DA Control Parameters
#'
#' @description Build a control list for the dependency-aware T-Rex selector,
#'   \code{\link{trex_da_selector}()}. T-Rex+DA puts no restriction on a base setting.
#'
#' @param da_method Dependency model (default: "BT"). "BT", the binary tree, is made
#'   for disjoint groups of highly correlated variables. "NN", nearest neighbors, is
#'   made for overlapping groups of highly correlated variables and sweeps the
#'   correlation thresholds of a rho grid of length \code{hc_grid_length}. "AR1" is
#'   made for a first-order autoregressive dependency across the columns. "EQUI" is
#'   made for variables that all share one correlation. "PRIOR_GROUPS" takes the groups
#'   of \code{prior_groups} and is refused without them. A selector sets it itself when
#'   \code{prior_groups} are supplied, so the name is seldom written.
#' @param corr_coef Correlation coefficient for AR1/EQUI. -2.0 triggers auto-estimation
#'   (default: -2.0). The estimate is the magnitude of the mean lag-1 Yule-Walker
#'   autocorrelation of the rows for AR1 and the mean pairwise correlation of the variables
#'   for EQUI. The 1.x versions fitted an AR(1) model per row with
#'   \code{arima(..., method = "ML")} for AR1. The two estimators agree asymptotically and
#'   can differ slightly on short rows, so supply \code{corr_coef} to reproduce a result of
#'   those versions. Both methods use the magnitude of a supplied coefficient. Any other
#'   value outside \code{[-1, 1]} gives a warning and is replaced by the estimate.
#' @param rho_thresh_da Correlation threshold of the AR1 and EQUI methods (default: 0.02).
#'   AR1: the window around a variable reaches
#'   \code{ceiling(log(rho_thresh_da) / log(abs(corr_coef)))} columns to each side, up to the
#'   first lag whose correlation \code{abs(corr_coef)^lag} has fallen to the threshold,
#'   range \code{[0, 1)}. EQUI: the correction is skipped when \code{abs(corr_coef)} does
#'   not exceed the threshold, range \code{[0, 1]}.
#' @param hc_linkage Hierarchical clustering linkage: "SINGLE", "COMPLETE", "AVERAGE",
#'   "WPGMA", in any case (default: "SINGLE"). Used by BT and by prior groups. For these two the
#'   selector rejects "WARD", because its update is valid for squared Euclidean distances only and
#'   the correlation distance \code{1 - abs(cor)} is not Euclidean. It rejects "MEDIAN" and
#'   "CENTROID" as well, because they are not reducible.
#' @param hc_grid_length Number of correlation thresholds on the calibration grid of BT,
#'   NN and prior groups, between 1 and \code{p}. \code{0} (default) takes \code{min(20, p)}. The
#'   full grid of BT and of prior groups has \code{p} thresholds, so the selector refuses a longer
#'   one for these three methods.
#' @param prior_groups Optional prior grouping constraints: a list of integer
#'   vectors, each of length \code{p}, giving non-negative group labels per
#'   variable, where gaps are allowed. The argument of the same name of
#'   \code{\link{trex_gvs_control}()} and \code{\link{trex_tikhonov_control}()}
#'   has another form, one vector of group numbers 1 to M without gaps. When
#'   supplied (non-\code{NULL}, non-empty), the prior-groups
#'   dependency-aware path is used and \code{da_method} is ignored: the finest
#'   common refinement of all supplied levels acts as a hard merge constraint,
#'   hierarchical clustering (\code{hc_linkage}, correlation distance) runs
#'   within each constraint group, and the calibration rho grid (length
#'   \code{hc_grid_length}) is built from the pooled within-group dendrogram
#'   heights plus the conservative rho = 1 singleton anchor. The deflation
#'   therefore acts on tight data-driven neighborhoods inside the known
#'   groups, never on the raw groups themselves. (default: \code{NULL}).
#' @param bt_selection_mode Deprecated. Which cells of the calibration grid may win the
#'   selection of the methods BT, NN and prior groups. \code{"FeasibleOnly"} (default)
#'   admits only cells whose FDP estimate holds the target. This is the rule of
#'   Algorithm 1 of the dependency-aware T-Rex selector. \code{"RFaithful"} is
#'   deprecated and raises a warning in \code{\link{trex_da_selector}()}. It admits every
#'   cell with the largest selection count, also one whose FDP estimate exceeds the
#'   target, as the 1.x versions of the package do. It is not the rule of Algorithm 1,
#'   and the theory of the paper does not cover it. It raises the realized FDR and
#'   lowers the power, most with NN at low correlation, where it exceeds the target.
#'   Ignored by AR1 and EQUI.
#'
#' @param ... Takes the old names \code{cor_coef} and \code{rho_thr_DA} of the arguments \code{corr_coef} and
#'   \code{rho_thresh_da} for one release. The old names are deprecated
#'   and warn.
#'
#' @inheritParams trex_control
#'
#' @return A named list for \code{\link{trex_da_selector}()}.
#'
#' @examples
#' trex_da_control()
#' trex_da_control(da_method = "BT", hc_linkage = "average")
#' # Prior-groups path (constraints over p = 4 variables):
#' trex_da_control(prior_groups = list(c(1, 1, 2, 2)))
#'
#' @family T-Rex selectors and controls
#' @export
trex_da_control <- function(tFDR = 0.1,
                            da_method = "BT",
                            corr_coef = -2.0,
                            rho_thresh_da = 0.02,
                            hc_linkage = "SINGLE",
                            hc_grid_length = 0,
                            prior_groups = NULL,
                            bt_selection_mode = "FeasibleOnly",
                            solver_type = "TLARS",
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
                            lambda2 = 0.1,
                            rho_afs = 0.3,
                            ncgmp_variant = 0,
                            exch_tie_alpha = -1,
                            exch_tie_floor = 0.5,
                            tenet_aug_use_lars = FALSE,
                            dummy_distribution = trex_dummy_distribution(),
                            scaling_mode = "L2",
                            precentered = FALSE,
                            seed = -1,
                            verbose = TRUE) {
  .owns_texts("trex_da_control")
  .check_run_fields(tFDR, seed, verbose)
  # the glue would read TRUE as 1 at a number
  .no_flags_at_numbers()
  bt_selection_mode <- match.arg(bt_selection_mode, c("FeasibleOnly", "RFaithful"))
  da_method <- .match_enum(da_method, c("BT", "AR1", "EQUI", "NN", "PRIOR_GROUPS"), "da_method")
  hc_linkage <- .match_linkage(hc_linkage)
  own <- list(
    da_method         = da_method,
    corr_coef         = corr_coef,
    rho_thresh_da     = rho_thresh_da,
    hc_linkage        = hc_linkage,
    hc_grid_length    = hc_grid_length,
    prior_groups      = prior_groups,
    bt_selection_mode = bt_selection_mode
  )
  base <- trex_control(solver_type = solver_type, K = K, tloop_stagnation_stop = tloop_stagnation_stop,
                       tloop_max_stagnant_steps = tloop_max_stagnant_steps,
                       parallel_rnd_experiments = parallel_rnd_experiments, use_memory_mapping = use_memory_mapping,
                       max_outer_threads = max_outer_threads, max_inner_threads = max_inner_threads,
                       max_dummy_multiplier = max_dummy_multiplier, use_max_T_stop = use_max_T_stop,
                       opt_thresh = opt_thresh, lloop_strategy = lloop_strategy, tol = tol, lambda2 = lambda2,
                       rho_afs = rho_afs, ncgmp_variant = ncgmp_variant, exch_tie_alpha = exch_tie_alpha,
                       exch_tie_floor = exch_tie_floor, tenet_aug_use_lars = tenet_aug_use_lars,
                       dummy_distribution = dummy_distribution, scaling_mode = scaling_mode,
                       precentered = precentered, tFDR = tFDR, seed = seed,
                       verbose = verbose)
  c(own, base)
}


#' @name trex_gvs_control
#'
#' @title T-Rex+GVS Control Parameters
#'
#' @description Build a control list for the grouped variable selection of
#'   \code{\link{trex_gvs_selector}()}. Two base settings follow a rule of the
#'   selector. \code{solver_type} names the solver of both tracks: "TENET"
#'   (default) or "TENET_AUG" for \code{gvs_type = "EN"}, "TIENET" (default) or
#'   "TIENET_AUG" for \code{gvs_type = "IEN"}, and the selector refuses a solver
#'   that does not fit the track. The L-loop strategies "PERMUTATION" and
#'   "PERMUTATION_SEEDED" of \code{lloop_strategy} are refused, because a row
#'   permutation destroys the covariance of the dummies within a cluster.
#'
#' @param gvs_type Penalty of the grouped selection: "EN" (elastic net) or "IEN" (informed
#'   elastic net) (default: "EN").
#' @param corr_max Correlation threshold of the automatic clustering, between 0 and 1
#'   (default: 0.5). The
#'   dendrogram is cut at the height \code{1 - corr_max}. With "single" linkage (default)
#'   no two variables of different clusters correlate above \code{corr_max}. With
#'   "complete" linkage every two variables of one cluster correlate at least at
#'   \code{corr_max}, and variables of different clusters can exceed it.
#' @param hc_linkage Hierarchical clustering linkage: "SINGLE", "COMPLETE", "AVERAGE",
#'   "WPGMA", in any case (default: "SINGLE"). Used when no \code{prior_groups} are supplied.
#'   The selector rejects "WARD", because its update is valid for squared Euclidean distances only
#'   and the correlation distance \code{1 - abs(cor)} is not Euclidean. It rejects "MEDIAN" and
#'   "CENTROID" as well, because they are not reducible.
#' @param lambda2 L2 penalty weight for group structure.
#'   A negative value (default \code{-1}) triggers automatic determination via
#'   the method selected by \code{lambda2_method}; \code{0} is the degenerate
#'   pure T-LASSO case (no ridge) and gives a warning, because 0 is no request for the
#'   automatic choice; a positive value is used as-is. The value must be
#'   finite. A supplied value
#'   refers to the scale of the standardized columns. Under
#'   \code{scaling_mode = "ZSCORE"} the columns have the squared norm \code{n - 1}, so the
#'   same shrinkage needs the value times \code{n - 1}.
#' @param lambda2_method Auto-determination strategy for \code{lambda2} when
#'   \code{lambda2 < 0}. \code{NULL} (default) resolves by track:
#'   \code{"CV_1SE_CCD"} for \code{gvs_type = "EN"} and
#'   \code{"CV_1SE_IEN_CCD"} for \code{gvs_type = "IEN"} (the IEN-geometry
#'   tuner consumes the group structure; the 1SE rule is preferred because
#'   the MIN rule tends to pin to the grid floor). The C++ core applies the
#'   same rule at construction on every surface, so an explicit
#'   \code{"CV_1SE_CCD"} on the IEN track also runs the IEN tuner. Explicit choices:
#'   EN-shaped ridge CV \code{"CV_1SE_CCD"}, \code{"CV_MIN_CCD"},
#'   \code{"CV_1SE_SVD"}, \code{"CV_MIN_SVD"} (allowed on both tracks);
#'   IEN-geometry \code{"CV_1SE_IEN_CCD"}, \code{"CV_MIN_IEN_CCD"},
#'   \code{"CV_1SE_TIK_SVD"}, \code{"CV_MIN_TIK_SVD"} (require
#'   \code{gvs_type = "IEN"} — they consume the group structure).
#' @param tenet_aug_use_lars Logical. For the augmented solvers, \code{solver_type =
#'   "TENET_AUG"} or \code{"TIENET_AUG"}: run
#'   the augmented system with a pure-LARS inner path that never drops variables
#'   (\code{TRUE}) instead of the default LASSO inner path that can
#'   (\code{FALSE}, default). This is the LARS-vs-LASSO distinction. Ignored for
#'   \code{"TENET"} and \code{"TIENET"}.
#' @param prior_groups Integer vector of manually specified group assignments, one entry per
#'   variable, numbered 1 to M without gaps (default: NULL). The argument of the same name of
#'   \code{\link{trex_da_control}()} has another form, a list of label vectors.
#' @param group_labels Optional character vector with a name per group of \code{prior_groups}, in
#'   the order of the group numbers. Its length must equal the number of groups. The names
#'   are returned in the field \code{group_labels} of the selector (default: NULL).
#' @param cv_n_folds Number of folds for the k-fold cross-validation used by the
#'   CV \code{lambda2_method} paths, 2 to n (default: 10, matching \code{cv.glmnet}).
#'   Ignored when \code{lambda2 >= 0}. When a rule will choose \code{lambda2}, the selector
#'   checks the folds and the grid sizes of the rule at construction.
#' @param cv_n_lambda Number of points on the \code{lambda2} grid of the rules
#'   \code{"CV_1SE_SVD"}, \code{"CV_MIN_SVD"}, \code{"CV_1SE_CCD"}, \code{"CV_MIN_CCD"},
#'   \code{"CV_1SE_TIK_SVD"} and \code{"CV_MIN_TIK_SVD"} (default: 100, as in \code{cv.glmnet}, and 1000 in
#'   \code{trex_spca_control()}). The rules \code{"CV_1SE_IEN_CCD"} and \code{"CV_MIN_IEN_CCD"} use
#'   \code{cv_n_lambda2}.
#'   Ignored when \code{lambda2 >= 0}.
#' @param cv_n_lambda1 IEN-geometry coordinate-descent tuners
#'   (\code{"CV_1SE_IEN_CCD"}, \code{"CV_MIN_IEN_CCD"}) only: points on the
#'   profiled lambda_1 path per lambda2 value (default: 40, the shortest
#'   path that still reproduces the 100-point picks; the cost is U-shaped
#'   in this number). Ignored by the other rules and when
#'   \code{lambda2 >= 0}.
#' @param cv_n_lambda2 IEN-geometry coordinate-descent tuners only: points
#'   on the lambda2 grid (default: 100). Ignored by the other rules and
#'   when \code{lambda2 >= 0}.
#' @param cv_dfmax_ratio IEN-geometry coordinate-descent tuners only: support
#'   cap as a fraction of the smallest fold's training size; each lambda_1
#'   path stops once more than \code{floor(cv_dfmax_ratio * n_train)}
#'   coefficients are nonzero (default: 0.8). A value \code{<= 0} disables
#'   the cap. Larger values allow larger supports at a higher tuner cost.
#'   Must be finite. Ignored by the other rules and when
#'   \code{lambda2 >= 0}.
#' @param cv_seed Seed for the deterministic fold-permutation RNG used by the CV
#'   \code{lambda2_method} paths. \code{-1} (default) derives it from the T-Rex
#'   \code{seed} (deterministic when \code{seed >= 0}, hardware entropy when
#'   \code{seed < 0}); a value \code{>= 0} overrides \code{seed} for CV folds
#'   only, giving per-trial fold reproducibility.
#'
#' @param ... Takes the old names \code{lambda_2}, \code{en_solver} and \code{groups} of the arguments
#'   \code{lambda2}, \code{solver_type} and \code{prior_groups} for one release. The old names are deprecated
#'   and warn.
#'
#' @param solver_type Solver of the random experiments. For \code{gvs_type = "EN"} "TENET", the elastic
#'   net on the Gram matrix, or "TENET_AUG", the elastic net as a LASSO on row-augmented data. For
#'   \code{gvs_type = "IEN"} "TIENET" (native pathwise) or "TIENET_AUG" (row-augmented). The two
#'   solvers of a track solve the same problem and select the same variables. \code{NULL} (default)
#'   takes "TENET" for "EN" and "TIENET" for "IEN", and "TENET" stands for "TIENET" on the IEN track,
#'   as the default of the C++ library and the Python package does. The selector refuses any other
#'   solver.
#' @inheritParams trex_control
#'
#' @return A named list for \code{\link{trex_gvs_selector}()}.
#'
#' @examples
#' trex_gvs_control()
#' trex_gvs_control(gvs_type = "IEN", corr_max = 0.3)
#'
#' @family T-Rex selectors and controls
#' @export
trex_gvs_control <- function(tFDR = 0.1,
                             gvs_type = "EN",
                             corr_max = 0.5,
                             hc_linkage = "SINGLE",
                             lambda2 = -1.0,
                             lambda2_method = NULL,
                             tenet_aug_use_lars = FALSE,
                             prior_groups = NULL,
                             cv_n_folds = 10,
                             cv_n_lambda = 100,
                             cv_n_lambda1 = 40,
                             cv_n_lambda2 = 100,
                             cv_dfmax_ratio = 0.8,
                             cv_seed = -1,
                             group_labels = NULL,
                             solver_type = NULL,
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
                             verbose = TRUE) {
  .owns_texts("trex_gvs_control")
  .check_run_fields(tFDR, seed, verbose)
  # the glue would read TRUE as 1 at a number
  .no_flags_at_numbers()
  # NULL resolves by track: the EN-shaped ridge CV for EN, the IEN-geometry
  # tuner (group-consuming, no p/2 conversion) for IEN. 1SE in both cases —
  # the MIN rule tends to pin to the grid floor.
  gvs_type <- .match_enum(gvs_type, c("EN", "IEN"), "gvs_type")
  if (is.null(lambda2_method)) {
    lambda2_method <- if (gvs_type == "IEN") "CV_1SE_IEN_CCD" else "CV_1SE_CCD"
  }
  lambda2_method <- .match_enum(lambda2_method,
                                c("CV_1SE_CCD", "CV_MIN_CCD",
                                  "CV_1SE_SVD", "CV_MIN_SVD",
                                  "CV_1SE_IEN_CCD", "CV_MIN_IEN_CCD",
                                  "CV_1SE_TIK_SVD", "CV_MIN_TIK_SVD"), "lambda2_method")
  ien_methods <- c("CV_1SE_IEN_CCD", "CV_MIN_IEN_CCD",
                   "CV_1SE_TIK_SVD", "CV_MIN_TIK_SVD")
  if (gvs_type == "EN" && lambda2_method %in% ien_methods) {
    .stop_text("lambda2_method must be \"CV_1SE_CCD\", \"CV_MIN_CCD\", \"CV_1SE_SVD\" or \"CV_MIN_SVD\" for ",
               "gvs_type = \"EN\". The rules \"CV_*_IEN_CCD\" and \"CV_*_TIK_SVD\" read the group structure ",
               "and need gvs_type = \"IEN\". Got: \"", lambda2_method, "\"")
  }
  # NULL resolves by track, and "TENET" stands for "TIENET" on the IEN track, as in C++ and Python
  on_ien_track <- gvs_type == "IEN" && is.character(solver_type) && length(solver_type) == 1L &&
    identical(toupper(solver_type), "TENET")
  if (is.null(solver_type) || on_ien_track) {
    solver_type <- if (gvs_type == "IEN") "TIENET" else "TENET"
  }
  hc_linkage <- .match_linkage(hc_linkage)
  if (!is.null(prior_groups)) {
    .check_group_numbers(prior_groups, "prior_groups")
  }
  dfmax_ok <- is.numeric(cv_dfmax_ratio) && length(cv_dfmax_ratio) == 1 &&
    is.finite(cv_dfmax_ratio)
  if (!dfmax_ok) {
    .stop_text("cv_dfmax_ratio must be a single finite number. A value <= 0 switches the support cap ",
               "off. Got: ", .shown(cv_dfmax_ratio))
  }
  own <- list(
    gvs_type           = gvs_type,
    corr_max           = corr_max,
    hc_linkage         = hc_linkage,
    lambda2            = lambda2,
    lambda2_method     = lambda2_method,
    tenet_aug_use_lars = as.logical(tenet_aug_use_lars),
    prior_groups       = prior_groups,
    group_labels       = if (is.null(group_labels)) NULL else as.character(group_labels),
    cv_n_folds         = .whole_number(cv_n_folds, "cv_n_folds"),
    cv_n_lambda        = .whole_number(cv_n_lambda, "cv_n_lambda"),
    cv_n_lambda1       = .whole_number(cv_n_lambda1, "cv_n_lambda1"),
    cv_n_lambda2       = .whole_number(cv_n_lambda2, "cv_n_lambda2"),
    cv_dfmax_ratio     = as.numeric(cv_dfmax_ratio),
    cv_seed            = .whole_number(cv_seed, "cv_seed")
  )
  base <- trex_control(solver_type = solver_type, K = K, tloop_stagnation_stop = tloop_stagnation_stop,
                       tloop_max_stagnant_steps = tloop_max_stagnant_steps,
                       parallel_rnd_experiments = parallel_rnd_experiments, use_memory_mapping = use_memory_mapping,
                       max_outer_threads = max_outer_threads, max_inner_threads = max_inner_threads,
                       max_dummy_multiplier = max_dummy_multiplier, use_max_T_stop = use_max_T_stop,
                       opt_thresh = opt_thresh, lloop_strategy = lloop_strategy, tol = tol, rho_afs = rho_afs,
                       ncgmp_variant = ncgmp_variant, exch_tie_alpha = exch_tie_alpha, exch_tie_floor = exch_tie_floor,
                       dummy_distribution = dummy_distribution, scaling_mode = scaling_mode,
                       precentered = precentered, tFDR = tFDR, seed = seed,
                       verbose = verbose)
  c(own, .base_part(base, c("lambda2", "tenet_aug_use_lars")))
}


#' @name trex_screening_control
#'
#' @title T-Rex+Screening Control Parameters
#'
#' @description Build a control list for \code{\link{trex_screening_selector}()}. The biobank screening
#'   takes its own control, \code{\link{trex_biobank_screening_control}()}, which holds the same settings.
#'   Three base settings follow a rule of the selector: \code{tFDR} has no effect, because the screening
#'   estimates the FDR, \code{max_dummy_multiplier} is pinned to 1, because the screening runs with one
#'   dummy per variable, and the L-loop strategies "HCONCAT" and "SKIPL" of \code{lloop_strategy} are
#'   refused.
#'   \code{trex_screen_control()} is the old name of this function. It is deprecated, warns and calls
#'   \code{trex_screening_control()}.
#'
#' @param tFDR No effect here (default: 0.1): T-Rex+Screening estimates the FDR and does not aim at a
#'   target. The biobank screening takes it as the target of its fallback T-Rex selector.
#' @param use_bootstrap_ci Whether the confidence-based screening (bootstrap) makes the
#'   selection (default: FALSE). The FDR estimate stays one over the number of selected
#'   variables. With a dependency-aware variant it mostly selects nothing: the filter lowers
#'   the ordinary count that the confidence level has to reach, and in simulations no level
#'   reached it in 90 % to 100 % of the runs.
#' @param R_boot Number of bootstrap resamples, at least 2 (default: 1000).
#' @param ci_grid_step Step of the grid over the confidence level, in \code{(0, 1]}
#'   (default: 0.001).
#' @param screening_method Variant of the screening (default: "TREX"). "TREX" screens without a
#'   dependency-aware filter. The other variants apply a dependency-aware filter to the
#'   relative occurrences. "TREX_DA_AR1", for a first-order autoregressive dependency,
#'   compares a variable with the neighbors inside the AR(1) window. "TREX_DA_EQUI", for
#'   equi-correlated variables, compares a variable with all other variables.
#'   "TREX_DA_BLOCK_EQUI", for block equi-correlated variables, makes the same comparison
#'   inside contiguous blocks. "TREX_DA_NN" compares a variable with the neighbors inside the
#'   AR(1) window whose sample correlation reaches \code{rho_thresh_da}, and a variable without
#'   such a neighbor keeps its relative occurrence. With a threshold at or above the
#'   correlation of the data no neighbor is left, and the variant selects as "TREX".
#' @param corr_coef Correlation coefficient of the dependency-aware variants. -2.0 triggers
#'   auto-estimation (default: -2.0). The variants use the magnitude of a supplied coefficient.
#'   Any other value outside \code{[-1, 1]} gives a warning and is replaced by the estimate.
#' @param rho_thresh_da Correlation threshold of the dependency-aware variants (default: 0.02).
#'   "TREX_DA_AR1": the window around a variable reaches
#'   \code{ceiling(log(rho_thresh_da) / log(abs(corr_coef)))} columns to each side, up to the
#'   first lag whose correlation \code{abs(corr_coef)^lag} has fallen to the threshold, range
#'   \code{[0, 1)}. "TREX_DA_NN": the same window, of which the variables stay whose sample
#'   correlation with the variable reaches the threshold, range \code{[0, 1)}. A threshold at
#'   or above the correlation of the data leaves no neighbor, the variant then selects as
#'   "TREX" and the filter protects no longer, so the threshold stays below the correlation
#'   that the filter is meant to guard against. At the default the variant selected as
#'   "TREX_DA_AR1" in simulations.
#'   "TREX_DA_EQUI" and "TREX_DA_BLOCK_EQUI": the filter is skipped when
#'   \code{abs(corr_coef)} does not exceed the threshold, range \code{[0, 1]}.
#' @param n_blocks Number of blocks of "TREX_DA_BLOCK_EQUI", between 1 and the number of
#'   variables (default: 5).
#'
#' @param ... Takes the old names \code{cor_coef}, \code{rho_thr_DA}, \code{trex_method} and \code{use_bootstrap_CI}
#'   of the arguments \code{corr_coef}, \code{rho_thresh_da}, \code{screening_method} and
#'   \code{use_bootstrap_ci} for one release. The old names are deprecated
#'   and warn.
#'
#' @param max_dummy_multiplier Not used: the screening runs with one dummy per variable.
#' @inheritParams trex_control
#'
#' @return A named list for \code{\link{trex_screening_selector}()}.
#'
#' @examples
#' trex_screening_control()
#' trex_screening_control(use_bootstrap_ci = TRUE, R_boot = 500)
#'
#' @family T-Rex selectors and controls
#' @aliases trex_screen_control
#' @export trex_screening_control trex_screen_control
trex_screening_control <- function(tFDR = 0.1,
                                   use_bootstrap_ci = FALSE,
                                   R_boot = 1000,
                                   ci_grid_step = 0.001,
                                   screening_method = "TREX",
                                   corr_coef = -2.0,
                                   rho_thresh_da = 0.02,
                                   n_blocks = 5,
                                   solver_type = "TLARS",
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
                                   lambda2 = 0.1,
                                   rho_afs = 0.3,
                                   ncgmp_variant = 0,
                                   exch_tie_alpha = -1,
                                   exch_tie_floor = 0.5,
                                   tenet_aug_use_lars = FALSE,
                                   dummy_distribution = trex_dummy_distribution(),
                                   scaling_mode = "L2",
                                   precentered = FALSE,
                                   seed = -1,
                                   verbose = TRUE) {
  .owns_texts("trex_screening_control")
  .check_run_fields(tFDR, seed, verbose)
  # the glue would read TRUE as 1 at a number
  .no_flags_at_numbers()
  screening_method <- .match_enum(screening_method,
                                  c("TREX", "TREX_DA_AR1", "TREX_DA_EQUI", "TREX_DA_BLOCK_EQUI", "TREX_DA_NN"),
                                  "screening_method")
  own <- list(
    use_bootstrap_ci = use_bootstrap_ci,
    R_boot           = R_boot,
    ci_grid_step     = ci_grid_step,
    screening_method = screening_method,
    corr_coef        = corr_coef,
    rho_thresh_da    = rho_thresh_da,
    n_blocks         = n_blocks
  )
  base <- trex_control(solver_type = solver_type, K = K, tloop_stagnation_stop = tloop_stagnation_stop,
                       tloop_max_stagnant_steps = tloop_max_stagnant_steps,
                       parallel_rnd_experiments = parallel_rnd_experiments, use_memory_mapping = use_memory_mapping,
                       max_outer_threads = max_outer_threads, max_inner_threads = max_inner_threads,
                       max_dummy_multiplier = max_dummy_multiplier, use_max_T_stop = use_max_T_stop,
                       opt_thresh = opt_thresh, lloop_strategy = lloop_strategy, tol = tol, lambda2 = lambda2,
                       rho_afs = rho_afs, ncgmp_variant = ncgmp_variant, exch_tie_alpha = exch_tie_alpha,
                       exch_tie_floor = exch_tie_floor, tenet_aug_use_lars = tenet_aug_use_lars,
                       dummy_distribution = dummy_distribution, scaling_mode = scaling_mode,
                       precentered = precentered, tFDR = tFDR, seed = seed,
                       verbose = verbose)
  c(own, base)
}


#' @name trex_biobank_screening_control
#'
#' @title T-Rex Biobank Screening Control Parameters
#'
#' @description Build a control list for \code{\link{trex_biobank_screening_selector}()}: the accepted
#'   range of the FDR estimate of the screening, the settings of the screening and the base settings.
#'   The L-loop strategies "HCONCAT" and "SKIPL" of \code{lloop_strategy} are refused, as by
#'   \code{\link{trex_screening_selector}()}.
#'   \code{trex_biobank_control()} is the old name of this function, with its arguments of 2.0.3
#'   (\code{lower_bound_FDR}, \code{upper_bound_FDR}, \code{target_FDR_trex}) in their order. It is
#'   deprecated, warns and calls \code{trex_biobank_screening_control()}.
#'
#' @param tFDR Target FDR level of the fallback T-Rex selector in \code{[0, 1]} (default: 0.1). The
#'   screening runs estimate the FDR and do not use it.
#' @param verbose Whether to print progress (default: FALSE), one line at a time to the console, so
#'   \code{capture.output()} and \code{sink()} take the lines in their order.
#' @param lower_bound_FDR Lower bound of the accepted range of the FDR estimate of the
#'   screening (default: 0.05). An estimate below it suggests too little power.
#' @param upper_bound_FDR Upper bound of the accepted range of the FDR estimate of the
#'   screening (default: 0.15). An estimate above it suggests too many false discoveries. The
#'   selector refuses bounds outside \code{0 <= lower_bound_FDR <= upper_bound_FDR <= 1}.
#'
#' @param use_bootstrap_ci Has no effect: the biobank screening computes the ordinary and the
#'   bootstrap variant for every phenotype.
#' @param max_dummy_multiplier Cap of the dummy multiplier of the fallback T-Rex selector: its
#'   L-loop adds dummies up to this many times the number of variables (default: 10). The
#'   screening runs use one dummy per variable.
#'
#' @param ... Takes the old name \code{target_FDR_trex} of the argument \code{tFDR} for one release.
#'   The old name is deprecated and warns.
#' @inheritParams trex_screening_control
#' @inheritParams trex_control
#'
#' @return A named list for \code{\link{trex_biobank_screening_selector}()}.
#'
#' @examples
#' trex_biobank_screening_control()
#' trex_biobank_screening_control(lower_bound_FDR = 0.02, upper_bound_FDR = 0.10)
#'
#' @family T-Rex selectors and controls
#' @aliases trex_biobank_control
#' @export trex_biobank_screening_control trex_biobank_control
trex_biobank_screening_control <- function(tFDR = 0.1,
                                           lower_bound_FDR = 0.05,
                                           upper_bound_FDR = 0.15,
                                           use_bootstrap_ci = FALSE,
                                           R_boot = 1000,
                                           ci_grid_step = 0.001,
                                           screening_method = "TREX",
                                           corr_coef = -2.0,
                                           rho_thresh_da = 0.02,
                                           n_blocks = 5,
                                           solver_type = "TLARS",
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
                                           lambda2 = 0.1,
                                           rho_afs = 0.3,
                                           ncgmp_variant = 0,
                                           exch_tie_alpha = -1,
                                           exch_tie_floor = 0.5,
                                           tenet_aug_use_lars = FALSE,
                                           dummy_distribution = trex_dummy_distribution(),
                                           scaling_mode = "L2",
                                           precentered = FALSE,
                                           seed = -1,
                                           verbose = FALSE) {
  .owns_texts("trex_biobank_screening_control")
  .check_run_fields(tFDR, seed, verbose)
  # the glue would read TRUE as 1 at a number
  .no_flags_at_numbers()
  c(list(lower_bound_FDR = lower_bound_FDR, upper_bound_FDR = upper_bound_FDR),
    trex_screening_control(use_bootstrap_ci = use_bootstrap_ci, R_boot = R_boot, ci_grid_step = ci_grid_step,
                           screening_method = screening_method, corr_coef = corr_coef, rho_thresh_da = rho_thresh_da,
                           n_blocks = n_blocks, solver_type = solver_type, K = K,
                           tloop_stagnation_stop = tloop_stagnation_stop,
                           tloop_max_stagnant_steps = tloop_max_stagnant_steps,
                           parallel_rnd_experiments = parallel_rnd_experiments, use_memory_mapping = use_memory_mapping,
                           max_outer_threads = max_outer_threads, max_inner_threads = max_inner_threads,
                           max_dummy_multiplier = max_dummy_multiplier, use_max_T_stop = use_max_T_stop,
                           opt_thresh = opt_thresh, lloop_strategy = lloop_strategy, tol = tol, lambda2 = lambda2,
                           rho_afs = rho_afs, ncgmp_variant = ncgmp_variant, exch_tie_alpha = exch_tie_alpha,
                           exch_tie_floor = exch_tie_floor, tenet_aug_use_lars = tenet_aug_use_lars,
                           dummy_distribution = dummy_distribution, scaling_mode = scaling_mode,
                           precentered = precentered, tFDR = tFDR, seed = seed,
                           verbose = verbose))
}


#' @name trex_dummy_distribution
#'
#' @title T-Rex Dummy Variable Distribution
#'
#' @description Build a distribution specification for the dummy variables
#'   injected by the T-Rex Selector. Pass the result to the
#'   \code{dummy_distribution} argument of \code{\link{trex_control}}.
#'
#' @param type Character string naming the distribution, in any case. One of:
#'   \code{"NORMAL"}, \code{"UNIFORM"}, \code{"RADEMACHER"},
#'   \code{"STUDENT_T"}, \code{"LAPLACE"}, \code{"GUMBEL"},
#'   \code{"TRIANGLE"}, \code{"UNIFORM_SPHERE"},
#'   \code{"MAMMEN"}, \code{"CONSTRAINED_SPARSE_RADEMACHER"}, \code{"LOGISTIC"}.
#'   Defaults to \code{"NORMAL"}. The names \code{"StudentT"}, \code{"UniformSphere"} and
#'   \code{"ConstrainedSparseRademacher"} of the versions before are deprecated.
#' @param a  Half-range of \code{"UNIFORM"}, which draws from U(-a, a) (default:
#'   sqrt(3), unit variance), or lower bound of \code{"TRIANGLE"} (default:
#'   -sqrt(6)).
#' @param df  Degrees of freedom of \code{"STUDENT_T"} (default: 5).
#' @param location  Location parameter of \code{"LAPLACE"}, \code{"GUMBEL"}
#'   and \code{"LOGISTIC"} (default: 0).
#' @param scale  Scale parameter of \code{"LAPLACE"} (default: 1/sqrt(2)),
#'   \code{"GUMBEL"} (default: 1) and \code{"LOGISTIC"} (default: sqrt(3)/pi).
#' @param b  Mode of \code{"TRIANGLE"} (default: 0).
#' @param c  Upper bound of \code{"TRIANGLE"} (default: sqrt(6)).
#' @param dim  Dimension of the sphere of \code{"UNIFORM_SPHERE"} (default: 3).
#' @param s  Sparsity parameter of \code{"CONSTRAINED_SPARSE_RADEMACHER"} in
#'   (0, 1] (default: 0.1). An entry is +1 or -1 with probability s/2 each and
#'   0 otherwise, and s = 1 gives the Rademacher distribution.
#' @param p1,p2  Probabilities of the two points of \code{"MAMMEN"},
#'   -(sqrt(5) - 1)/2 and (sqrt(5) + 1)/2 (defaults: (sqrt(5) + 1)/(2 sqrt(5))
#'   and (sqrt(5) - 1)/(2 sqrt(5))).
#'
#' @return A named list describing the dummy distribution, for use in
#'   \code{\link{trex_control}}.
#'
#' @references
#' J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
#'   high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
#'   Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
#'
#' E. Mammen, "Bootstrap and wild bootstrap for high dimensional linear models," Ann. Statist., vol. 21,
#'   no. 1, pp. 255–285, 1993, doi: 10.1214/aos/1176349025.
#'
#' @examples
#' # Standard Normal (default)
#' trex_dummy_distribution()
#'
#' # Student-t with 3 degrees of freedom
#' trex_dummy_distribution("STUDENT_T", df = 3)
#'
#' @family T-Rex selectors and controls
#' @export
trex_dummy_distribution <- function(type     = "NORMAL",
                                    a        = NULL,
                                    df       = NULL,
                                    location = NULL,
                                    scale    = NULL,
                                    b        = NULL,
                                    c        = NULL,
                                    dim      = NULL,
                                    s        = NULL,
                                    p1       = NULL,
                                    p2       = NULL) {
  .owns_texts("trex_dummy_distribution")
  type <- .match_enum(type,
                      c("NORMAL", "UNIFORM", "RADEMACHER", "STUDENT_T", "LAPLACE", "GUMBEL", "TRIANGLE",
                        "UNIFORM_SPHERE", "MAMMEN", "CONSTRAINED_SPARSE_RADEMACHER", "LOGISTIC"),
                      "type", .OLD_VALUES$trex_dummy_distribution$type)
  # A parameter that the type does not read would be dropped without a word, so it stops here
  reads <- .DUMMY_DISTRIBUTION_PARAMETERS[[type]]
  given <- list(a = a, df = df, location = location, scale = scale, b = b, c = c, dim = dim, s = s, p1 = p1, p2 = p2)
  given <- given[!vapply(given, is.null, logical(1))]
  unread <- setdiff(names(given), reads)
  if (length(unread) > 0L) {
    .stop_text("type = \"", type, "\" does not read ", paste(unread, collapse = ", "), ". ",
               if (length(reads) > 0L) paste0("It reads ", paste(reads, collapse = ", "), ".")
               else "It reads no parameter.")
  }
  if (!is.null(given$dim)) {
    given$dim <- .whole_number(given$dim, "dim")
  }
  c(list(type = type), given)
}

# The parameters that each dummy distribution reads, as the factories of the C++ library take them
.DUMMY_DISTRIBUTION_PARAMETERS <- list(
  NORMAL = character(), UNIFORM = "a", RADEMACHER = character(), STUDENT_T = "df",
  LAPLACE = c("location", "scale"), GUMBEL = c("location", "scale"), TRIANGLE = c("a", "b", "c"),
  UNIFORM_SPHERE = "dim", MAMMEN = c("p1", "p2"), CONSTRAINED_SPARSE_RADEMACHER = "s",
  LOGISTIC = c("location", "scale")
)


#' @name trex_tikhonov_control
#'
#' @title T-Rex+Tikhonov Control Parameters
#'
#' @description Build the control list of \code{\link{trex_tikhonov_selector}()}, the
#'   T-Rex selector with a general Tikhonov penalty (T-Rex+Tikhonov). The list
#'   carries the penalty, the rule that chooses its weight \code{lambda2}, and
#'   how the dummies are drawn. The help of the class
#'   \code{\link{TRexTikhonovSelector}} describes the method. Two base settings
#'   follow a rule of the selector: \code{solver_type} has to be "TIKNET", and the
#'   L-loop strategies "PERMUTATION" and "PERMUTATION_SEEDED" of
#'   \code{lloop_strategy} are refused while \code{cluster_dummies} is on.
#'
#' @param tikhonov_K Penalty matrix K (p x p), symmetric and positive
#'   semi-definite: a base \code{matrix} or a matrix of the package Matrix,
#'   such as a \code{dgCMatrix} or the \code{dsCMatrix} that \code{Matrix()}
#'   gives for a symmetric matrix, which goes to a \code{dgCMatrix}.
#'   \code{\link{trex_gamma_to_K}} builds it from a regularization operator
#'   Gamma. Required for \code{penalty_structure = "SPARSE_GENERAL"}, where the
#'   selector checks its content once at construction (finite entries,
#'   symmetry, positive semi-definiteness). Optional under
#'   \code{"GROUP_CENTERING"}: left out, the selector builds the centering
#'   matrix from \code{prior_groups}. A supplied matrix is compared with that
#'   centering matrix, and another matrix is an error.
#' @param penalty_structure Structural form of the penalty.
#'   \code{"SPARSE_GENERAL"} (default): the supplied \code{tikhonov_K} is the
#'   penalty. \code{"GROUP_CENTERING"}: K is the block-diagonal centering
#'   matrix \code{I - J / p_m} over the groups of \code{prior_groups}, which
#'   this structure requires, so the members of a group share a coefficient
#'   (\code{\link{trex_build_group_centering_K}} returns the matrix). A
#'   partition into single variables is allowed: K is then zero and the path
#'   is the lasso path.
#' @param lambda2 Weight of the penalty. A negative value (default: -1) lets
#'   \code{lambda2_method} choose it, \code{0} is no penalty (the lasso path of
#'   the solver), and a positive value is used as it is. The value must be
#'   finite. A supplied value refers to the scale of the standardized columns.
#'   Under \code{scaling_mode = "ZSCORE"} the columns have the squared norm
#'   \code{n - 1}, so the same shrinkage needs the value times \code{n - 1}.
#'   The rules report their pick on this scale.
#' @param lambda2_method Rule that chooses \code{lambda2} when
#'   \code{lambda2 < 0}. \code{"PILOT_KNEE"} (default), the pilot rule, reads
#'   it off a few random experiments per value of \code{pilot_grid}: the
#'   smallest lambda2 whose pilot selection count is within
#'   \code{pilot_knee_tolerance} of the largest, the knee of the profile. The
#'   field \code{lambda2_pilot} of the selector holds its record. The
#'   cross-validation rules tune on the normalized data before the random
#'   experiments. \code{"CV_1SE_IEN_CCD"} and \code{"CV_MIN_IEN_CCD"} profile
#'   the lambda_1 path out per lambda2 candidate and are well-posed for every
#'   p and n. \code{"CV_1SE_TIK_SVD"} and \code{"CV_MIN_TIK_SVD"} are an
#'   analytic ridge cross-validation (lambda_1 = 0), exact for n > p and
#'   refused when the unpenalized null space interpolates the training folds.
#'   The knee of the full selection profile, one selection per grid value, is
#'   \code{\link{trex_tikhonov_lambda2_power_rule}}.
#' @param cv_n_folds Folds of the cross-validation rules, 2 to n (default: 10).
#' @param cv_n_lambda \code{"CV_1SE_TIK_SVD"} and \code{"CV_MIN_TIK_SVD"}:
#'   points on the lambda2 grid (default: 100).
#' @param cv_n_lambda1 \code{"CV_1SE_IEN_CCD"} and \code{"CV_MIN_IEN_CCD"}:
#'   points on the profiled lambda_1 path per lambda2 value (default: 40).
#' @param cv_n_lambda2 \code{"CV_1SE_IEN_CCD"} and \code{"CV_MIN_IEN_CCD"}:
#'   points on the lambda2 grid (default: 100).
#' @param cv_dfmax_ratio \code{"CV_1SE_IEN_CCD"} and \code{"CV_MIN_IEN_CCD"}:
#'   support cap as a fraction of the smallest fold's training size. Each
#'   lambda_1 path stops once more than
#'   \code{floor(cv_dfmax_ratio * n_train)} coefficients are nonzero (default:
#'   0.8). A value \code{<= 0} disables the cap. Larger values allow larger
#'   supports at a higher cost. Must be finite.
#' @param cv_seed Seed of the fold permutation of the cross-validation rules.
#'   \code{-1} (default) derives it from the seed of the selector, a value
#'   \code{>= 0} replaces it for the folds only.
#' @param pilot_grid Pilot rule: lambda2 candidates, stated for columns of
#'   unit norm, sorted and de-duplicated internally. The default is the grid
#'   of the C++ core, \code{\link{trex_default_lambda2_grid}()}: 0, 1, 3, 10,
#'   30, 100, 300, 1000, 3000. Under \code{scaling_mode = "ZSCORE"} the pilot
#'   runs at these values times \code{n - 1}, as the cross-validation rules
#'   return their pick, so one grid means the same shrinkage under every
#'   scaling mode. The pick is reported on the working scale and can be
#'   supplied as \code{lambda2}. Keep 0 on the grid so that "no penalty" is
#'   an admissible answer: a penalty that misfits the truth loses power as
#'   lambda2 grows, and the rule then switches it off.
#' @param pilot_K Pilot rule: pilot experiments per grid value (default: 10;
#'   at least 2, capped at \code{K} of \code{\link{trex_control}}). The
#'   majority count has the resolution \code{1 / pilot_K}.
#' @param pilot_T Pilot rule: stopping time of the pilot paths (default: 5;
#'   at least 1, capped at \code{min(L_0, ceiling(n / 2))}, as the T-loop caps
#'   its stopping time). The pick reads the count at this stopping time.
#' @param pilot_dummy_multiplier Pilot rule: pilot dummies
#'   \code{L_0 = pilot_dummy_multiplier * p} (default: 1; at most
#'   \code{max_dummy_multiplier} of \code{\link{trex_control}}).
#' @param pilot_knee_tolerance Pilot rule: selections below the largest
#'   pilot count that still count as "on the plateau" (default: 1). \code{0}
#'   reads the largest count, ties toward the smallest lambda2.
#' @param pilot_statistic Pilot rule: the count the pick is read off, per grid
#'   value. \code{"MAJORITY"} (default) is the number of variables ahead of
#'   the last pilot dummy (the \code{pilot_T}-th) in more than half of the
#'   pilot experiments, the count of the T-Rex selector at the voting level
#'   1/2. It is zero under the global null. \code{"CALIBRATED"} is the T-Rex
#'   selection rule applied to the pilot data, the largest selection whose
#'   estimated FDP stays within the target. It is coarser at a small
#'   \code{pilot_K}. \code{"GROUP_MAJORITY"} is the majority count restricted
#'   to the groups of \code{prior_groups} in which at least
#'   \code{pilot_group_fraction} of the members are ahead. A group that enters
#'   as a whole counts with its members, a group that enters as a minority
#'   counts nothing. It needs \code{prior_groups}. The record
#'   \code{lambda2_pilot} holds all three counts.
#' @param pilot_group_fraction \code{"GROUP_MAJORITY"}: the share of a
#'   group's members that must be ahead for the group to count, in (0, 1]
#'   (default: 0.5).
#' @param pilot_shared_dummies Logical (default \code{FALSE}): the pilot
#'   draws its dummies from a seed stream of its own, so the dummies of the
#'   main run do not depend on the pick, and the main run equals a run at the
#'   picked lambda2 with the same seed. \code{TRUE}: the pilot uses the first
#'   dummy block of the main strategy (not with the PERMUTATION strategies).
#' @param cluster_dummies Logical (default \code{TRUE}): draw the dummies per
#'   cluster of correlated variables, as \code{\link{trex_gvs_selector}()} does.
#'   \code{FALSE} gives i.i.d. dummies, for validation runs only: with an
#'   informed K they deform the exchangeability of dummies and null variables
#'   that the FDR calibration relies on.
#' @param prior_groups Groups of the variables: an integer vector with the
#'   group of each variable, numbered 1 to M without gaps (length p). They
#'   define the clusters of the dummies (with \code{cluster_dummies}), the
#'   penalty under \code{"GROUP_CENTERING"} and the count
#'   \code{"GROUP_MAJORITY"} of the pilot rule. \code{NULL} (default): the
#'   clusters of the dummies are found by clustering the correlations with
#'   \code{corr_max} and \code{hc_linkage}. The argument of the same name of
#'   \code{\link{trex_da_control}()} has another form, a list of label vectors.
#' @param corr_max Correlation threshold of the automatic clustering, between
#'   0 and 1 (default: 0.5). The dendrogram is cut at the height
#'   \code{1 - corr_max}. With "single" linkage (default) no two variables of
#'   different clusters correlate above \code{corr_max}. With "complete"
#'   linkage every two variables of one cluster correlate at least at
#'   \code{corr_max}, and variables of different clusters can exceed it.
#'   Ignored when \code{prior_groups} is set or \code{cluster_dummies = FALSE}.
#' @param hc_linkage Hierarchical clustering linkage: "SINGLE", "COMPLETE",
#'   "AVERAGE", "WPGMA", in any case (default: "SINGLE"). The selector rejects "WARD", because its
#'   update is valid for squared Euclidean distances only and the correlation
#'   distance \code{1 - abs(cor)} is not Euclidean. It rejects "MEDIAN" and
#'   "CENTROID" as well, because they are not reducible. Ignored when
#'   \code{prior_groups} is set or \code{cluster_dummies = FALSE}.
#'
#' @param ... Takes the old names \code{lambda_2} and \code{pilot_L_multiplier} of the arguments \code{lambda2} and
#'   \code{pilot_dummy_multiplier} for one release. The old names are deprecated
#'   and warn.
#'
#' @param solver_type Solver of the random experiments, "TIKNET" (default), the one solver of the
#'   Tikhonov selector, which refuses any other.
#' @inheritParams trex_control
#'
#' @return A named list for \code{\link{trex_tikhonov_selector}()}.
#'
#' @examples
#' trex_tikhonov_control(tikhonov_K = diag(10))
#' trex_tikhonov_control(penalty_structure = "GROUP_CENTERING",
#'                       prior_groups = rep(1:2, each = 5),
#'                       pilot_grid = c(0, 1, 10, 100))
#' trex_tikhonov_control(tikhonov_K = diag(10),
#'                       lambda2_method = "CV_1SE_IEN_CCD")
#'
#' @family T-Rex selectors and controls
#' @export
trex_tikhonov_control <- function(tFDR = 0.1,
                                  tikhonov_K = NULL,
                                  penalty_structure = "SPARSE_GENERAL",
                                  lambda2 = -1.0,
                                  lambda2_method = "PILOT_KNEE",
                                  cv_n_folds = 10,
                                  cv_n_lambda = 100,
                                  cv_n_lambda1 = 40,
                                  cv_n_lambda2 = 100,
                                  cv_dfmax_ratio = 0.8,
                                  cv_seed = -1,
                                  pilot_grid = trex_default_lambda2_grid(),
                                  pilot_K = 10,
                                  pilot_T = 5,
                                  pilot_dummy_multiplier = 1,
                                  pilot_knee_tolerance = 1,
                                  pilot_statistic = "MAJORITY",
                                  pilot_group_fraction = 0.5,
                                  pilot_shared_dummies = FALSE,
                                  cluster_dummies = TRUE,
                                  prior_groups = NULL,
                                  corr_max = 0.5,
                                  hc_linkage = "SINGLE",
                                  solver_type = "TIKNET",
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
                                  tenet_aug_use_lars = FALSE,
                                  dummy_distribution = trex_dummy_distribution(),
                                  scaling_mode = "L2",
                                  precentered = FALSE,
                                  seed = -1,
                                  verbose = TRUE) {
  .owns_texts("trex_tikhonov_control")
  # First, so a positional call of 2.0.3 with K in front names tFDR, not tikhonov_K
  .check_run_fields(tFDR, seed, verbose)
  # the glue would read TRUE as 1 at a number
  .no_flags_at_numbers()
  penalty_structure <- .match_enum(penalty_structure,
                                   c("SPARSE_GENERAL", "GROUP_CENTERING"), "penalty_structure")
  lambda2_method <- .match_enum(lambda2_method,
                                c("PILOT_KNEE",
                                  "CV_1SE_IEN_CCD", "CV_MIN_IEN_CCD",
                                  "CV_1SE_TIK_SVD", "CV_MIN_TIK_SVD"), "lambda2_method")
  pilot_statistic <- .match_enum(pilot_statistic,
                                 c("MAJORITY", "CALIBRATED", "GROUP_MAJORITY"), "pilot_statistic")
  hc_linkage <- .match_linkage(hc_linkage)
  if (!is.null(prior_groups)) {
    .check_group_numbers(prior_groups, "prior_groups")
  }
  if (penalty_structure == "SPARSE_GENERAL" && is.null(tikhonov_K)) {
    .stop_text("tikhonov_K must not be NULL for penalty_structure = \"SPARSE_GENERAL\". Supply a p x p ",
               "positive semi-definite penalty matrix, for example through trex_gamma_to_K().")
  }
  dfmax_ok <- is.numeric(cv_dfmax_ratio) && length(cv_dfmax_ratio) == 1 &&
    is.finite(cv_dfmax_ratio)
  if (!dfmax_ok) {
    .stop_text("cv_dfmax_ratio must be a single finite number. A value <= 0 switches the support cap ",
               "off. Got: ", .shown(cv_dfmax_ratio))
  }
  if (!is.numeric(pilot_grid) || length(pilot_grid) == 0 ||
      any(!is.finite(pilot_grid)) || any(pilot_grid < 0)) {
    .stop_text("pilot_grid must be a non-empty vector of finite values >= 0.")
  }
  # A symmetric or a dense matrix of the Matrix package goes to a dgCMatrix, as tsolver_tiknet() takes it
  if (!is.null(tikhonov_K)) tikhonov_K <- .as_tikhonov_k(tikhonov_K)
  own <- list(
    tikhonov_K             = tikhonov_K,
    penalty_structure      = penalty_structure,
    lambda2                = lambda2,
    lambda2_method         = lambda2_method,
    cv_n_folds             = .whole_number(cv_n_folds, "cv_n_folds"),
    cv_n_lambda            = .whole_number(cv_n_lambda, "cv_n_lambda"),
    cv_n_lambda1           = .whole_number(cv_n_lambda1, "cv_n_lambda1"),
    cv_n_lambda2           = .whole_number(cv_n_lambda2, "cv_n_lambda2"),
    cv_dfmax_ratio         = as.numeric(cv_dfmax_ratio),
    cv_seed                = .whole_number(cv_seed, "cv_seed"),
    pilot_grid             = as.numeric(pilot_grid),
    pilot_K                = .whole_number(pilot_K, "pilot_K"),
    pilot_T                = .whole_number(pilot_T, "pilot_T"),
    pilot_dummy_multiplier = .whole_number(pilot_dummy_multiplier, "pilot_dummy_multiplier"),
    pilot_knee_tolerance   = as.numeric(pilot_knee_tolerance),
    pilot_statistic        = pilot_statistic,
    pilot_group_fraction   = as.numeric(pilot_group_fraction),
    pilot_shared_dummies   = as.logical(pilot_shared_dummies),
    cluster_dummies        = cluster_dummies,
    prior_groups           = prior_groups,
    corr_max               = corr_max,
    hc_linkage             = hc_linkage
  )
  base <- trex_control(solver_type = solver_type, K = K, tloop_stagnation_stop = tloop_stagnation_stop,
                       tloop_max_stagnant_steps = tloop_max_stagnant_steps,
                       parallel_rnd_experiments = parallel_rnd_experiments, use_memory_mapping = use_memory_mapping,
                       max_outer_threads = max_outer_threads, max_inner_threads = max_inner_threads,
                       max_dummy_multiplier = max_dummy_multiplier, use_max_T_stop = use_max_T_stop,
                       opt_thresh = opt_thresh, lloop_strategy = lloop_strategy, tol = tol, rho_afs = rho_afs,
                       ncgmp_variant = ncgmp_variant, exch_tie_alpha = exch_tie_alpha, exch_tie_floor = exch_tie_floor,
                       tenet_aug_use_lars = tenet_aug_use_lars, dummy_distribution = dummy_distribution,
                       scaling_mode = scaling_mode,
                       precentered = precentered, tFDR = tFDR, seed = seed,
                       verbose = verbose)
  c(own, .base_part(base, c("lambda2")))
}
