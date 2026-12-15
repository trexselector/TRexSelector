// ===================================================================================
// trex_tikhonov.hpp
// ===================================================================================
#ifndef TREX_SELECTOR_METHODS_TREX_TIKHONOV_HPP
#define TREX_SELECTOR_METHODS_TREX_TIKHONOV_HPP
// ===================================================================================
/**
 * @file trex_tikhonov.hpp
 *
 * @brief T-Rex selector with a general Tikhonov penalty (T-Rex+Tikhonov).
 *
 * @details The method is described at the class TRexTikhonovSelector.
 *  Implementations are in trex_tikhonov.cpp.
 */
// ===================================================================================

// std includes
#include <cstddef>
#include <string>
#include <vector>
#include <optional>
#include <type_traits>
#include <utility>

// Eigen includes
#include <Eigen/Dense>
#include <Eigen/Sparse>

// Base T-Rex
#include <trex_selector_methods/ad/trex_core/trex.hpp>

// Hierarchical clustering types (LinkageMethod for the dummy clustering)
#include <ml_methods/clustering/hierarchical/agglomerative/agglomerative_types.hpp>

// lambda2 tuner health record
#include <ml_methods/model_selection/lambda2_cv_diagnostics.hpp>

// The pick of the power / pilot rules (selector-free)
#include <trex_selector_methods/ad/trex_tikhonov/tik_lambda2_pick.hpp>

// ===================================================================================

// Embedded into namespace trex::trex_selector_methods::ad::trex_tikhonov
namespace trex::trex_selector_methods::ad::trex_tikhonov {

// Local namespace aliases
namespace tc = trex::trex_selector_methods::ad::trex_core;
namespace disp = trex::trex_selector_methods::ad::utils::solver_dispatch;
namespace er = trex::trex_selector_methods::ad::utils::experiment_runner;
namespace hac = trex::ml_methods::clustering::hierarchical::agglomerative;
namespace ms = trex::ml_methods::model_selection;


// ===================================================================================
// Enums
// ===================================================================================

/**
 * @brief Rule that chooses the penalty weight `lambda2` when no value is
 *        supplied (`lambda2 < 0`). The pilot rule reads it off a few random
 *        experiments per value of `pilot_grid`. The four cross-validation
 *        rules tune on the normalized data before the random experiments.
 *        Every rule reports its pick on the working scale of the run (see
 *        the class documentation, "lambda2").
 */
enum class TikhonovLambda2Method {
    /** @brief IEN-geometry coordinate-descent CV (lambda1 profiled), 1SE. */
    CV_1SE_IEN_CCD,
    /** @brief IEN-geometry coordinate-descent CV (lambda1 profiled), min. */
    CV_MIN_IEN_CCD,
    /** @brief Generalized-Tikhonov SVD ridge CV (lambda1 = 0 backbone), 1SE. */
    CV_1SE_TIK_SVD,
    /** @brief Generalized-Tikhonov SVD ridge CV (lambda1 = 0 backbone), min. */
    CV_MIN_TIK_SVD,
    /** @brief Pilot rule (the default): over `pilot_grid`, the smallest
     *  lambda2 whose pilot selection count is within
     *  `pilot_knee_tolerance` of the largest. */
    PILOT_KNEE
};

/** @brief Old name of TikhonovLambda2Method.
 *  @deprecated Use TikhonovLambda2Method. */
using TikLambda2Method [[deprecated("Use TikhonovLambda2Method")]] = TikhonovLambda2Method;

/** @brief The count the pilot rule picks on, per grid point. All three are
 *  always recorded in `Lambda2PilotResult`. */
enum class PilotStatistic {
    /** @brief The number of originals ahead of the T_pilot-th dummy in more
     *  than half of the pilot experiments — the T-Rex's own count at voting
     *  level 1/2, without the FDP gate. Zero under the global null. */
    MAJORITY,
    /** @brief The T-Rex selection rule applied to the pilot data (Phi',
     *  FDP-hat on a grid of step 1/K_pilot, the largest selection subject
     *  to FDP-hat <= tFDR over t <= T_pilot). Coarser at a small K_pilot. */
    CALIBRATED,
    /** @brief The MAJORITY count restricted to the groups of `prior_groups`
     *  in which at least `pilot_group_fraction` of the members are ahead:
     *  a group that enters as a whole contributes all of its members
     *  ahead, a group that enters as a minority contributes nothing. The
     *  false positives a group prior admits under crosstalk are scattered
     *  members of null groups correlated with an active one (a few per
     *  touched group); they inflate MAJORITY as lambda2 grows and pull a
     *  count-based pick upward in exactly the trials that are false-
     *  positive-prone, whereas an active group crosses the fraction as a
     *  whole. Needs `prior_groups` (refused otherwise). Falls to zero when
     *  no group reaches the fraction (very low SNR): the pick is then the
     *  grid's first point. */
    GROUP_MAJORITY
};

/** @brief What the pilot of the last select() / run_pilot_only() did. */
struct Lambda2PilotResult {

    /** @brief A pilot executed (false: lambda2 came from the caller or a
     *  CV tuner). */
    bool ran = false;

    /** @brief The lambda2 values the pilot ran at, ascending and
     *  de-duplicated: `pilot_grid` times `grid_scale`. */
    std::vector<double> grid;

    /** @brief The factor between `pilot_grid` and `grid`: n - 1 under
     *  ScalingMode::ZSCORE, 1 otherwise. */
    double grid_scale = 1.0;

    /** @brief The count the pick was read off, per grid point: the count of
     *  `pilot_statistic` (MAJORITY, CALIBRATED or GROUP_MAJORITY). */
    std::vector<std::size_t> counts;

    /** @brief The majority count per grid point and pilot stopping time
     *  t = 1 .. T_pilot (`curve_majority[g][t - 1]`). */
    std::vector<std::vector<std::size_t>> curve_majority;

    /** @brief The mean number of originals ahead of the t-th dummy, per
     *  grid point and t (the column sums of phi_T_mat; diagnostic). */
    std::vector<std::vector<double>> curve_soft;

    /** @brief The calibrated pilot selection count per grid point. */
    std::vector<std::size_t> calibrated;

    /** @brief The group-majority count per grid point: the members ahead of
     *  the T_pilot-th dummy in the majority of experiments, summed over the
     *  groups in which at least `pilot_group_fraction` of the members are
     *  ahead. Zeros without `prior_groups`. */
    std::vector<std::size_t> group_majority;

    /** @brief The number of groups that reach `pilot_group_fraction`, per
     *  grid point. Zeros without `prior_groups`. */
    std::vector<std::size_t> groups_qualifying;

    /** @brief Wall-clock seconds per grid point. */
    std::vector<double> probe_seconds;

    /** @brief The pick diagnostics on `counts`. */
    Lambda2PickInfo pick;

    /** @brief Index of the pick into `grid`. */
    std::size_t index = 0;

    /** @brief The picked lambda2, `grid[index]`, on the working scale. */
    double lambda2 = 0.0;

    /** @brief The pick sits on the first grid point. */
    bool at_lower_end = false;

    /** @brief The pick sits on the last grid point: widen the grid before
     *  trusting it. */
    bool at_upper_end = false;

    /** @brief Pilot experiments per grid point that ran: `pilot_K`, capped
     *  at K. */
    std::size_t K_pilot = 0;

    /** @brief Stopping time of the pilot paths that was used: `pilot_T`,
     *  capped at min(L_0, ceil(n / 2)). */
    std::size_t T_pilot = 0;

    /** @brief Number of pilot dummies, `pilot_dummy_multiplier` times p. */
    std::size_t L_0 = 0;

    /** @brief Seed tag under which the pilot dummies were drawn. */
    std::size_t dummy_tag = 0;

    /** @brief Wall-clock seconds of the whole pilot. */
    double seconds = 0.0;
};


/**
 * @brief The clusters of the variables in the dummy generation of a run.
 *        The fields have the names of the GVS result.
 */
struct DummyClusters {

    /** @brief Cluster of each variable (0-based, length p). Empty when the
     *  dummies are not drawn per cluster or no run was made. */
    Eigen::VectorXi assigned_groups;

    /** @brief Number of clusters M (0 when there are none). */
    std::size_t num_groups = 0;

    /** @brief Origin of the clusters: "prior" when `prior_groups` was
     *  supplied, else the linkage of the clustering, "single", "complete",
     *  "average" or "wpgma". Empty when there are no clusters. */
    std::string hc_linkage_used;
};


/**
 * @brief Structural form of the Tikhonov penalty (solver routing).
 */
enum class TikhonovPenaltyStructure {
    /** @brief The supplied matrix `tikhonov_K` is the penalty. The solver
     *  works on the matrix, at a cost per update that grows with the
     *  non-zero entries of a column of K. */
    SPARSE_GENERAL,

    /** @brief K = blockdiag(I_{p_m} - 1_m 1_m^T / p_m) over `prior_groups`:
     *  the members of a group share a coefficient. The groups are required.
     *  `tikhonov_K` may be left empty, the selector builds the matrix for
     *  the solver and for the cross-validation rules. */
    GROUP_CENTERING
};

/** @brief Old name of TikhonovPenaltyStructure.
 *  @deprecated Use TikhonovPenaltyStructure. */
using TikPenaltyStructure [[deprecated("Use TikhonovPenaltyStructure")]] = TikhonovPenaltyStructure;


// ===================================================================================
// Control Parameters
// ===================================================================================

/**
 * @brief Control of the T-Rex+Tikhonov selector: the settings of the base control and
 *        the Tikhonov-specific ones on one level.
 * @details Two base settings follow a rule of the selector: `solver_type` has to be TIKNET,
 *  and the L-loop strategies PERMUTATION and PERMUTATION_SEEDED of `lloop_strategy` are
 *  refused while `cluster_dummies` is on.
 */
struct TRexTikhonovControl : tc::TRexControl {

    /** @brief A fresh control names the solver TIKNET, the one solver of the selector,
     *  where the base control names TLARS. */
    TRexTikhonovControl() { solver_type = disp::TSolverType::TIKNET; }

    /** @brief Structural form of the penalty (see TikhonovPenaltyStructure).
     *  Default SPARSE_GENERAL (matrix-passing). GROUP_CENTERING requires
     *  non-empty `prior_groups` and builds the centering matrix from them. */
    TikhonovPenaltyStructure penalty_structure = TikhonovPenaltyStructure::SPARSE_GENERAL;

    /** @brief General Tikhonov matrix K = Gamma^T Gamma (p x p, sparse,
     *  PSD). REQUIRED for SPARSE_GENERAL: an empty matrix throws at
     *  construction. The constructor checks its content once (finite
     *  entries, symmetry, positive semi-definiteness), and the solvers of
     *  the selector take it as checked. Build from a regularization operator
     *  Gamma (m x p) via `TRexTikhonovSelector::gamma_to_K()`.
     *  OPTIONAL for GROUP_CENTERING: when empty, the selector builds
     *  K_GC = blockdiag(I - J/p_m) from `prior_groups` internally (the
     *  solver and the CV tuners consume it). A supplied matrix is compared
     *  with K_GC, and another matrix is refused at construction. */
    Eigen::SparseMatrix<double> tikhonov_K;

    /** @brief User-supplied lambda2.
     *  - `< 0` (default `-1.0`): not supplied, `lambda2_method` chooses it.
     *  - `== 0`: no penalty, the lasso path of the solver.
     *  - `> 0` : used as it is.
     *  The value must be finite. A supplied value refers to the scale of the
     *  standardized columns. Under ScalingMode::ZSCORE the columns have the
     *  squared norm n - 1, so the same shrinkage needs the value times n - 1.
     *  The rules report their pick on this scale. */
    double lambda2 = -1.0;

    /** @brief Selection rule for auto-computing `lambda2` when
     *  `lambda2 < 0`. Default: PILOT_KNEE, the knee of the pilot profile.
     *  The CV tuners are the alternatives: CV_*_IEN_CCD is well-posed for
     *  every p and n, and CV_*_TIK_SVD is refused when the null space of K
     *  interpolates the training folds. */
    TikhonovLambda2Method lambda2_method = TikhonovLambda2Method::PILOT_KNEE;

    /** @brief Number of folds for the lambda2 CV, 2 to n. Default: 10. */
    int cv_n_folds = 10;

    /** @brief lambda2 grid size for the CV_*_TIK_SVD analytic scan.
     *  Default: 100. */
    Eigen::Index cv_n_lambda = 100;

    /** @brief lambda2 grid size for the CV_*_IEN_CCD 2D tuner. The scan is
     *  warm-started across the lambda2 grid with glmnet-style path
     *  truncation decided by a full-data reference scan (cv.glmnet
     *  grid-once semantics), so cost grows sublinearly in this value.
     *  Default: 100 — resolution parity with the tuner's internal lambda_1
     *  path and glmnet's nlambda. */
    Eigen::Index cv_n_lambda2 = 100;

    /** @brief Length of the internal lambda_1 path of the CV_*_IEN_CCD 2D
     *  tuner. lambda_1 is a NUISANCE parameter there — profiled out, needed
     *  only to keep the contrast space well-posed — so it does not need
     *  glmnet's nlambda = 100 resolution. Cost in this value is U-shaped
     *  (coarser steps degrade the pathwise warm starts faster than the point
     *  count falls); 40 is the smallest length that still reproduces the
     *  100-point grid's lambda2 picks exactly. Default: 40. */
    Eigen::Index cv_n_lambda1 = 40;

    /** @brief Support cap of the CV_*_IEN_CCD 2D tuner as a fraction of the
     *  smallest CV fold's training size n_train_min: the full-data
     *  reference scan stops each lambda_1 path at the first point with more
     *  than floor(cv_dfmax_ratio * n_train_min) nonzero coefficients
     *  (glmnet `dfmax`). `<= 0` disables the cap. Larger values allow larger
     *  supports at a higher tuner cost (past nnz ~ n_train the coordinate
     *  descent slows sharply). Must be finite. Default: 0.8. */
    double cv_dfmax_ratio = 0.8;

    /** @brief Seed for the deterministic CV fold-permutation RNG.
     *  - `-1` (default): derived from the field `seed` of this control.
     *  - `>= 0`: explicit fold seed; overrides `seed` for CV only. */
    int cv_seed = -1;

    // ----- Pilot rule (lambda2_method = PILOT_KNEE) -----

    /** @brief lambda2 candidates, stated for columns of unit L2 norm.
     *  Under ScalingMode::ZSCORE the pilot runs at these values times n - 1,
     *  as the CV tuners return their pick, so one grid means the same
     *  shrinkage under every scaling mode. The pick is reported on the
     *  working scale and can be supplied as `lambda2`. Sorted and
     *  de-duplicated internally. Keep 0 on it so that "no penalty" is an
     *  admissible answer: a prior that misfits the truth loses power
     *  monotonically and the rule then switches it off. Default:
     *  `default_lambda2_grid()`, 0, 1, 3, 10, 30, 100, 300, 1000, 3000. */
    std::vector<double> pilot_grid = default_lambda2_grid();

    /** @brief Pilot experiments per grid point (default: 10; >= 2, capped at
     *  `K`). The majority count has resolution 1/pilot_K. */
    std::size_t pilot_K = 10;

    /** @brief Stopping time of the pilot paths (default: 5; >= 1, capped at
     *  min(L_0, ceil(n / 2)) as the T-loop caps T). The pick reads the
     *  count at this t; the counts at every t <= pilot_T are recorded. */
    std::size_t pilot_T = 5;

    /** @brief Pilot dummies L_0 = pilot_dummy_multiplier * p (default: 1, in
     *  [1, max_dummy_multiplier]). */
    std::size_t pilot_dummy_multiplier = 1;

    /** @brief Selections below the largest pilot count that still count as
     *  "on the plateau" (default: 1, >= 0); 0 reads the largest count. */
    double pilot_knee_tolerance = 1.0;

    /** @brief The count the pilot rule reads its pick off, per grid value (default: MAJORITY).
     *  MAJORITY is the number of variables ahead of the last pilot dummy in more than half of
     *  the pilot experiments. CALIBRATED is the T-Rex selection rule on the pilot data, the
     *  largest selection whose estimated FDP stays within the target. GROUP_MAJORITY is the
     *  majority count restricted to the groups of `prior_groups` in which at least
     *  `pilot_group_fraction` of the members are ahead, and it needs `prior_groups`. The record
     *  `lambda2_pilot` of the result holds all three counts (see PilotStatistic). */
    PilotStatistic pilot_statistic = PilotStatistic::MAJORITY;

    /** @brief GROUP_MAJORITY: the share of a group's members that must be
     *  ahead for the group to count, in (0, 1] (default: 0.5, at least half). */
    double pilot_group_fraction = 0.5;

    /** @brief false (default): the pilot draws its dummies from a reserved
     *  seed stream, independent of the main run's — conditional on the
     *  pick, the main run is a standard T-Rex whose dummies are independent
     *  of the pick, and its selection equals a fixed-lambda2 run's at that
     *  value with the same seed. true: the pilot reuses the main strategy's
     *  first dummy block (HCONCAT / STANDARD / SKIPL / SEEDED; the
     *  PERMUTATION family is refused). */
    bool pilot_shared_dummies = false;

    /** @brief Cluster-aware dummy generation, as in TRexGVSSelector.
     *  Default: true. When true, dummies are drawn as per-cluster colored
     *  MVN layers on the clustering below via the DummyGenerator cluster
     *  mode — all strategies and memory mapping supported; only the
     *  PERMUTATION variants throw. Set to false ONLY for validation /
     *  equivalence runs against the canonical i.i.d. dummy path: with an
     *  informed K, i.i.d. dummies deform the dummy/null exchangeability the
     *  FDR calibration relies on. */
    bool cluster_dummies = true;

    /** @brief Groups of the variables: a 0-based group ID per variable
     *  (length p, IDs without gaps). They define the clusters of the
     *  dummies (with `cluster_dummies`), the penalty under GROUP_CENTERING
     *  and the count GROUP_MAJORITY of the pilot rule. Empty (default): the
     *  clusters of the dummies are found by clustering the correlations
     *  with `corr_max` and `hc_linkage`. The field of the same name of the
     *  T-Rex+DA control has another form, a list of label vectors. */
    std::vector<Eigen::Index> prior_groups;

    /** @brief Correlation threshold of the automatic clustering (only when
     *  groups are not provided). The dendrogram is cut at the height
     *  1 - corr_max. With Single linkage (default) no two variables of
     *  different clusters correlate above corr_max. With Complete linkage
     *  every two variables of one cluster correlate at least at corr_max,
     *  and variables of different clusters can exceed it. Default 0.5, in
     *  [0, 1]. Ignored when `prior_groups` is set or
     *  `cluster_dummies == false`. */
    double corr_max = 0.5;

    /** @brief Linkage of the hierarchical clustering (default: SINGLE).
     *  Supported: SINGLE, COMPLETE, AVERAGE (UPGMA), WPGMA (McQuitty).
     *  Ward is rejected, because its update is valid for squared Euclidean
     *  distances only and the correlation distance 1 - |cor| is not
     *  Euclidean. The centroid and median linkages are rejected as well,
     *  because they are not reducible. Ignored when `prior_groups` is set
     *  or `cluster_dummies == false`. */
    hac::LinkageMethod hc_linkage = hac::LinkageMethod::SINGLE;
};

/** @brief Old name of TRexTikhonovControl.
 *  @deprecated Use TRexTikhonovControl. */
using TRexTikhonovControlParameter [[deprecated("Use TRexTikhonovControl")]] = TRexTikhonovControl;


/**
 * @brief Result of T-Rex+Tikhonov, adding the records of the penalty weight
 *        lambda2 and the clusters of the dummies to the result of the T-Rex selector.
 */
struct TRexTikhonovResult : public tc::TRexResult {
    /** @brief The lambda2 that the run used: the supplied value, or the pick
     *  of the pilot rule or of a cross-validation rule, on the scale of a
     *  supplied value. -1 before a run. */
    double lambda2_used = -1.0;

    /** @brief Health record of the lambda2 resolution of the run
     *  (`ran == false`: the value came from the caller). */
    ms::Lambda2CVDiagnostics lambda2_cv_diagnostics;

    /** @brief What the pilot rule of the run did (`ran == false`: no pilot
     *  executed). */
    Lambda2PilotResult lambda2_pilot;

    /** @brief The clusters the dummies of the run were drawn for, as
     *  get_dummy_clusters() reports them (empty with `cluster_dummies = false`). */
    DummyClusters dummy_clusters;
};


// ===================================================================================
// TRexTikhonovSelector
// ===================================================================================

/**
 * @class TRexTikhonovSelector
 *
 * @brief T-Rex selector with a general Tikhonov penalty (T-Rex+Tikhonov):
 *        variable selection that aims to control the FDR, with the penalty
 *        (lambda2 / 2) * beta^T K beta, whose positive semi-definite matrix
 *        K carries the structure among the variables.
 *
 * @details
 *  The penalty. K = Gamma^T Gamma (p x p) for a regularization operator
 *  Gamma, see gamma_to_K(). Special cases:
 *    - K = I: the ridge part of the elastic net.
 *    - K = sum_m 1_m 1_m^T / p_m (group means): the penalty of the informed
 *      elastic net of TRexGVSSelector.
 *    - K = blockdiag(I - 1_m 1_m^T / p_m) (group centering,
 *      TikhonovPenaltyStructure::GROUP_CENTERING): the members of a group share
 *      a coefficient.
 *    - a banded matrix or a graph Laplacian: neighboring coefficients are
 *      smooth.
 *
 *  The solver. TIKNET, the homotopy solver, is the one solver of the
 *  selector and the default of TRexTikhonovControl. Every other solver
 *  is refused.
 *
 *  The dummies. By default they are drawn per cluster of correlated
 *  variables, as in TRexGVSSelector (`cluster_dummies`): the clusters are
 *  `prior_groups`, or come from a hierarchical clustering of the
 *  correlations (`corr_max`, `hc_linkage`). get_dummy_clusters() reports
 *  them. With an informed K, i.i.d. dummies would be less competitive than
 *  correlated null variables, which deforms the exchangeability the FDR
 *  calibration relies on. In the penalty every dummy takes the place of the
 *  variable it was drawn for (FOLDED coupling), so
 *  dummies and null variables stay exchangeable for every K.
 *
 *  L-loop strategies. With cluster dummies STANDARD, HCONCAT, SKIPL and
 *  SEEDED are supported, and SEEDED equals STANDARD. PERMUTATION and
 *  PERMUTATION_SEEDED are refused, because a row permutation destroys the
 *  covariance of the dummies within a cluster. With
 *  `cluster_dummies = false` the two run as well.
 *
 *  lambda2. A supplied value is used as it is. Otherwise `lambda2_method`
 *  chooses it before the L-loop, on the normalized data:
 *    - PILOT_KNEE (default), the pilot rule. For every value of
 *      `pilot_grid`, `pilot_K` random experiments run with L_0 = p dummies
 *      to the stopping time `pilot_T`, on one set of dummies, and the
 *      variables ahead of the dummies in more than half of the experiments
 *      are counted (`pilot_statistic`). The pick is the knee of this
 *      profile, the smallest lambda2 whose count is within
 *      `pilot_knee_tolerance` of the largest. It costs about
 *      |grid| x pilot_K paths, a fraction of one selection per grid value.
 *      The pilot dummies come from a seed stream of their own, so the main
 *      run is a T-Rex run at a fixed lambda2 whose dummies do not depend on
 *      the pick. The pick itself depends on y and lies outside the
 *      setting of a fixed lambda2. In simulations the pick cost nothing
 *      under the global null and at most 0.02 of true positive rate
 *      against the best fixed value under the alternatives. The record is
 *      in get_lambda2_pilot(), and tikhonov_lambda2_power_rule() runs
 *      the same rule on full selections.
 *    - CV_*_IEN_CCD: cross-validation with the lambda_1 path profiled out
 *      per lambda2 candidate, well-posed for every p and n.
 *    - CV_*_TIK_SVD: analytic ridge cross-validation (lambda_1 = 0), exact
 *      for n > p and refused when the unpenalized null space interpolates
 *      the training folds.
 *  The scale. A supplied `lambda2` refers to the scale of the standardized
 *  columns: under ScalingMode::ZSCORE the columns have the squared norm
 *  n - 1, so the same shrinkage needs the value times n - 1. `pilot_grid`
 *  is stated for columns of unit norm, and the pilot rule and the
 *  cross-validation rules apply the factor n - 1 themselves. Every rule
 *  reports its pick on the scale of a supplied value (get_lambda2_used()).
 *
 *  A selector runs once: select() and run_pilot_only() exclude each other.
 *
 *  Architecture. Unlike TRexGVSSelector, which has its own loop over the
 *  random experiments, this class reuses the machinery of the base class
 *  (L-loop, T-loop, warm starts, the ExperimentRunner): build_runner_config()
 *  hands the penalty matrix and the resolved lambda2 to the solver
 *  dispatch, and the cluster model enters through the DummyGenerator
 *  (set_cluster_model() in on_select_begin()), which serves every strategy and
 *  the memory-mapped writers.
 *
 *  References:
 *  -----------
 *   A. N. Tikhonov, "Solution of incorrectly formulated problems and the regularization method," Soviet Math.
 *     Dokl., vol. 4, pp. 1035–1038, 1963 (English translation of Dokl. Akad. Nauk SSSR 151 (1963), no. 3,
 *     501–504).
 *   Y. Park, L. Reichel, G. Rodriguez, and X. Yu, "Parameter determination for Tikhonov regularization
 *     problems in general form," J. Comput. Appl. Math., vol. 343, pp. 12–25, 2018,
 *     doi: 10.1016/j.cam.2018.04.049.
 *   A. J. Smola and R. Kondor, "Kernels and regularization on graphs," in Learning Theory and Kernel Machines
 *     (COLT/Kernel 2003), Lecture Notes in Artificial Intelligence vol. 2777, 2003, pp. 144–158,
 *     doi: 10.1007/978-3-540-45167-9_12.
 *   F. R. K. Chung, Spectral graph theory. CBMS Regional Conference Series in Mathematics, no. 92. American
 *     Mathematical Society, 1997.
 *   A. E. Hoerl and R. W. Kennard, "Ridge regression: Biased estimation for nonorthogonal problems,"
 *     Technometrics, vol. 42, no. 1, pp. 80–86, 2000, doi: 10.1080/00401706.2000.10485983 (Reprint of the
 *     1970 article in the Special 40th Anniversary Issue).
 *   J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
 *     high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
 *     Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
 */
class TRexTikhonovSelector : public tc::TRexSelector {

public:

    /**
     * @brief Construct a TRexTikhonovSelector.
     *
     * @param X    Design matrix (n x p), Eigen::Map, not copied. It is
     *             standardized in place at construction and restored when
     *             select() returns (the contract of the base class).
     * @param y    Response vector (n), Eigen::Map, copied internally.
     * @param tikhonov_control Control parameters: the target FDR level
     *             `tFDR`, the base settings, the Tikhonov-specific ones, the
     *             `seed` and the output `verbose`. Under SPARSE_GENERAL they carry the
     *             p x p matrix `tikhonov_K`, under GROUP_CENTERING the groups.
     *             `solver_type` must be TIKNET, its default here. All other
     *             base knobs (K, L-loop strategy, warm starts, memory
     *             mapping, ...) apply unchanged.
     *
     * @throws std::invalid_argument on an empty or mis-dimensioned
     *         `tikhonov_K`, a `tikhonov_K` that is not finite, not symmetric
     *         or not positive semi-definite, a supplied `tikhonov_K` under
     *         GROUP_CENTERING that is not the centering matrix, a `lambda2`
     *         that is not finite, a `solver_type` other than TIKNET,
     *         malformed `prior_groups` /
     *         `corr_max`, an unsupported
     *         `hc_linkage`, wrong sizes of the cross-validation or of the
     *         pilot rule, or — with `cluster_dummies` on — a
     *         PERMUTATION-family L-loop strategy.
     */
    TRexTikhonovSelector(Eigen::Map<Eigen::MatrixXd>& X,
                         Eigen::Map<Eigen::VectorXd>& y,
                         TRexTikhonovControl tikhonov_control = TRexTikhonovControl());

    /**
     * @brief The released form, which takes the target, the seed and the
     *        output as arguments.
     * @deprecated Use TRexTikhonovSelector(X, y, tikhonov_control) with the fields tFDR, seed and
     *             verbose of the control. The arguments of the call overwrite
     *             these fields of a copy of tikhonov_control, and a seed or an output
     *             that the call leaves out keeps the value of the control.
     * @tparam Target An arithmetic type, so that TRexTikhonovSelector(X, y, {}) takes the
     *         form with the control.
     */
    template <class Target, std::enable_if_t<std::is_arithmetic_v<Target>, int> = 0>
    [[deprecated("Use TRexTikhonovSelector(X, y, tikhonov_control) with tikhonov_control.tFDR, .seed and .verbose")]]
    TRexTikhonovSelector(Eigen::Map<Eigen::MatrixXd>& X,
                         Eigen::Map<Eigen::VectorXd>& y,
                         Target tFDR,
                         TRexTikhonovControl tikhonov_control = TRexTikhonovControl(),
                         std::optional<int> seed = std::nullopt,
                         std::optional<bool> verbose = std::nullopt)
        : TRexTikhonovSelector(X, y, tc::control_with_arguments(std::move(tikhonov_control), static_cast<double>(tFDR),
                                                                seed, verbose))
    {
    }

    /** @brief Build K = Gamma^T Gamma from a regularization operator
     *  Gamma (m x p), pruned and compressed. */
    static Eigen::SparseMatrix<double> gamma_to_K(
        const Eigen::SparseMatrix<double>& gamma);

    /** @brief Build the within-group centering matrix
     *  K_GC = blockdiag(I_{p_m} - 1_m 1_m^T / p_m) from a 0-based
     *  contiguous group assignment (length p; singleton groups contribute
     *  nothing). The GROUP_CENTERING penalty, as the solver and the CV
     *  tuners consume it.
     *  @throws std::invalid_argument for an id outside [0, p - 1] or a gap
     *          in the ids, as the selector refuses its prior_groups. */
    static Eigen::SparseMatrix<double> build_group_centering_K(
        const std::vector<Eigen::Index>& prior_groups);

    /**
     * @brief The result of the run: the result of the T-Rex selector with
     *        the three records of lambda2 and the clusters of the dummies.
     *
     * @details The result is assembled from the state of the selector at
     *  every call, as TRexSelector::get_result() is, so keep the returned
     *  object when it is read more than once. After run_pilot_only() the
     *  lambda2 records are filled and the selection is empty.
     */
    TRexTikhonovResult get_result() const;

    /** @brief The lambda2 the last select() / run_pilot_only() used: the
     *  supplied value, or the pick of the pilot rule or of a
     *  cross-validation rule, on the scale of a supplied value. -1 before
     *  a run. */
    double get_lambda2_used() const noexcept { return lambda2_; }

    /** @brief Health record of the lambda2 resolution of the last
     *  `select()` call (`ran == false`: the value came from the caller). */
    const ms::Lambda2CVDiagnostics& get_lambda2_cv_diagnostics() const noexcept {
        return lambda2_cv_diag_;
    }

    /** @brief What the pilot rule of the last `select()` /
     *  `run_pilot_only()` did (`ran == false`: no pilot executed). */
    const Lambda2PilotResult& get_lambda2_pilot() const noexcept {
        return lambda2_pilot_;
    }

    /** @brief The clusters the dummies of the last `select()` /
     *  `run_pilot_only()` were drawn for: `prior_groups`, or the clusters the
     *  selector found by clustering the correlations. Without a run and with
     *  `cluster_dummies = false` the record is empty. */
    const DummyClusters& get_dummy_clusters() const noexcept {
        return dummy_clusters_;
    }

    /**
     * @brief Run ONLY the lambda2 pilot (cluster model + pilot experiments
     *        + pick) and release X, without the main selection.
     *
     * @details For callers that want the pick alone (a study that scores it
     *   against selections it already has). A selector runs once: after
     *   `run_pilot_only()` a call of `select()` or of `run_pilot_only()` throws,
     *   and so does `run_pilot_only()` after `select()`.
     *   Requires `lambda2 < 0` and the pilot rule as `lambda2_method`.
     *
     * @throws std::logic_error when the control does not request the
     *         pilot rule, and when the selector has run already or gave
     *         X back before.
     */
    const Lambda2PilotResult& run_pilot_only();

protected:

    /** @brief Builds the dummy cluster model (prior groups or
     *  correlation-HAC on the normalized X), installs it into the base
     *  DummyGenerator (cluster mode), and resolves lambda2 (CV on the
     *  normalized X / centered y) before the L-loop runs. The base dummy
     *  hook and ExperimentRunner then run unchanged — the generator draws
     *  cluster layers for every strategy and the memory-mapped writers. */
    void on_select_begin() override;

    /** @brief Base config plus the Tikhonov injection: sets
     *  `tikhonov_K` and overwrites `solver_params.lambda2` with the
     *  resolved penalty weight. */
    er::ExperimentRunnerConfig build_runner_config(
        std::size_t num_dummies,
        std::size_t T_stop,
        bool use_warm_start,
        er::ExperimentStrategy strategy,
        std::size_t seed_factor = 0,
        std::size_t existing_cols_on_disk = 0) const override;

private:

    /** @brief lambda2 resolution (user value or sparse-K CV tuners). */
    double compute_lambda2() const;

    /** @brief The control requests the pilot rule (lambda2 < 0 and
     *  lambda2_method = PILOT_KNEE). */
    bool pilot_requested() const noexcept;

    /** @brief The lambda2 pilot: for every grid point, `pilot_K` random
     *  experiments with L_0 dummies to T_pilot on ONE stored dummy set,
     *  the counts of `PilotStatistic`, then the pick. Leaves the main run's
     *  dummy streams untouched (reserved tag, or the strategy's own first
     *  block when `pilot_shared_dummies`). Returns the picked lambda2 and
     *  fills `lambda2_pilot_`. */
    double run_lambda2_pilot();

    /** @brief The seed tag under which the main strategy draws its first
     *  dummy block (the `pilot_shared_dummies` option). */
    std::size_t pilot_dummy_tag() const;

    /** @brief The reserved seed tag of an independent pilot: the main run
     *  only uses tags 0 (prefix-stable streams; in cluster mode layer li
     *  draws from stream li + 1) and 1 .. max_dummy_multiplier. */
    static constexpr std::size_t kPilotDummyTag = std::size_t{1} << 30U;

    /** @brief Build the dummy cluster model: clusters from `prior_groups`
     *  or correlation-HAC on the normalized X_, then the per-cluster
     *  Cholesky factors (shared machinery, trex_cluster_dummies.hpp /
     *  trex_cluster_hac.hpp); installed into the base DummyGenerator via
     *  set_cluster_model(). */
    void setup_cluster_model();

    /** @brief Tikhonov control parameters (owns the K matrix the runner
     *  configs point into). */
    TRexTikhonovControl tikhonov_control_;

    /** @brief Resolved CV fold-permutation seed. */
    unsigned int resolved_cv_seed_{0};

    /** @brief Resolved penalty weight for the current select() run. */
    double lambda2_{-1.0};

    /** @brief Health record of the last `compute_lambda2()` call. Mutable
     *  because `compute_lambda2()` is const — it reports what it did
     *  alongside the value it returns. */
    mutable ms::Lambda2CVDiagnostics lambda2_cv_diag_;

    /** @brief What the last pilot did (`ran == false` when none ran). */
    Lambda2PilotResult lambda2_pilot_;

    // ----- Cluster-aware dummy state (cluster_dummies == true) -----

    /** @brief Per-cluster column indices into X (0-based). Length M.
     *  Kept for diagnostics; the Cholesky factors live inside the
     *  DummyGenerator cluster model. */
    std::vector<std::vector<Eigen::Index>> clusters_list_;

    /** @brief The clusters as reported by get_dummy_clusters(). */
    DummyClusters dummy_clusters_;
};

// ===================================================================================
} /* End of namespace trex::trex_selector_methods::ad::trex_tikhonov */
// ===================================================================================
#endif /* End of TREX_SELECTOR_METHODS_TREX_TIKHONOV_HPP */
