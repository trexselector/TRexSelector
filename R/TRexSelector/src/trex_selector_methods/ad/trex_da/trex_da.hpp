// ===================================================================================
// trex_da.hpp
// ===================================================================================
#ifndef TREX_SELECTOR_METHODS_TREX_DA_HPP
#define TREX_SELECTOR_METHODS_TREX_DA_HPP
// ===================================================================================
/**
 * @file trex_da.hpp
 *
 * @brief Dependency-aware T-Rex selector (T-Rex+DA).
 *
 * @details
 *  Extends the base class TRexSelector with dependency-aware deflation that accounts
 *  in special cases for the correlation structure among predictors.
 *
 *  Supported methods:
 *  -------------------
 *  - AR1:          AR(1) windowed deflation (ordered predictors).
 *  - EQUI:         Global equicorrelation deflation.
 *  - BT:           Binary-tree dendrogram from hierarchical clustering.
 *  - NN:           Nearest-neighbor threshold sweep on the correlation matrix.
 *  - PRIOR_GROUPS: User-supplied group structure at multiple hierarchy levels.
 *
 * Calibration Paths:
 *  - BT, NN, and PRIOR_GROUPS ("BT-style") perform 3D calibration over
 *    (T_stop, V, rho_grid);
 *  - AR1 and EQUI stay on the 2D (T_stop, V) grid of the base class.
 *
 * Penalty: all five methods deflate the whole occurrence history with the penalty
 * of the last step. This deviates from the papers, which write one penalty per
 * step (see the class TRexDASelector for the reason and the evidence).
 *
 * FDR limitation: BT, NN and PRIOR_GROUPS can exceed the target FDR at a very
 * high correlation within the groups (see the class TRexDASelector).
 */
// ===================================================================================

// std includes
#include <cstddef>
#include <vector>
#include <optional>
#include <type_traits>
#include <utility>

// Eigen includes
#include <Eigen/Dense>

// TRex base class
#include <trex_selector_methods/ad/trex_core/trex.hpp>

// Hierarchical clustering
#include <ml_methods/clustering/hierarchical/agglomerative/agglomerative_dispatcher.hpp>
#include <ml_methods/clustering/hierarchical/agglomerative/agglomerative_types.hpp>
#include <ml_methods/clustering/hierarchical/agglomerative/dendrogram_utils.hpp>
#include <ml_methods/clustering/hierarchical/agglomerative/distance_policy.hpp>

// ===================================================================================

namespace trex::trex_selector_methods::ad::trex_da {

// Namespace aliases
namespace tc  = trex::trex_selector_methods::ad::trex_core;
namespace er  = trex::trex_selector_methods::ad::utils::experiment_runner;
namespace hac = trex::ml_methods::clustering::hierarchical::agglomerative;

// ===================================================================================
// Enums
// ===================================================================================

/**
 * @brief Dependency-aware correction methods.
 */
enum class DAMethod {
    /** @brief AR(1) windowed correction for ordered predictors. Made for a
     *  first-order autoregressive dependency across the columns. */
    AR1,

    /** @brief Equicorrelation correction (all-vs-all). Made for variables
     *  that all share one correlation. */
    EQUI,

    /** @brief Binary-tree dendrogram-based clustering. Made for disjoint
     *  groups of highly correlated variables. */
    BT,

    /** @brief Nearest-neighbor correlation threshold sweep. Made for
     *  overlapping groups of highly correlated variables. */
    NN,

    /** @brief User-supplied group labels at multiple hierarchy levels. The
     *  selector sets this method itself when prior_groups is supplied.
     *  Choosing it without prior_groups is an error of the constructor. */
    PRIOR_GROUPS
};


/**
 * @brief Candidate-cell policy for the variable selection of the methods BT,
 *        NN and PRIOR_GROUPS.
 *
 * @details
 *  In select_variables_bt the winning selection count `val_max` is the largest
 *  count over FDP-feasible cells (FDP_hat <= tFDR). This flag controls which
 *  cells may then win the tie-break among those equal to `val_max`. AR1 and
 *  EQUI ignore it.
 *
 * @deprecated The option is deprecated. FeasibleOnly becomes the only rule.
 */
enum class BTSelectionMode {
    /** @brief Only cells whose FDP estimate holds the target may win. This is
     *  the rule of Algorithm 1 of the dependency-aware T-Rex selector and the
     *  default. */
    FeasibleOnly,

    /** @brief Deprecated. Every cell with the largest count may win, also one
     *  whose FDP estimate exceeds the target. This is the rule of the 1.x
     *  versions of the R package. It is not the rule of Algorithm 1, and the
     *  theory of the paper does not cover it. It raises the realized FDR and
     *  lowers the power, most with NN at low correlation, where it exceeds
     *  the target.
     *  @deprecated Use FeasibleOnly. */
    RFaithful
};

// ===================================================================================
// Control Parameters
// ===================================================================================

/** @brief Exchangeable-tie band width of a T-Rex+DA run whose control leaves
 *  exch_tie_alpha to the selector (-1). */
inline constexpr double DA_EXCH_TIE_ALPHA = 0.25;

/**
 * @brief Control of the T-Rex+DA selector: the settings of the base control and the
 *        DA-specific ones on one level.
 * @details T-Rex+DA puts no restriction on a setting of the base control.
 */
struct TRexDAControl : tc::TRexControl {

    /** @brief Dependency-aware method (default: BT). Ignored when prior_groups is non-empty. */
    DAMethod da_method = DAMethod::BT;

    /** @brief Correlation coefficient for AR1/EQUI.
     *  AUTO_ESTIMATE_CORRELATION (-2.0, the default) = auto-estimate from X. Both methods
     *  use the magnitude of a supplied coefficient. A supplied value outside
     *  [-1, 1] gives a warning and is replaced by the estimate.
     *
     *  @note The estimates: for EQUI, the mean of all pairwise Pearson
     *  correlations (as in the 1.x versions of the R package). For AR1, the
     *  magnitude of the mean lag-1 Yule-Walker autocorrelation of the rows.
     *  The 1.x versions of the R package fit an
     *  AR(1) model per row via `arima(..., method="ML")` instead. The two
     *  estimators agree asymptotically and can differ slightly on short
     *  rows. Supply corr_coef to reproduce a result of those versions.
     */
    double corr_coef = tc::AUTO_ESTIMATE_CORRELATION;

    /** @brief Correlation threshold of the AR1 and EQUI methods (default: 0.02).
     *  AR1: the window around a variable reaches
     *  ceil(log(rho_thresh_da) / log(|corr_coef|)) columns to each side, up to
     *  the first lag whose correlation |corr_coef|^lag has fallen to the
     *  threshold, range [0, 1). EQUI: the correction is skipped when
     *  |corr_coef| does not exceed the threshold, range [0, 1].
     */
    double rho_thresh_da = 0.02;

    /** @brief Linkage of the hierarchical clustering (default: SINGLE). Used
     *  by BT and by prior groups.
     *  Supported: SINGLE, COMPLETE, AVERAGE (UPGMA), WPGMA (McQuitty).
     *  Ward is rejected, because its update is valid for squared Euclidean
     *  distances only and the correlation distance 1 - |cor| is not Euclidean.
     *  The centroid and median linkages are rejected as well, because they
     *  are not reducible.
     */
    hac::LinkageMethod hc_linkage = hac::LinkageMethod::SINGLE;

    /** @brief Number of correlation thresholds on the calibration grid of BT,
     *  NN and prior groups, between 1 and p. 0 (default) takes min(20, p). The
     *  full grid of BT and of prior groups has p thresholds, so the selector
     *  refuses a longer one for these three methods.
     */
    std::size_t hc_grid_length = 0;

    /** @brief Prior grouping constraints: one or more label vectors of length p
     *  (non-negative labels, gaps allowed). The field of the same name of the
     *  T-Rex+GVS and the T-Rex+Tikhonov control has another form, one vector
     *  of group numbers 0 to M - 1 without gaps. When non-empty, the method field is ignored and
     *  the finest common refinement of all supplied levels becomes a hard
     *  merge CONSTRAINT on the dependency structure: hierarchical clustering
     *  (hc_linkage, correlation distance) is run WITHIN each constraint group,
     *  the rho grid is built from the pooled within-group dendrogram heights
     *  (subsampled to hc_grid_length, capped by the conservative rho = 1
     *  singleton anchor), and the BT-style 3D calibration selects the
     *  operating point. The nearest-partner deflation therefore always acts
     *  on tight data-driven neighborhoods INSIDE the known groups — the
     *  groups themselves are never used directly as deflation neighborhoods
     *  (that degenerates for group sizes > 2).
     */
    std::vector<std::vector<Eigen::Index>> prior_groups;

    /** @brief Candidate-cell policy for the selection of the methods BT, NN
     *  and PRIOR_GROUPS (default: FeasibleOnly). FeasibleOnly admits only
     *  cells whose FDP estimate holds the target, which is the rule of
     *  Algorithm 1. RFaithful also admits cells above the target, as the 1.x
     *  versions of the R package do. Ignored by AR1 and EQUI. See
     *  BTSelectionMode.
     *  @deprecated The option is deprecated. FeasibleOnly becomes the only
     *  rule.
     */
    BTSelectionMode bt_selection_mode = BTSelectionMode::FeasibleOnly;
};

/** @brief Old name of TRexDAControl.
 *  @deprecated Use TRexDAControl. */
using TRexDAControlParameter [[deprecated("Use TRexDAControl")]] = TRexDAControl;

// ===================================================================================
// DA Setup Result (internal)
// ===================================================================================

/**
 * @brief Internal structure holding the precomputed neighborhood information.
 */
struct DASetupResult {
    /** @brief True for BT, NN, or PRIOR_GROUPS (3D calibration paths). */
    bool use_bt_style = false;

    /** @brief Group-mate indices: gr_j_list[j][rho_level] = vector of neighbor
     *  indices for variable j.
     */
    std::vector<std::vector<std::vector<Eigen::Index>>> gr_j_list;

    /** @brief Correlation-level grid (length rho_grid_len). Null-like (size 0) for AR1/EQUI. */
    Eigen::VectorXd rho_grid;

    /** @brief Length of the rho_grid (0 for AR1/EQUI). */
    std::size_t rho_grid_len = 0;

    /** @brief Reference index into rho_grid for the 75 % operating point. */
    std::size_t opt_point_bt = 0;

    /** @brief Estimated or user-supplied correlation coefficient. */
    double corr_coef_used = tc::AUTO_ESTIMATE_CORRELATION;

    /** @brief AR(1) window half-width (0 unless AR1). */
    std::size_t kap = 0;
};

// ===================================================================================
// DA Correction Result (internal)
// ===================================================================================

/**
 * @brief Output of the DA deflation step.
 */
struct DACorrectionResult {
    /** @brief phi_T_mat (p x T_stop). For AR1 and EQUI every column is deflated
     *  with the penalty of the last step. The undeflated copy for BT-style.
     */
    Eigen::MatrixXd phi_T_mat;

    /** @brief Deflated Phi (p x 1). */
    Eigen::VectorXd Phi;

    /** @brief BT-style only: deflated Phi per rho level (p x rho_grid_len). */
    Eigen::MatrixXd Phi_bt;

    /** @brief BT-style only: deflated phi_T_mat per rho level.
     *  phi_T_array_bt[rho] is a (p x T_stop) matrix, every column deflated
     *  with the penalty of the last step.
     */
    std::vector<Eigen::MatrixXd> phi_T_array_bt;
};


// ===================================================================================
// TRexDASelector
// ===================================================================================

/**
 * @brief Extended result of T-Rex+DA, adding the record of the dependency
 *        estimation.
 *
 * @details For BT, NN and PRIOR_GROUPS the calibration picks a cell of
 *  voting level, correlation threshold and stopping time, and v_thresh,
 *  rho_thresh and T_star are its three coordinates.
 *
 *  mean_FDP_hat and sd_FDP_hat belong to the deflated FDP estimate of that
 *  cell. In the jackknife each leave-one-out history gets its own deflation
 *  factors, and the deflated occurrences of the full run hold the selection.
 *  With EQUI every variable is compared with all others, so a selection is
 *  rare, and where one exists sd_FDP_hat of a single run is 0 in most runs
 *  and says little.
 */
struct TRexDAResult : public tc::TRexResult {
    /** @brief Correlation threshold of the selected cell of the calibration
     *  grid (BT, NN and PRIOR_GROUPS). -2 (AUTO_ESTIMATE_CORRELATION) for
     *  AR1 and EQUI and when no cell meets the target.
     */
    double rho_thresh = tc::AUTO_ESTIMATE_CORRELATION;

    /** @brief Grid of correlation thresholds of BT, NN and PRIOR_GROUPS:
     *  hc_grid_length ascending values. BT and PRIOR_GROUPS take them from
     *  the merge heights of the dendrogram (1 - height) and end at 1, NN
     *  spaces them equally on [0, 1]. Empty for AR1 and EQUI.
     */
    Eigen::VectorXd rho_grid;

    /** @brief Dependency-aware method of the run. PRIOR_GROUPS when prior
     *  groups were supplied.
     */
    DAMethod da_method_used = DAMethod::BT;

    /** @brief Correlation coefficient of the methods AR1 and EQUI: the
     *  supplied value, or the estimate from the data when -2 requested it.
     *  0 for the other methods, which use no coefficient, and before a run.
     */
    double corr_coef_used = 0.0;

    /** @brief FDP estimates of the methods BT, NN and PRIOR_GROUPS: one
     *  matrix per correlation threshold (rho_grid), with one row per
     *  stopping time (T_stop) and one column per voting level
     *  (voting_grid). Empty for AR1 and EQUI.
     */
    std::vector<Eigen::MatrixXd> FDP_hat_array_bt;

    /** @brief Dependency-aware relative occurrences of the methods BT, NN
     *  and PRIOR_GROUPS: one matrix per correlation threshold (rho_grid),
     *  with one row per stopping time (T_stop) and one column per variable.
     *  Empty for AR1 and EQUI.
     */
    std::vector<Eigen::MatrixXd> Phi_array_bt;

    /** @brief Numbers of selected variables of the methods BT, NN and
     *  PRIOR_GROUPS: one matrix per correlation threshold (rho_grid), with
     *  one row per stopping time that can be selected (T_stop - 1) and one
     *  column per voting level (voting_grid). Empty for AR1 and EQUI.
     */
    std::vector<Eigen::MatrixXd> R_array_bt;

    /** @brief Virtual destructor. */
    ~TRexDAResult() override = default;
};

/**
 * @brief Dependency-aware T-Rex selector (T-Rex+DA): variable selection for
 *        dependent variables that aims to control the FDR.
 *
 * @details
 *  Inherits from TRexSelector. The selector inserts a dependency-aware deflation
 *  step between the aggregation of the random experiments and the FDP estimation,
 *  through the hooks of the base class.
 *  For BT, NN and PRIOR_GROUPS the calibration is performed over a 3D grid
 *  (T_stop x V x rho_grid); for AR1/EQUI the standard 2D grid is used with modified
 *  phi_T / Phi values.
 *
 *  Reference threshold (BT, NN and PRIOR_GROUPS):
 *  ----------------------------------------------
 *  These methods evaluate every step on the whole grid of correlation thresholds
 *  (rho_grid). The L-loop and the T-loop read the FDP estimate at one of them, the
 *  reference threshold, which sits at three quarters of the grid: element 0.75 times
 *  its length counted from 1, a half rounded up (element 15 of the default 20). The
 *  1.x versions of the R package round a half to the even number and take one
 *  element lower for the grid lengths 6, 14, 22, 30 and so on. The selection then
 *  searches all cells of stopping time, voting level and threshold, and rho_thresh
 *  is the threshold of the cell it takes.
 *  get_FDP_hat_mat(), get_Phi_mat() and get_Phi_prime() therefore hold the values at the
 *  reference threshold, while get_R_mat(), the voting threshold and the selection
 *  belong to rho_thresh. The values at every threshold are in FDP_hat_array_bt,
 *  Phi_array_bt and R_array_bt of the result, whose FDP_hat_mat and Phi_mat are
 *  empty for these methods.
 *
 *  FDR limitation (BT, NN and PRIOR_GROUPS):
 *  -----------------------------------------
 *  At a very high correlation within the groups (about 0.9 and above) and with no
 *  independent ("white") predictors, the selector can exceed the target FDR,
 *  because the true signal and its collinear shadows become statistically
 *  exchangeable. This is inherent to the method, and it also appears in the 1.x
 *  versions of the R package. A greedy solver (TOMP) lowers the excess slightly in
 *  such designs and does not remove it.
 *
 *  Greedy solvers and the exchangeable-tie band:
 *  ---------------------------------------------
 *  A greedy solver (TOMP, TOOLS, TGP, TACGP, TMP, TNCGMP, TAFS) picks the top candidate
 *  of a correlated cluster deterministically, which removes the spread of occurrences
 *  within the cluster that the penalty relies on. This class therefore runs a greedy
 *  solver with the exchangeable-tie band at DA_EXCH_TIE_ALPHA = 0.25 when the base
 *  control leaves solver_params.exch_tie_alpha at its default of -1. A value of 0
 *  switches the band off, and a positive value sets its width. The path solvers and the
 *  stepwise and stagewise solvers ignore the band.
 *  Evidence: a Monte Carlo study on AR(1) designs (1,000 runs per setting, target FDR
 *  0.2, method AR1, November 2026). At a correlation of 0.9 each of the seven greedy
 *  solvers had an FDR of 0.21 to 0.27 without the band and of 0.13 to 0.17 with it, at
 *  a true positive rate lower by 0.07 to 0.13. At correlations up to 0.8 the target held
 *  without the band as well. The study shows the control up to a correlation of 0.9. At
 *  0.95 the target no longer held (500 runs per setting), with an FDR of up to 0.23 for
 *  the path solver TLARS and of up to 0.30 for TOMP with the band.
 *
 *  Penalty of the last step (a deliberate deviation from the papers):
 *  ------------------------------------------------------------------
 *  The dependency-aware relative occurrences of variable j at step t of the T-loop are
 *  Phi^DA_t(j) = Psi(j) * Phi_t(j), with the penalty factor
 *  Psi(j) = 1 / (2 - min |Phi(j) - Phi(j')|) over the variables j' that j is compared with
 *  (its group, its window or all other variables), and Psi(j) = 1/2 for an empty group.
 *
 *  Read literally, the papers below recompute the factor at every step, Psi_t from Phi_t.
 *  This class takes the factor of the last step T of the evaluated path, Psi_T from Phi_T,
 *  and applies it to every step t = 1, ..., T. It does so for all five methods.
 *
 *  Reason: the FDP estimator sums over the increments Phi^DA_t(j) - Phi^DA_(t-1)(j) and is
 *  a count of expected false discoveries only while no increment is negative. One factor
 *  per variable keeps the non-negative increments of Phi_t non-negative. A factor per step
 *  does not, because the factor of a variable changes from step to step. The estimator then
 *  leaves its range, Phi' exceeds 1 and is capped, the variable counts as a certain true
 *  discovery and the FDP estimate is too small.
 *
 *  Evidence: a Monte Carlo comparison of both constructions for all methods (1,000 runs per
 *  setting, block, AR(1) and independent designs, T-LARS, November 2026).
 *  - FDR: the per-step penalty exceeded a target of 0.1 with NN, 0.15 on an independent
 *    design and 0.13 on a block design, where the last-step penalty gave 0.00 and 0.03.
 *    No setting had the last-step penalty above the target and the per-step penalty below.
 *  - Power: the per-step penalty selected more variables only where its estimator was out
 *    of range, and the gain vanished once its history was made monotone. On AR(1) designs
 *    the last-step penalty had the higher TPR, by 0.01 to 0.02.
 *  - Range: Phi' was capped in 1 % to 27 % of the evaluations with the per-step penalty
 *    and in at most 0.01 % with the last-step penalty.
 *
 *  AR1 and EQUI used the per-step penalty up to C++ 1.0.0, R 2.0.1 and Python 1.0.0, as
 *  the 1.x versions of the R package do. BT, NN and PRIOR_GROUPS have always used the
 *  last step, in those versions as well. Do not move a method to a penalty per step, or
 *  add a clamp to Phi', without repeating that comparison (HISTORY.md, 2026-11-13).
 *
 *  References:
 *  -----------
 *   J. Machkour, M. Muma, and D. P. Palomar, "High-dimensional false discovery rate control for dependent
 *     variables," Signal Process., vol. 234, Art. no. 109990, 2025, doi: 10.1016/j.sigpro.2025.109990.
 *   J. Machkour, D. P. Palomar, and M. Muma, "FDR-controlled portfolio optimization for sparse financial
 *     index tracking," in Proc. IEEE Int. Conf. Acoust., Speech, Signal Process. (ICASSP), 2025, pp. 1–5,
 *     doi: 10.1109/ICASSP49660.2025.10890629.
 *   J. Machkour, M. Muma, and D. P. Palomar, "FDR-controlled sparse index tracking with autoregressive stock
 *     dependency models," in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2024, pp. 2662–2666,
 *     doi: 10.23919/EUSIPCO63174.2024.10715329.
 *   J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
 *     high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
 *     Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
 */
class TRexDASelector : public tc::TRexSelector {

public:

    // ============================================================
    // Result Structure
    // ============================================================

    /** @brief Old name of TRexDAResult.
     *  @deprecated Use TRexDAResult. */
    using DASelectionResult [[deprecated("Use TRexDAResult")]] = TRexDAResult;


    // ============================================================
    // Constructor / Destructor
    // ============================================================

    /**
     * @brief Construct a TRexDASelector.
     *
     * @param X             Feature matrix (n x p) — Eigen::Map, not copied.
     * @param y             Response vector (n x 1) — Eigen::Map, copied internally.
     * @param da_control    Control parameters: the target FDR level `tFDR`, the base
     *                      settings, the DA-specific ones, the `seed` and the output
     *                      `verbose`. T-Rex+DA puts no restriction on the L-loop
     *                      strategy and runs every solver but TIENET, TIENET_AUG
     *                      and TIKNET, which need the data of T-Rex+GVS and
     *                      T-Rex+Tikhonov. One field is resolved: an
     *                      exchangeable-tie band left to the selector
     *                      (solver_params.exch_tie_alpha = -1, the default) runs
     *                      with DA_EXCH_TIE_ALPHA.
     *
     * @throws std::invalid_argument for a value of the control out of range, as
     *         the base selector and before X is standardized.
     */
    TRexDASelector(
        Eigen::Map<Eigen::MatrixXd>& X,
        Eigen::Map<Eigen::VectorXd>& y,
        TRexDAControl da_control = TRexDAControl()
    );

    /**
     * @brief The released form, which takes the target, the seed and the
     *        output as arguments.
     * @deprecated Use TRexDASelector(X, y, da_control) with the fields tFDR, seed and
     *             verbose of the control. The arguments of the call overwrite
     *             these fields of a copy of da_control, and a seed or an output
     *             that the call leaves out keeps the value of the control.
     * @tparam Target An arithmetic type, so that TRexDASelector(X, y, {}) takes the
     *         form with the control.
     */
    template <class Target, std::enable_if_t<std::is_arithmetic_v<Target>, int> = 0>
    [[deprecated("Use TRexDASelector(X, y, da_control) with da_control.tFDR, .seed and .verbose")]]
    TRexDASelector(Eigen::Map<Eigen::MatrixXd>& X,
                   Eigen::Map<Eigen::VectorXd>& y,
                   Target tFDR,
                   TRexDAControl da_control = TRexDAControl(),
                   std::optional<int> seed = std::nullopt,
                   std::optional<bool> verbose = std::nullopt)
        : TRexDASelector(X, y, tc::control_with_arguments(std::move(da_control), static_cast<double>(tFDR),
                                                          seed, verbose))
    {
    }

    /** @brief Virtual destructor. */
    ~TRexDASelector() override = default;

    /** @brief Deleted copy constructor. */
    TRexDASelector(const TRexDASelector&) = delete;

    /** @brief Deleted copy assignment operator. */
    TRexDASelector& operator=(const TRexDASelector&) = delete;

    /** @brief Deleted move constructor. */
    TRexDASelector(TRexDASelector&&) = delete;

    /** @brief Deleted move assignment operator. */
    TRexDASelector& operator=(TRexDASelector&&) = delete;


    // ============================================================
    // Main Method
    // ============================================================

    /**
     * @brief Retrieve the full DA result from the last select() call.
     *
     * @details `select()` itself is inherited from `TRexSelector`; DA plugs
     * in via the variant hooks `on_select_begin()` (dependency-structure
     * setup), `evaluate_step()` (deflation), the accumulator overrides, and
     * `finalize_selection_result()` (DA selection + result widening).
     *
     * @return Const reference to TRexDAResult.
     */
    const TRexDAResult& get_result() const noexcept { return da_result_; }

    // The getters below read one field of get_result() each. Before select() they give its defaults.

    /** @brief Dependency-aware method of the last run, PRIOR_GROUPS when prior groups were supplied. */
    DAMethod get_da_method_used() const noexcept { return da_result_.da_method_used; }

    /** @brief Correlation coefficient of AR1 and EQUI in the last run: the supplied value or the
     *  estimate from the data. 0 for the other methods and before a run. */
    double get_corr_coef_used() const noexcept { return da_result_.corr_coef_used; }

    /** @brief Grid of correlation thresholds of BT, NN and PRIOR_GROUPS, empty for AR1 and EQUI. */
    const Eigen::VectorXd& get_rho_grid() const noexcept { return da_result_.rho_grid; }

    /** @brief Correlation threshold of the selected cell of the calibration grid, -2 for AR1 and
     *  EQUI and when no cell meets the target. */
    double get_rho_thresh() const noexcept { return da_result_.rho_thresh; }

    /** @brief FDP estimates of BT, NN and PRIOR_GROUPS, one matrix per correlation threshold. */
    const std::vector<Eigen::MatrixXd>& get_FDP_hat_array_bt() const noexcept {
        return da_result_.FDP_hat_array_bt;
    }

    /** @brief Dependency-aware relative occurrences of BT, NN and PRIOR_GROUPS, one matrix per
     *  correlation threshold. */
    const std::vector<Eigen::MatrixXd>& get_Phi_array_bt() const noexcept { return da_result_.Phi_array_bt; }

    /** @brief Numbers of selected variables of BT, NN and PRIOR_GROUPS, one matrix per correlation
     *  threshold. */
    const std::vector<Eigen::MatrixXd>& get_R_array_bt() const noexcept { return da_result_.R_array_bt; }


protected:

    // ============================================================
    // DA Data Members
    // ============================================================

    /** @brief Control as passed. The base settings of the run are read from trex_control_
     *  of the base class, which holds them resolved. */
    TRexDAControl da_control_;

    /** @brief Precomputed neighborhood / correlation structure. */
    DASetupResult da_setup_;

    /** @brief Full DA result from the last select() call. */
    TRexDAResult da_result_;


    // ============================================================
    // Per-step side state (populated by evaluate_step override)
    // ============================================================

    /** @brief BT-style snapshot from the most recent evaluate_step call:
     *  deflated Phi per rho level (p x rho_grid_len). Empty for non-BT.
     */
    Eigen::MatrixXd Phi_bt_last_;

    /** @brief BT-style snapshot from the most recent evaluate_step call:
     *  Phi_prime per rho level (p x rho_grid_len). Empty for non-BT.
     */
    Eigen::MatrixXd Phi_prime_bt_last_;

    /** @brief BT-style snapshot from the most recent evaluate_step call:
     *  FDP estimates per rho level (v_len x rho_grid_len). Empty for non-BT.
     */
    Eigen::MatrixXd FDP_hat_bt_last_;

    /** @brief Canonical Phi_prime from the most recent evaluate_step call.
     *  For BT-style this is the column at opt_point_bt; for non-BT this is
     *  the standard 1D Phi_prime computed on the deflated phi_T_mat.
     */
    Eigen::VectorXd Phi_prime_last_;

    // ============================================================
    // BT-style T-loop accumulators (rho_grid_len matrices each)
    // ============================================================

    /** @brief BT-style accumulator: phi_acc_bt_[r] = (capacity x p) of
     *  deflated Phi rows over the T-loop. Allocated only when use_bt_style.
     */
    std::vector<Eigen::MatrixXd> phi_acc_bt_;

    /** @brief BT-style accumulator: fdp_acc_bt_[r] = (capacity x v_len) of
     *  FDP rows over the T-loop. Allocated only when use_bt_style.
     */
    std::vector<Eigen::MatrixXd> fdp_acc_bt_;


    // ============================================================
    // Hook overrides — lifecycle, per-step body, accumulator management
    // ============================================================

    /**
     * @brief Override: build the dependency structure before the L-loop.
     *
     * @details Runs `setup_da()` (clustering / correlation estimation) and
     *  prints the method banner. Called by the inherited `select()` after
     *  the voting-grid setup.
     */
    void on_select_begin() override;

    /**
     * @brief Override: DA variable selection, result widening, and
     *        `Phi_prime_` correction.
     *
     * @details Replaces the base 2D selection with `select_variables_bt()`
     *  for BT-style methods (the base `selected_variables()` result computed
     *  on the canonical opt-rho channel is discarded), re-runs the base 2D
     *  selection semantics for AR1/EQUI on the deflated accumulators, and
     *  overwrites the raw `Phi_prime_` the base pipeline computed with the
     *  deflated one from the last `evaluate_step()`. Populates `da_result_`
     *  and returns the base-sliced result; cleanup and X denormalization
     *  remain with the inherited `select()`.
     */
    tc::TRexResult finalize_selection_result(tc::TRexResult&& base_result) override;

    /**
     * @brief Override: nothing at this point. The cell of this class is known only in
     *        finalize_selection_result(), which runs the jackknife on the deflated estimate.
     */
    void run_FDP_hat_jackknife(tc::TRexResult& result) override;

    /**
     * @brief Jackknife of the deflated FDP estimate at the selected cell over the K random experiments.
     *
     * @details The cell is (v_thresh, T_star), and the rho level of the selection for the methods with
     *  a rho grid. Every leave-one-out history is deflated anew by da_correct(), while the deflated
     *  occurrences of the full run hold the selection. Sets mean_FDP_hat and sd_FDP_hat of the
     *  selector and of the result of this class.
     */
    void jackknife_selected_cell();

    /**
     * @brief Override: run experiment, apply DA deflation, compute FDP.
     *
     * @details
     *  BT-style: stashes full 2D matrices (Phi_bt_last_,
     *  Phi_prime_bt_last_, FDP_hat_bt_last_) and writes the column at
     *  `opt_point_bt` into the canonical view (Phi, Phi_prime, FDP_hat).
     *  Non-BT: writes deflated 1D channel into the view.
     *
     *  Always caches `Phi_prime_last_` for later result assembly.
     */
    StepView evaluate_step(std::size_t num_dummies,
                          std::size_t T_stop,
                          bool use_warm_start,
                          er::ExperimentStrategy strategy,
                          std::size_t seed_factor,
                          std::size_t existing_on_disk) override;

    /** @brief Override: also allocate BT accumulators when use_bt_style. */
    void init_T_accumulators(std::size_t capacity, std::size_t v_len) override;

    /** @brief Override: also grow BT accumulators in lock-step. */
    void grow_T_accumulators(std::size_t old_capacity,
                           std::size_t new_capacity) override;

    /** @brief Override: also append BT rows from Phi_bt_last_ /
     *  FDP_hat_bt_last_ for every rho level. */
    void append_T_row(Eigen::Index row_idx, const StepView& view) override;

    /** @brief Override: also trim BT accumulators. */
    void trim_T_accumulators(Eigen::Index n_rows) override;


    // ============================================================
    // DA Setup — Neighborhood / Correlation Dispatch
    // ============================================================

    /**
     * @brief Build the dependency structure from X (once, before the loops).
     *
     * Dispatches to:
     *  - setup_da_prior_groups() if prior_groups is non-empty.
     *  - setup_da_bt()          for DAMethod::BT.
     *  - setup_da_nn()          for DAMethod::NN.
     *  - setup_da_ar1()         for DAMethod::AR1.
     *  - setup_da_equi()        for DAMethod::EQUI.
     */
    void setup_da();

    /** @brief DA-Setup 1: constrained sub-clustering within user-supplied
     *  prior groups. The finest common refinement of all prior_groups levels
     *  constrains the dendrogram (no merges across group boundaries); HAC
     *  runs per group, the rho grid is pooled from the within-group merge
     *  heights (plus the rho = 1 singleton anchor), and gr_j_list holds the
     *  per-rho tight neighborhoods obtained by cutting each group's
     *  dendrogram — never the raw prior groups themselves.
     */
    void setup_da_prior_groups();

    /** @brief DA-Setup 2: dendrogram-based clustering on |cor(X)|. */
    void setup_da_bt();

    /** @brief DA-Setup 3: nearest-neighbor correlation threshold sweep. */
    void setup_da_nn();

    /** @brief DA-Setup 4: AR(1) model — estimate ρ and compute window κ. */
    void setup_da_ar1();

    /** @brief DA-Setup 5: equicorrelation — estimate ρ̄. */
    void setup_da_equi();


    // ============================================================
    // DA Correction
    // ============================================================

    /**
     * @brief Apply the dependency-aware deflation to experiment results.
     *
     * @details The penalty is computed once from `Phi`, the relative occurrences
     *  of the last step, and deflates every column of `phi_T_mat` (see the
     *  class documentation, "Penalty of the last step").
     *
     * @param phi_T_mat Relative occurrence matrix (p x T_stop).
     * @param Phi       Relative occurrence vector at T_stop (p x 1), the last
     *                  column of `phi_T_mat`.
     * @param T_stop    Current stopping time.
     * @param only_level BT-style only: deflate this rho level alone (the jackknife reads one level).
     *                  The other levels keep an empty history and NaN in Phi_bt. Default: every level.
     *
     * @return DACorrectionResult with deflated values.
     */
    DACorrectionResult da_correct(
        const Eigen::MatrixXd& phi_T_mat,
        const Eigen::VectorXd& Phi,
        std::size_t T_stop,
        std::optional<std::size_t> only_level = std::nullopt) const;


    // ============================================================
    // FDP Computation for BT-style
    // ============================================================

    /**
     * @brief Compute Phi_prime and FDP_hat across the rho_grid for BT-style methods.
     *
     * @param da_corr   DA correction result (contains phi_T_array_bt, Phi_bt).
     * @param num_dummies Number of dummy variables used.
     *
     * @return Pair of (Phi_prime_bt, FDP_hat_bt) where each is a matrix (p x rho_grid_len)
     *         and (V_len x rho_grid_len), respectively.
     */
    std::pair<Eigen::MatrixXd, Eigen::MatrixXd> compute_FDP_bt(
        const DACorrectionResult& da_corr,
        std::size_t num_dummies) const;


    // ============================================================
    // Variable Selection for BT-style
    // ============================================================

    /**
     * @brief Select variables over the 3D grid (T, V, rho_grid) for BT-style methods.
     *
     * @param FDP_hat_array_bt  FDP estimates: one (T_stop x V_len) matrix per rho level.
     * @param Phi_array_bt      Deflated Phi: one (T_stop x p) matrix per rho level.
     * @param voting_grid       Voting grid V.
     * @param rho_grid          Correlation-level grid.
     * @param T_stop            Stopping time.
     *
     * @return TRexDAResult with selected variables, thresholds, and R_array.
     */
    TRexDAResult select_variables_bt(
        const std::vector<Eigen::MatrixXd>& FDP_hat_array_bt,
        const std::vector<Eigen::MatrixXd>& Phi_array_bt,
        const Eigen::VectorXd& voting_grid,
        const Eigen::VectorXd& rho_grid,
        std::size_t T_stop) const;


    // ============================================================
    // Correlation Estimation Helpers
    // ============================================================

    /** @brief Whether the coefficient is estimated: `corr_coef` is the
     *  sentinel AUTO_ESTIMATE_CORRELATION, or it lies outside [-1, 1], which
     *  also prints a warning.
     */
    bool estimates_corr() const;

    /** @brief Estimate AR(1) coefficient from X via row-wise Yule-Walker. */
    double estimate_ar1_corr() const;

    /** @brief Estimate mean pairwise correlation from X. */
    double estimate_equi_corr() const;




    // ============================================================
    // Clustering Dispatch Helper
    // ============================================================

    /**
     * @brief Run hierarchical clustering with the configured linkage method.
     *
     * @return Sorted merge matrix (p-1 merge steps).
     */
    std::vector<hac::MergeStep> run_clustering() const;

    /**
     * @brief Run hierarchical clustering on a column subset of X with the
     *  configured linkage method (correlation distance).
     *
     * @param cols Global column indices forming the subset (size m >= 2).
     *
     * @return Sorted merge matrix (m-1 merge steps) over LOCAL indices
     *  0..m-1 in the order of @p cols.
     */
    std::vector<hac::MergeStep> cluster_columns(
        const std::vector<Eigen::Index>& cols) const;

// -----------------------------------------------------------------------
}; /* End of class TRexDASelector */

// ===================================================================================
} /* End of namespace trex::trex_selector_methods::ad::trex_da */
// ===================================================================================

#endif /* TREX_SELECTOR_METHODS_TREX_DA_HPP */
