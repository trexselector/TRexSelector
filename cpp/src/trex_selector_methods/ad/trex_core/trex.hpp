// ===================================================================================
// trex.hpp
// ===================================================================================
#ifndef TREX_SELECTOR_METHODS_TREX_CORE_HPP
#define TREX_SELECTOR_METHODS_TREX_CORE_HPP
// ===================================================================================
/**
 * @file trex.hpp
 *
 * @brief T-Rex Selector, a variable selection method that aims to control the FDR.
 */
// ===================================================================================

// std includes
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <type_traits>
#include <utility>

// Eigen includes
#include <Eigen/Dense>

// OpenMP compatibility layer
#include <utils/number_text.hpp>
#include <utils/fp_classify/fp_classify.hpp>
#include <utils/openmp/utils_openmp.hpp>

// TRex includes
#include <trex_selector_methods/ad/trex_utils/trex_data_normalizer.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_solver_dispatch.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_warm_start_manager.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_memmap_manager.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_dummy_generator.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_experiment_runner.hpp>
#include <trex_selector_methods/trex_utils/trex_fdp_jackknife.hpp>

// Dummy generation distribution type
#include <utils/datageneration/utils_dummygen.hpp>

// ===================================================================================

// Embedded into namespace trex::trex_selector_methods::ad::trex_core
namespace trex::trex_selector_methods::ad::trex_core {

// Namespace alias
namespace dn = trex::trex_selector_methods::ad::utils::data_normalizer;
namespace dg = trex::trex_selector_methods::ad::utils::dummy_generator;
namespace wsm = trex::trex_selector_methods::ad::utils::warm_start_manager;
namespace mm = trex::trex_selector_methods::ad::utils::memmap_manager;
namespace disp = trex::trex_selector_methods::ad::utils::solver_dispatch;
namespace er = trex::trex_selector_methods::ad::utils::experiment_runner;
namespace fj = trex::trex_selector_methods::utils::fdp_jackknife;
namespace dummygen = trex::utils::datageneration::dummygen;

// ===================================================================================
// Constants
// ===================================================================================

/**
 * @brief Sentinel value for "estimate this correlation coefficient from X".
 *
 * @details A value outside [−1, 1], which no correlation coefficient takes.
 */
inline constexpr double AUTO_ESTIMATE_CORRELATION = -2.0;

/**
 * @brief Whether a solver is greedy (non-equiangular forward selection).
 *
 * @details Greedy solvers tend to run into a noise trap in the T-loop: they
 *          keep admitting variables until the maximum number of dummies is
 *          selected instead of terminating. The path solvers are free of this
 *          behavior: TLARS, TLASSO, TENET, TENET_AUG, TIENET, TIENET_AUG
 *          and TIKNET. Every other solver
 *          counts as greedy: TSTEPWISE, TSTAGEWISE, TOMP, TGP, TACGP, TMP,
 *          TNCGMP, TOOLS and TAFS. Used to resolve the AUTO default of
 *          TRexControl::tloop_stagnation_stop and for the
 *          corresponding validation warning.
 */
inline constexpr bool is_greedy_solver(
    trex::trex_selector_methods::ad::utils::solver_dispatch::TSolverType st) noexcept
{
    namespace sdx = trex::trex_selector_methods::ad::utils::solver_dispatch;
    switch (st) {
        case sdx::TSolverType::TLARS:
        case sdx::TSolverType::TLASSO:
        case sdx::TSolverType::TENET:
        case sdx::TSolverType::TENET_AUG:
        case sdx::TSolverType::TIENET:
        case sdx::TSolverType::TIENET_AUG:
        case sdx::TSolverType::TIKNET:
            return false;
        default:
            return true;
    }
}

// ===================================================================================
// Enums & Control Structures
// ===================================================================================

/**
 * @brief L-loop calibration strategies.
 *
 * @details Two orthogonal axes:
 *  - Dummy source: fresh INDEPENDENT draws per experiment (SKIPL / STANDARD /
 *    HCONCAT / SEEDED) vs one shared base matrix whose rows are permuted per
 *    experiment (PERMUTATION / PERMUTATION_SEEDED).
 *  - Storage: STORED strategies keep matrices in the DummyGenerator for the
 *    whole run; the SEEDED strategies re-derive everything from the seed at
 *    each step (zero persistent state). SEEDED is the storage-free twin of
 *    STANDARD: the same (k, L step) keys, so the two draw bit-identical
 *    dummies for the same seed. PERMUTATION_SEEDED is the storage-free twin
 *    of PERMUTATION (prefix-stable base, derive_block_seed64 l_tag = 0).
 */
enum class LLoopStrategy {
    SKIPL,                 // Stored, one-shot: fixed dummies = max_dummy_multiplier * p.
    STANDARD,              // Stored, fresh dummies at each L-loop iteration (default).
    HCONCAT,               // Stored, the matrices grow by p columns per L step (faster, nearly the same FDR).
    PERMUTATION,           // Stored base dummy matrix + deterministic row permutations per k.
    PERMUTATION_SEEDED,  // Seed-derived base + row permutations per k; nothing stored.
    SEEDED               // STANDARD's draws re-derived per k and L step; nothing stored.
};

/**
 * @brief The name of an L-loop strategy, as an error text prints it.
 * @param strategy The strategy.
 * @return The name of the enumerator, "unknown" for a value outside the enumeration.
 */
inline const char* lloop_strategy_name(LLoopStrategy strategy) noexcept {
    switch (strategy) {
        case LLoopStrategy::SKIPL:              return "SKIPL";
        case LLoopStrategy::STANDARD:           return "STANDARD";
        case LLoopStrategy::HCONCAT:            return "HCONCAT";
        case LLoopStrategy::PERMUTATION:        return "PERMUTATION";
        case LLoopStrategy::PERMUTATION_SEEDED: return "PERMUTATION_SEEDED";
        case LLoopStrategy::SEEDED:             return "SEEDED";
    }
    return "unknown";
}


/**
 * @brief Control of the T-Rex selector: the target FDR level, the algorithmic
 *        settings, the seed and the output. Every selector takes its data and
 *        one control, which derives from this one.
 */
struct TRexControl {

    // ====================================
    // Target
    // ====================================

    /** @brief Target FDR level in [0, 1] (default: 0.1). T-Rex+Screening
     *  estimates the FDR and does not use it. */
    double tFDR = 0.1;

    // ====================================
    // Experiment Configuration
    // ====================================

    /** @brief Number of random experiments (default: 20, at least 2). */
    std::size_t K = 20;

    /** @brief Maximum number of dummy variables as a multiple of p (default: 10). */
    std::size_t max_dummy_multiplier = 10;

    /** @brief If true, limit T_stop to ceiling(n/2) (default: true). If false,
     *  the T-loop can run up to the number of dummies. */
    bool use_max_T_stop = true;

    /** @brief Reference voting level of the L-loop (default: 0.75, in [0, 1]).
     *  The L-loop raises L until the FDP estimate at the largest voting level
     *  that does not exceed opt_thresh is at or below tFDR. */
    double opt_thresh = 0.75;

    // ===================================
    // Dummy Generation
    // ===================================

    /** @brief Distribution for generating dummies (default: Normal). */
    dummygen::DummyDistribution dummy_distribution = dummygen::DummyDistribution::normal();

    // ===================================
    // L-Loop Strategy
    // ===================================

    /** @brief Strategy for L-loop calibration (default: STANDARD).
     *
     *  STANDARD draws a fresh set of dummies at every L-loop iteration, as
     *  the 1.x versions do (random_experiments / add_dummies_GVS). HCONCAT
     *  keeps the dummies of the earlier iterations and appends p columns per
     *  iteration, which is faster. The two gave nearly the same FDR in simulations
     *  and can select differently. LLoopStrategy lists the other strategies.
     */
    LLoopStrategy lloop_strategy = LLoopStrategy::STANDARD;

    // ==================================
    // T-Loop Early Stopping
    // ==================================

    /** @brief T-loop early stopping when the selection stagnates.
     *
     *  Tri-state: std::nullopt (default, "auto") resolves by solver family in
     *  the TRexSelector constructor. It is off for the path solvers (TLARS,
     *  TLASSO, TENET, TENET_AUG, TIENET, TIENET_AUG and TIKNET), which
     *  terminate on their own, as in the
     *  1.x versions and the T-Rex paper, neither of which has a stagnation
     *  stop. It is on for the greedy solvers (TSTEPWISE, TSTAGEWISE, TOMP,
     *  TGP, TACGP, TMP, TNCGMP, TOOLS, TAFS), which otherwise run into a
     *  noise trap and select until the maximum number of dummies is reached.
     *  Set an explicit true/false to override.
     */
    std::optional<bool> tloop_stagnation_stop = std::nullopt;

    /** @brief Number of T steps in a row without a growing selection that
     *  ends the T-loop under the stagnation stop (default: 5, at least 1).
     *  The selection is counted at the highest voting level whose FDP
     *  estimate does not exceed tFDR.
     */
    std::size_t tloop_max_stagnant_steps = 5;

    // =================================
    // Threads: one owner of the cores at a time
    // =================================

    /** @brief Run the K random experiments in parallel (default: false, the
     *  experiments run in sequence). Inside a parallel K-loop every solver
     *  runs serially; nested teams are never formed. The lean L-loop
     *  strategies (SEEDED, PERMUTATION, PERMUTATION_SEEDED) always run their
     *  experiments in sequence. */
    bool parallel_rnd_experiments = false;

    /** @brief Threads of the parallel K-loop (default: 1, at least 1); the
     *  count is capped at K. Ignored while parallel_rnd_experiments is
     *  false. */
    int max_outer_threads = 1;

    /** @brief Thread budget of the solvers' own regions, passed as
     *  TSolverOptions::n_threads (default: 1, serial; at least 1). Live when
     *  the experiments run in sequence; inside a parallel K-loop the solvers
     *  stay serial whatever the budget says. */
    int max_inner_threads = 1;

    /** @brief Validate the two thread options: a value below 1 throws
     *  std::invalid_argument.
     *  @param selector Name of the selector that reads the control, the
     *  prefix of the text. */
    void check_thread_options(const char* selector = "TRexSelector") const {
        auto check = [selector](int value, const char* name) {
            if (value < 1) {
                throw std::invalid_argument(
                    std::string(selector) + ": " + name + " must be >= 1. Got: " + std::to_string(value));
            }
        };
        check(max_outer_threads, "max_outer_threads");
        check(max_inner_threads, "max_inner_threads");
    }

    /** @brief Validate the two thread options (a value below 1 throws) and
     *  cap the outer count at K. The selector constructor calls it on its
     *  copy of the control.
     *  @param selector Name of the selector, as in check_thread_options(). */
    void resolve_thread_options(const char* selector = "TRexSelector") {
        check_thread_options(selector);
        // compared in std::size_t: a K beyond the range of int must not wrap in a cast
        if (K > 0 && K < static_cast<std::size_t>(max_outer_threads)) {
            max_outer_threads = static_cast<int>(K);
        }
    }

    // ===================================
    // Memory-Mapping
    // ===================================

    /** @brief Keep the dummy matrices in memory-mapped files instead of in
     *  memory (default: false). */
    bool use_memory_mapping = false;

    // ===================================
    // Solver Configuration
    // ===================================

    /** @brief Solver of the random experiments (default: TLARS). The plain selector takes every
     *  solver of TSolverType but three: TIENET and TIENET_AUG run in the T-Rex+GVS selector with
     *  `GVSType::IEN` alone, and TIKNET runs in the T-Rex+Tikhonov selector alone. The other
     *  selectors refuse the three at construction. */
    disp::TSolverType solver_type = disp::TSolverType::TLARS;

    /** @brief Bundled hyperparameters for all solver algorithms. */
    disp::TSolverParams solver_params{};

    // ===================================
    // Data Scaling
    // ===================================

    /** @brief Working-design convention. ScalingMode::L2 (default) centers X
     *  and y and divides each column of X by its L2 norm; ScalingMode::ZSCORE
     *  centers and divides by the sample SD (n-1) to unit variance (glmnet
     *  `standardize=TRUE` convention). For the plain LASSO path the two are
     *  equivalent (uniform column rescaling), but they differ for the
     *  Elastic-Net ridge term — see TRexGVSSelector. ScalingMode::NONE leaves
     *  X and y exactly as supplied (no centering, no scaling): the caller
     *  pre-centers and pre-scales as the model demands, or supplies an
     *  intercept-free dictionary (steering, Vandermonde, Fourier atoms). The
     *  dummies keep the unit-L2 standard, so a NONE design should be
     *  unit-L2-commensurate; a design pre-normalized with
     *  data_normalizer::center_and_l2_normalize_X / center_y selects under NONE
     *  with `precentered = true` exactly what the raw design selects under L2.
     *  Non-finite entries and dead columns are rejected in every mode
     *  (std::invalid_argument). L2 and ZSCORE standardize X in place and
     *  restore it, so a memory-mapped X needs AccessMode::READ_WRITE. NONE
     *  writes nothing into X, so AccessMode::READ_ONLY serves
     *  (data_normalizer::writes_design()). */
    dn::ScalingMode scaling_mode = dn::ScalingMode::L2;

    /** @brief Under ScalingMode::NONE: the caller centered X and y. The
     *  solvers then count the intercept, so the active set is capped at n - 1
     *  as under L2 and ZSCORE, where the selector centers X and y itself and
     *  this field has no effect. Default false: X and y as supplied, for
     *  example a dictionary whose columns must not be centered. */
    bool precentered = false;

    // ===================================
    // Seed and Output
    // ===================================

    /** @brief Random seed (default: -1). A seed >= 0 makes the run
     *  deterministic and reproducible: the same seed draws the same dummies.
     *  A negative seed draws them from the hardware entropy source, and the
     *  run is not reproducible bit by bit. A Monte Carlo study gives every
     *  trial a seed of its own, or uses -1. */
    int seed = -1;

    /** @brief Print progress (default: true), one line at a time to std::cout. R writes the lines to its
     *  console and Python to sys.stdout. */
    bool verbose = true;

};

/** @brief A copy of a control with the target of a call of the released form
 *  written into it, and the seed and the output where the call gives them. A
 *  seed or an output that the call leaves out keeps the value of the control.
 *  The deprecated constructors take this way to the constructor of the
 *  control. */
template <class Control>
Control control_with_arguments(Control control, double tFDR, std::optional<int> seed,
                               std::optional<bool> verbose)
{
    control.tFDR = tFDR;
    if (seed) control.seed = *seed;
    if (verbose) control.verbose = *verbose;
    return control;
}

/** @brief True for a derived control: a control that derives from Base without being Base, such as
 *  TRexGVSControl for TRexControl. A derived control belongs to its own selector, and the selector of Base
 *  would drop its fields, so the constructors and the GVS rule refuse it. */
template <class Control, class Base>
inline constexpr bool is_derived_control_v =
    std::is_base_of_v<Base, std::decay_t<Control>> && !std::is_same_v<std::decay_t<Control>, Base>;

/** @brief Old name of TRexControl.
 *  @deprecated Use TRexControl. */
using TRexControlParameter [[deprecated("Use TRexControl")]] = TRexControl;

/**
 * @brief Checks the fields of a base control that need no data: the two thread options, tFDR, K, the
 *        dummy multiplier, the optimization threshold, the stagnation count and the solver parameters.
 *
 * @details Every selector calls it at construction, also the two that build their inner selectors
 *          inside select() (T-Rex+SPCA and the biobank screening). T-Rex+GVS, T-Rex+SPCA and
 *          T-Rex+Tikhonov pass a base part whose `solver_params.lambda2` holds its default, because they
 *          read the `lambda2` of their own control.
 *
 * @param trex_control The control, or the base part of a derived control.
 * @param selector Name of the selector that was built, the prefix of the text.
 *
 * @throws std::invalid_argument for a value out of range.
 */
void validate_trex_control(const TRexControl& trex_control, const char* selector = "TRexSelector");

/**
 * @brief Refuses a solver that needs the data of another selector: TIENET and TIENET_AUG need the
 *        group assignment of T-Rex+GVS, and TIKNET needs the penalty matrix of T-Rex+Tikhonov.
 *
 * @details The base selector, T-Rex+DA, T-Rex+Screening and the biobank screening call it at
 *          construction.
 *
 * @param solver_type The solver of the control.
 * @param selector Name of the selector, the prefix of the text.
 *
 * @throws std::invalid_argument for one of the three solvers.
 */
void refuse_foreign_solver(disp::TSolverType solver_type, const char* selector);

/**
 * @brief Checks that the lambda2 of a T-Rex+GVS or T-Rex+Tikhonov control is finite.
 *
 * @tparam Control A control with the field lambda2.
 * @param control The control.
 * @param selector Name of the selector, the prefix of the text.
 *
 * @throws std::invalid_argument for NaN and infinity.
 */
template <class Control>
void validate_lambda2_value(const Control& control, const char* selector)
{
    // A value >= 0 is used as it is, a negative one is the sentinel of the rules. NaN and infinity are neither.
    if (!std::isfinite(control.lambda2)) {
        throw std::invalid_argument(
            std::string(selector) + ": lambda2 must be finite. A value >= 0 is used as it is, a negative value "
            "lets lambda2_method choose it. Got: " + ::trex::utils::text::number(control.lambda2));
    }
}

/**
 * @brief Checks the sizes of the cross-validation that chooses lambda2, for the controls of T-Rex+GVS and
 *        T-Rex+Tikhonov.
 *
 * @details The selectors call it at construction when a cross-validation rule will run, so the error does
 *          not come from the tuner in the middle of select().
 *
 * @tparam Control A control with the fields cv_n_folds, cv_n_lambda, cv_n_lambda2 and cv_n_lambda1.
 * @param control The control.
 * @param n Number of observations.
 * @param two_grids True for the rules CV_1SE_IEN_CCD and CV_MIN_IEN_CCD, which read cv_n_lambda2 and
 *        cv_n_lambda1. The other rules read cv_n_lambda.
 * @param selector Name of the selector, the prefix of the text.
 *
 * @throws std::invalid_argument for a size out of range.
 */
template <class Control>
void validate_lambda2_cv_sizes(const Control& control, std::size_t n, bool two_grids, const char* selector)
{
    const std::string who = std::string(selector) + ": ";
    const int folds = control.cv_n_folds;
    if (folds < 2 || static_cast<std::size_t>(folds) > n) {
        throw std::invalid_argument(who + "cv_n_folds must be in [2, n]. Got: cv_n_folds = " +
                                    std::to_string(folds) + ", n = " + std::to_string(n));
    }
    if (two_grids && (control.cv_n_lambda2 < 1 || control.cv_n_lambda1 < 1)) {
        throw std::invalid_argument(
            who + "cv_n_lambda2 and cv_n_lambda1 must be >= 1 for the rules CV_1SE_IEN_CCD and CV_MIN_IEN_CCD. "
            "Got: cv_n_lambda2 = " + std::to_string(control.cv_n_lambda2) + ", cv_n_lambda1 = " +
            std::to_string(control.cv_n_lambda1));
    }
    if (!two_grids && control.cv_n_lambda < 1) {
        throw std::invalid_argument(
            who + "cv_n_lambda must be >= 1 for the rule of lambda2_method. Got: "
            + std::to_string(control.cv_n_lambda));
    }
}


// ===================================================================================
// TRexSelector
// ===================================================================================

/** @brief The index list of a 0/1 selection vector: the positions of its ones, in rising order. */
inline std::vector<std::size_t> selected_indices_of(const Eigen::VectorXi& selected_var) {
    std::vector<std::size_t> indices;
    for (Eigen::Index j = 0; j < selected_var.size(); ++j) {
        if (selected_var(j) == 1) indices.push_back(static_cast<std::size_t>(j));
    }
    return indices;
}

/** @brief Result from variable selection. Before select() the vectors and matrices are empty and the
 *  numbers are 0, for the selector and for the selectors that derive from it. mean_FDP_hat and
 *  sd_FDP_hat are NaN before select() and in the selectors that do not compute them. Test them
 *  with trex::utils::fp_classify::isnan(), which also works in a unit compiled with fast-math. */
struct TRexResult {

    /** @brief Binary support vector (0/1, length p). */
    Eigen::VectorXi selected_var;

    /** @brief Indices of the selected variables (0-based, rising): the positions of the ones of
     *  selected_var. */
    std::vector<std::size_t> selected_indices;

    /** @brief Voting threshold applied to Phi to obtain the selection. */
    double v_thresh = 0.0;

    /** @brief Number of selected variables per stopping time (rows) and
     *  voting level (columns), (T_stop - 1) × v_len. The stopping time
     *  T_stop is not part of it. One row for T_stop = 1. */
    Eigen::MatrixXd R_mat;

    /** @brief Stopping time T_stop: the number of included dummies at
     *  which the T-loop stopped, so the random experiments ran until
     *  T_stop dummies were included. For T_stop > 1 it is not the
     *  stopping time of the selection, which is T_star. */
    std::size_t T_stop = 0;

    /** @brief Stopping time T* of the selection: the selected variables
     *  are those whose relative occurrence at T_star dummies exceeds
     *  v_thresh. It is the stopping time of the cell (v*, T*) that the
     *  calibration picks, between 1 and max(T_stop - 1, 1), mostly
     *  T_stop - 1 and sometimes an earlier one (see select()). 0 when no
     *  cell satisfies the FDP constraint: the selection is then empty and
     *  v_thresh is 1. */
    std::size_t T_star = 0;

    /** @brief Total number of dummy variables used (L · p). */
    std::size_t num_dummies = 0;

    /** @brief Dummy multiplier L determined by the L-loop. */
    std::size_t dummy_multiplier_L = 0;

    /** @brief Estimated FDP per stopping time (rows) and voting level
     *  (columns), T_stop × v_len. */
    Eigen::MatrixXd FDP_hat_mat;

    /** @brief Relative occurrences of the variables over the K random
     *  experiments per stopping time (rows), T_stop × p. */
    Eigen::MatrixXd Phi_mat;

    /** @brief Calibrated relative occurrences Phi' that enter the FDP
     *  estimate (p × 1), at most 1 and possibly negative. */
    Eigen::VectorXd Phi_prime;

    /** @brief Voting levels 0.5, 0.5 + 1/K, ... up to the last level below 1
     *  (1 - 1/K for an even K). */
    Eigen::VectorXd voting_grid;

    /** @brief Mean of the FDP estimate of the selection over the K random experiments: the mean of
     *  the K jackknife pseudo-values at the cell (v_thresh, T_star), cut to [0, 1]. Each pseudo-value
     *  leaves one experiment out and keeps the selection of the run. 0 for an empty selection. It is
     *  no part of the selection rule and can lie above tFDR. */
    double mean_FDP_hat = trex::utils::fp_classify::quiet_nan();

    /** @brief Standard error of the FDP estimate of the selection with respect to the K random
     *  experiments: the standard deviation of the pseudo-values over sqrt(K). It describes the
     *  influence of the dummies on the estimate and carries no confidence level. It rests on K - 1
     *  degrees of freedom. Under the permutation strategies of the L-loop the experiments share
     *  one base matrix, and it covers the permutations only. It is 0 when no left-out experiment
     *  moves the estimate, also for a selection that is not empty. */
    double sd_FDP_hat = trex::utils::fp_classify::quiet_nan();

    virtual ~TRexResult() = default;
};

/**
 * @brief T-Rex Selector, a variable selection method that aims to control the FDR.
 *
 * @details
 *  Base class implementing the T-Rex algorithm.
 *  Supports in-memory and memory-mapped data via Eigen::Map.
 *  Base class of the selectors
 *  - T-Rex+DA (TRexDASelector)
 *  - T-Rex+GVS (TRexGVSSelector)
 *  - T-Rex+Screening (TRexScreeningSelector)
 *  - T-Rex+Tikhonov (TRexTikhonovSelector)
 *
 *  T-Rex+SPCA (TRexSPCASelector) and the biobank screening (TRexBiobankScreeningSelector) run
 *  selectors of these classes.
 *
 *  Key design:
 *    - Does not own X (p >> n, too large to copy).
 *    - Normalizes X in-place and restores it, copies y and centers the copy.
 *    - Delegates dummy generation, solver dispatch, warm-start management,
 *      memory mapping, and experiment coordination to helper modules.
 *    - select() returns TRexResult with all key outputs.
 *
 *  References:
 *  -----------
 *   J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
 *     high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
 *     Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
 */
class TRexSelector {
protected:

    // ============================================================
    // Data Members — Input Data
    // ============================================================

    /** @brief Non-owning pointer to design matrix X (n x p). */
    Eigen::Map<Eigen::MatrixXd>* X_;

    /** @brief Owned response vector y (n x 1). */
    Eigen::VectorXd y_{};

    /** @brief Number of observations. */
    const std::size_t n_;

    /** @brief Number of features. */
    const std::size_t p_;

    // ============================================================
    // Data Members — Configuration
    // ============================================================

    /** @brief Name of the selector that was built, the prefix of the texts
     *  of the base checks. */
    const std::string selector_name_;

    /** @brief Target FDR level (TRexControl::tFDR). */
    const double tFDR_;

    /** @brief The control, with the defaults resolved. */
    const TRexControl trex_control_;

    /** @brief Random seed (TRexControl::seed). */
    const int seed_;

    /** @brief Verbose output flag (TRexControl::verbose). */
    const bool verbose_;

    /** @brief Numerical tolerance.
     *  @note  Initialized to 0 here; the constructor always overwrites this
     *         with `solver_params.tol` (default 1e-6), which it refuses
     *         unless it is positive and finite. */
    double eps_{0.0};

    // ============================================================
    // Data Members — Normalization (via trex_data_normalizer)
    // ============================================================

    /** @brief Normalization parameters for X and y. */
    dn::NormalizationParams norm_params_;

    /** @brief Tracks whether X is currently in normalized state.
     *  It guards against double denormalization (select() + destructor).
     */
    bool X_is_normalized_{false};

    /** @brief True after restore() or a failed run gave X back: the
     *  selector's normalized view is gone and a run must refuse. */
    bool released_{false};

    /** @brief True from the start of the first run. A selector runs once. */
    bool has_run_{false};

    /** @brief Entry of a run. Throws std::logic_error if X was given back
     *  before (restore(), a failed run) or if the selector has run already,
     *  and marks the selector as run. Every run calls it first: select() of
     *  the base and of the variants, and a variant's own run. */
    void begin_run();

    /** @brief Scope guard of the select() implementations: an exception that
     *  leaves the scope gives X back (original scale, claim released) and
     *  retires the selector, so the caller's design never stays standardized
     *  after an error. */
    class GiveXBackOnError {
    public:
        explicit GiveXBackOnError(TRexSelector& selector) noexcept
            : selector_(selector), pending_(std::uncaught_exceptions()) {}
        ~GiveXBackOnError() {
            if (std::uncaught_exceptions() > pending_) { selector_.give_X_back_after_error(); }
        }
        GiveXBackOnError(const GiveXBackOnError&) = delete;
        GiveXBackOnError& operator=(const GiveXBackOnError&) = delete;

    private:
        TRexSelector& selector_;
        int pending_;
    };

    /** @brief What GiveXBackOnError runs: restore X and retire the selector.
     *  Never throws, the destructor stays the last line of defense. */
    void give_X_back_after_error() noexcept;

    /** @brief Restore X to its original scale and release the shared-buffer
     *  claim. Idempotent (no-op if X is already denormalized). Subclasses that
     *  restore X at the end of their own select() override must call this
     *  instead of denormalizing directly, so the buffer claim is released. */
    void denormalize_and_release_X();

    // ============================================================
    // Data Members — Results
    // ============================================================

    /** @brief Binary support vector (0/1). */
    Eigen::VectorXi selected_var_;

    /** @brief Indices of selected variables. */
    std::vector<std::size_t> selected_indices_;

    /** @brief Stopping time at which the T-loop stopped (TRexResult::T_stop). */
    std::size_t T_stop_{0};

    /** @brief Stopping time of the selection (TRexResult::T_star). */
    std::size_t T_star_{0};

    /** @brief Number of dummy variables used. */
    std::size_t num_dummies_{0};

    /** @brief Voting grid used. */
    Eigen::VectorXd voting_grid_;

    /** @brief Voting threshold. */
    double v_thresh_{0.0};

    /** @brief Estimated FDP matrix. */
    Eigen::MatrixXd FDP_hat_mat_;

    /** @brief Relative occurrence matrix. */
    Eigen::MatrixXd Phi_mat_;

    /** @brief Numbers of selected variables (see TRexResult::R_mat). */
    Eigen::MatrixXd R_mat_;

    /** @brief Adjusted relative occurrences (p x 1). */
    Eigen::VectorXd Phi_prime_;

    /** @brief Mean of the jackknife pseudo-values of the FDP estimate (TRexResult::mean_FDP_hat). */
    double mean_FDP_hat_{trex::utils::fp_classify::quiet_nan()};

    /** @brief Standard error of the FDP estimate over the experiments (TRexResult::sd_FDP_hat). */
    double sd_FDP_hat_{trex::utils::fp_classify::quiet_nan()};

    /** @brief Optimization point for dummy calibration. */
    std::size_t opt_point_;

    /** @brief Deflated Phi (length p) from the last L-loop `evaluate_step`.
     *
     *  Captured at the end of the L-loop so that the T-loop seed row (T = 1)
     *  carries the *deflated* Phi rather than the raw experiment Phi. For the
     *  base (non-deflating) selector this equals `exp_results.Phi`; for
     *  dependency-aware variants it is the deflated calibration-level Phi,
     *  as the seed row `Phi_mat <- matrix(Phi, nrow = 1)` of the 1.x versions. */
    Eigen::VectorXd lloop_last_Phi_;

    /** @brief Current dummy multiplier in L-loop. */
    std::size_t dummy_multiplier_L_{0};

    /** @brief Cached base seed for the PERMUTATION L-loop strategy.
     *
     *  Resolved once in the constructor so that `prepare_dummies_for_L_step`
     *  observes the same value across every L-iteration regardless of
     *  whether `seed_ >= 0` (deterministic) or `seed_ < 0` (random_device).
     *  64-bit to stay in the collision-free seeding pipeline (mix_seed64).
     */
    std::uint64_t permutation_base_seed_{0};

    // ============================================================
    // Helper Module Members
    // ============================================================

    /** @brief Dummy generation (all strategies). */
    dg::DummyGenerator dummy_gen_;

    /** @brief Warm-start management (in-memory or serialized). */
    wsm::WarmStartManager warm_start_mgr_;

    /** @brief Memory-mapped D file management (nullptr if not used). */
    std::unique_ptr<mm::MemmapManager> memmap_mgr_;

    /** @brief Experiment coordination (K-experiment loop). */
    std::unique_ptr<er::ExperimentRunner> experiment_runner_;


public:

    // ============================================================
    // Result Structure
    // ============================================================

    /** @brief Old name of TRexResult.
     *  @deprecated Use TRexResult. */
    using SelectionResult [[deprecated("Use TRexResult")]] = TRexResult;


    // ============================================================
    // Constructor / Destructor
    // ============================================================

    /**
     * @brief Construct a TRexSelector object.
     *
     * @param X Design matrix (n x p) — Eigen::Map, not copied.
     * @param y Response vector (n x 1) — Eigen::Map, copied internally.
     * @param trex_control The control: the target FDR level `tFDR`, the
     *        algorithmic settings, the `seed` and the output `verbose`. The
     *        selector keeps a copy.
     *
     * @throws std::invalid_argument for a control value out of range, a
     *         solver of another selector (TIENET, TIENET_AUG, TIKNET), a
     *         response of the wrong length, a non-finite entry of X or y, or a
     *         dead column of X.
     * @throws std::logic_error if another live selector or solver holds X.
     */
    TRexSelector(Eigen::Map<Eigen::MatrixXd>& X,
                 Eigen::Map<Eigen::VectorXd>& y,
                 TRexControl trex_control = TRexControl());

    /**
     * @brief Refuses a derived control when the program compiles: TRexGVSControl, for example, belongs to
     *        TRexGVSSelector, and this selector would drop its own fields. A selector that derives from
     *        TRexSelector passes the base part of its control with a cast to `const TRexControl&`.
     * @tparam Control A control that derives from TRexControl.
     */
    template <class Control, std::enable_if_t<is_derived_control_v<Control, TRexControl>, int> = 0>
    TRexSelector(Eigen::Map<Eigen::MatrixXd>& X, Eigen::Map<Eigen::VectorXd>& y, const Control& control)
        : TRexSelector(X, y, static_cast<const TRexControl&>(control))
    {
        static_assert(!is_derived_control_v<Control, TRexControl>,
                      "TRexSelector takes a TRexControl. A derived control, such as TRexGVSControl, belongs to its "
                      "own selector, such as TRexGVSSelector. A selector that derives from TRexSelector passes the "
                      "base part with static_cast<const TRexControl&>(control).");
    }

    /**
     * @brief The released form, which takes the target, the seed and the
     *        output as arguments.
     * @deprecated Use TRexSelector(X, y, trex_control) with the fields tFDR, seed and
     *             verbose of the control. The arguments of the call overwrite
     *             these fields of a copy of trex_control, and a seed or an output
     *             that the call leaves out keeps the value of the control.
     * @tparam Target An arithmetic type, so that TRexSelector(X, y, {}) takes the
     *         form with the control.
     */
    template <class Target, std::enable_if_t<std::is_arithmetic_v<Target>, int> = 0>
    [[deprecated("Use TRexSelector(X, y, trex_control) with trex_control.tFDR, .seed and .verbose")]]
    TRexSelector(Eigen::Map<Eigen::MatrixXd>& X,
                 Eigen::Map<Eigen::VectorXd>& y,
                 Target tFDR,
                 TRexControl trex_control = TRexControl(),
                 std::optional<int> seed = std::nullopt,
                 std::optional<bool> verbose = std::nullopt)
        : TRexSelector(X, y, control_with_arguments(std::move(trex_control), static_cast<double>(tFDR),
                                                    seed, verbose))
    {
    }

    /**
     * @brief Refuses a derived control in the released form as well, with the text of the form with the
     *        control.
     * @tparam Target An arithmetic type.
     * @tparam Control A control that derives from TRexControl.
     */
    template <class Target, class Control,
              std::enable_if_t<std::is_arithmetic_v<Target> && is_derived_control_v<Control, TRexControl>, int> = 0>
    TRexSelector(Eigen::Map<Eigen::MatrixXd>& X, Eigen::Map<Eigen::VectorXd>& y, Target, const Control& control,
                 std::optional<int> = std::nullopt, std::optional<bool> = std::nullopt)
        : TRexSelector(X, y, control)
    {
    }

    /** @brief Virtual destructor. */
    virtual ~TRexSelector();

    /** @brief Delete copy constructor */
    TRexSelector(const TRexSelector&) = delete;

    /** @brief Delete copy assignment operator. */
    TRexSelector& operator=(const TRexSelector&) = delete;

    /** @brief Delete move constructor. */
    TRexSelector(TRexSelector&&) = delete;

    /** @brief Delete move assignment operator. */
    TRexSelector& operator=(TRexSelector&&) = delete;


    // ============================================================
    // Main Method
    // ============================================================

    /**
     * @brief Run T-Rex selection algorithm.
     *
     * @details A selector runs once. select() gives X back when it ends, so
     *  a second call throws std::logic_error instead of running on a design
     *  that is no longer standardized: construct a new selector to run
     *  again. The results of the run stay readable.
     *
     *  The T-loop raises the stopping time until the FDP estimate at the
     *  highest voting level exceeds tFDR, or until its bound or the
     *  stagnation stop ends it, and T_stop is where it stopped.
     *  The selection is the cell with the largest number of selected
     *  variables among the stopping times 1 to T_stop - 1 (the stopping time
     *  1 for T_stop = 1) and the voting levels whose FDP estimate does not
     *  exceed tFDR. Among equal counts the highest voting level wins, then
     *  the latest stopping time. The voting level of that cell is v_thresh
     *  and its stopping time is T_star, which is therefore below T_stop,
     *  mostly by one and sometimes by more. When no cell satisfies the
     *  constraint the selection is empty, v_thresh is 1 and T_star is 0.
     *
     *  After the selection a jackknife over the K random experiments gives
     *  mean_FDP_hat and sd_FDP_hat: each experiment is left out once, and the
     *  FDP estimate of the selected cell is formed again from the others with
     *  the selection held. The step reads the outcomes of the experiments and
     *  changes no other result.
     *
     *  A select() that ends with an exception gives X back at once (original
     *  scale, claim released) and retires the selector as well.
     *
     * @return TRexResult containing selected variables and
     *         diagnostics.
     */
    virtual TRexResult select();

    /**
     * @brief Whether select() can still run. A selector runs once.
     *
     * @return True before a run. False after select(), also one that ended with an exception, and after
     *         restore() gave X back. For T-Rex+Tikhonov also false after run_pilot_only().
     */
    bool can_select() const noexcept { return !released_ && !has_run_; }

    /**
     * @brief The result of the run, as select() returned it.
     *
     * @details The result is assembled from the state of the selector at
     *  every call, so no second copy of the matrices stays in the selector.
     *  Keep the returned object when it is read more than once. Before
     *  select() the matrices are empty, T_stop and T_star are 0, and
     *  mean_FDP_hat and sd_FDP_hat are NaN. The
     *  function is not virtual: a derived selector hides it with a
     *  get_result() that returns its own result type.
     *
     * @return TRexResult with the selected variables and the diagnostics.
     */
    TRexResult get_result() const;

    /**
     * @brief Give X back before select(): undo the in-place normalization
     *        applied at construction and release the buffer claim.
     *
     * @details The constructor normalizes X in place; select() restores it
     *          on return and the destructor restores it as a safety net. A
     *          caller who constructs a selector and decides not to run it can
     *          hand X back right away with restore() instead of waiting for
     *          the destructor (in R and Python: the garbage collector).
     *          Idempotent; a no-op after select(). A restored selector cannot
     *          run: select() throws, construct a new one.
     */
    void restore();


    // ============================================================
    // Public Getters — Configuration
    // ============================================================

    /** @brief Get target FDR level. */
    double get_tFDR() const noexcept { return tFDR_; }

    /** @brief Get number of random experiments K. */
    std::size_t get_K() const noexcept { return trex_control_.K; }

    /** @brief Get the cap of the dummy multiplier (max_dummy_multiplier): the
     *  L-loop adds dummies up to this multiple of p. The value is a multiplier,
     *  not a number of dummies. */
    std::size_t get_max_dummy_multiplier() const noexcept { return trex_control_.max_dummy_multiplier; }

    /** @brief Check whether the bound on the stopping time is on
     *  (use_max_T_stop): the T-loop then ends at ceiling(n/2) at the latest.
     *  The value is a flag, not a stopping time. */
    bool get_use_max_T_stop() const noexcept { return trex_control_.use_max_T_stop; }

    /** @brief Check if stagnation check is enabled (AUTO is resolved by
     *  solver family in the constructor, so this is always definite). */
    bool get_tloop_stagnation_stop() const noexcept {
        return trex_control_.tloop_stagnation_stop.value_or(false);
    }

    // ============================================================
    // Public Getters — Normalization
    // ============================================================

    /** @brief Get means of the design matrix columns (zeros under ScalingMode::NONE). */
    const Eigen::VectorXd& get_X_means() const noexcept { return norm_params_.X_means; }

    /** @brief Get the scale divisors of the design matrix columns: the L2
     *  norms of the centered columns under ScalingMode::L2, the sample
     *  standard deviations under ZSCORE, ones under NONE. */
    const Eigen::VectorXd& get_X_scales() const noexcept { return norm_params_.X_scales; }

    /** @brief Get mean of the response vector (0 under ScalingMode::NONE). */
    double get_y_mean() const noexcept { return norm_params_.y_mean; }

    // ============================================================
    // Public Getters — Results
    // ============================================================

    /** @brief Get selected variables as a binary vector. */
    const Eigen::VectorXi& get_selected_var() const noexcept { return selected_var_; }

    /** @brief Get indices of selected variables. */
    const std::vector<std::size_t>& get_selected_indices() const noexcept {
        return selected_indices_; }

    /** @brief Get number of selected variables. */
    std::size_t get_num_selected() const noexcept { return selected_indices_.size(); }

    /** @brief Number of dummies used by the last select() (the L-loop's calibration). */
    std::size_t get_num_dummies() const noexcept { return num_dummies_; }

    /** @brief Get the stopping time T_stop at which the T-loop stopped. The
     *  selection is taken from an earlier one, get_T_star(). */
    std::size_t get_T_stop() const noexcept { return T_stop_; }

    /** @brief Get the stopping time T* of the selection (TRexResult::T_star):
     *  the selected variables are those whose relative occurrence at T_star
     *  dummies exceeds the voting threshold. 0 before select() and when no
     *  cell satisfies the FDP constraint. */
    std::size_t get_T_star() const noexcept { return T_star_; }

    /** @brief Get the voting levels 0.5, 0.5 + 1/K, ... up to the last level
     *  below 1 (1 - 1/K for an even K). */
    const Eigen::VectorXd& get_voting_grid() const noexcept { return voting_grid_; }

    /** @brief Get voting threshold. */
    double get_v_thresh() const noexcept { return v_thresh_; }

    /** @brief Get FDP hat matrix. */
    const Eigen::MatrixXd& get_FDP_hat_mat() const noexcept { return FDP_hat_mat_; }

    /** @brief Get Phi matrix. */
    const Eigen::MatrixXd& get_Phi_mat() const noexcept { return Phi_mat_; }

    /** @brief Get the numbers of selected variables (TRexResult::R_mat). */
    const Eigen::MatrixXd& get_R_mat() const noexcept { return R_mat_; }

    /** @brief Get Phi prime vector. */
    const Eigen::VectorXd& get_Phi_prime() const noexcept { return Phi_prime_; }

    /** @brief Get the mean of the FDP estimate of the selection over the K random experiments
     *  (TRexResult::mean_FDP_hat). NaN before select() and in a selector that does not compute it. */
    double get_mean_FDP_hat() const noexcept { return mean_FDP_hat_; }

    /** @brief Get the standard error of the FDP estimate of the selection with respect to the K
     *  random experiments (TRexResult::sd_FDP_hat). NaN as get_mean_FDP_hat(). */
    double get_sd_FDP_hat() const noexcept { return sd_FDP_hat_; }

    /** @brief Get dummy multiplier L. */
    std::size_t get_dummy_multiplier_L() const noexcept { return dummy_multiplier_L_; }

protected:

    // ============================================================
    // Constructor of the derived selectors
    // ============================================================

    /** @brief The checks of a derived selector. They get the resolved base
     *  control, n and p. */
    using DerivedCheck = std::function<void(const TRexControl&, std::size_t, std::size_t)>;

    /**
     * @brief Construct the base of a derived selector.
     *
     * @details `derived_check` runs behind the checks of the base and before
     *          X is claimed and standardized, so a refusal of a derived
     *          selector leaves X untouched. It runs while the derived object
     *          is under construction and must not call its member functions.
     *
     * @param X Design matrix (n x p).
     * @param y Response vector (n x 1).
     * @param trex_control The base part of the control of the derived selector.
     * @param derived_check The checks of the derived selector, empty for none.
     * @param selector Name of the selector that is built. The checks of the
     *        base carry it in front of their texts.
     */
    TRexSelector(Eigen::Map<Eigen::MatrixXd>& X,
                 Eigen::Map<Eigen::VectorXd>& y,
                 TRexControl trex_control,
                 const DerivedCheck& derived_check,
                 const char* selector);

    // ============================================================
    // Core T-Rex Computation — Voting & FDP
    // ============================================================

    /** @brief Generate the voting levels 0.5, 0.5 + 1/K, ... up to the last
     *  level below 1 for the configured number of random experiments K. */
    Eigen::VectorXd create_voting_grid() const;

    /** @brief The same grid for an arbitrary number of experiments K (a
     *  sub-run with fewer experiments, e.g. a lambda2 pilot, aggregates
     *  its Phi at resolution 1/K and needs the matching grid). */
    Eigen::VectorXd create_voting_grid(std::size_t K) const;

    /**
     * @brief Set optimization point.
     *
     * @param v_len Length of the voting grid.
     * @param threshold Voting threshold to determine optimization point (default: 0.75).
     */
    void set_percent_opt_point(std::size_t v_len, double threshold = 0.75);

    /**
     * @brief Compute Phi_prime (calibration parameter).
     *
     * @param phi_T_mat T x p matrix of relative occurrences.
     * @param Phi p x 1 vector of relative occurrences at T_stop.
     * @param num_dummies Number of dummy variables used (for scaling).
     *
     * @return Phi-prime vector (p x 1) for use in FDP estimation.
     */
    Eigen::VectorXd compute_Phi_prime(
        const Eigen::MatrixXd& phi_T_mat,
        const Eigen::VectorXd& Phi,
        std::size_t num_dummies) const;

    /**
     * @brief Compute FDP estimates for voting grid.
     *
     * @param voting_grid Voting grid vector.
     * @param Phi p x 1 vector of relative occurrences at T_stop.
     * @param Phi_prime p x 1 vector of calibrated occurrences.
     * @return FDP estimates for each voting threshold.
     */
    Eigen::VectorXd compute_FDP_hat(
        const Eigen::VectorXd& voting_grid,
        const Eigen::VectorXd& Phi,
        const Eigen::VectorXd& Phi_prime) const;

    /**
     * @brief Select variables, aiming to control the FDR at the target.
     *
     * @param FDP_hat_mat Matrix of FDP estimates.
     * @param Phi_mat Matrix of relative occurrences.
     * @param voting_grid Voting grid vector.
     * @param T_stop Stopping time.
     * @param drop_last_row Drop the last T-row when T_stop > 1 (default, the
     *        convention of the 1.x versions for the main run). After an exit
     *        by the FDP rule that row is the step that broke the rule. After
     *        an exit at T_max or by the stagnation stop it is a feasible step
     *        and is dropped all the same, which mirrors the 1.x versions. A
     *        run over a FIXED T budget, such as a lambda2 pilot, passes
     *        false: none of its rows is a boundary step.
     *
     * @return Selection result containing selected variables and related information.
     */
    TRexResult selected_variables(
        const Eigen::MatrixXd& FDP_hat_mat,
        const Eigen::MatrixXd& Phi_mat,
        const Eigen::VectorXd& voting_grid,
        std::size_t T_stop,
        bool drop_last_row = true) const;

    /**
     * @brief The T-Rex selection rule applied to ONE runner result: builds
     *        the (T x p) Phi and (T x v) FDP-hat accumulators row by row
     *        from `phi_T_mat` (T = its number of columns) with
     *        compute_Phi_prime() / compute_FDP_hat(), then selected_variables().
     *
     * @details The path to T dummies has every shorter path as a prefix, so
     *   `phi_T_mat.leftCols(t + 1)` is what a run stopped at t + 1 dummies
     *   would return, and row t of the accumulators equals the main T-loop's
     *   row t. Used by the lambda2 pilot of the Tikhonov selector; a GVS
     *   pilot would call it the same way.
     *
     * @param phi_T_mat   p x T relative-occurrence matrix of one runner call.
     * @param num_dummies Number of dummies that run used (Phi-prime scaling).
     * @param voting_grid The voting grid matching the run's number of experiments.
     * @param drop_last_row Forwarded to selected_variables().
     */
    TRexResult select_from_Phi_T(
        const Eigen::MatrixXd& phi_T_mat,
        std::size_t num_dummies,
        const Eigen::VectorXd& voting_grid,
        bool drop_last_row) const;


    // ============================================================
    // Per-Iteration Step + Accumulator Hooks (overridable)
    // ============================================================

    /**
     * @brief Per-L-iteration dummy-preparation context.
     *
     * @details
     *  Passed to `prepare_dummies_for_L_step()` once per L-loop iteration. The
     *  hook is expected to populate / refresh whatever per-experiment dummy
     *  state the subsequent `evaluate_step()` call will consume, and to write
     *  back `existing_on_disk` for HCONCAT memmap accounting.
     */
    struct LStepContext {
        /** Current dummy multiplier (1-based; equals max_dummy_multiplier
         *  for the SKIPL one-shot path). */
        std::size_t L_iter = 1;

        /** Total number of dummy columns this iteration (`L_iter * p_`). */
        std::size_t num_dummies = 0;

        /** Active L-loop strategy. */
        LLoopStrategy strategy = LLoopStrategy::STANDARD;

        /** Output: number of dummy columns already persisted on disk.
         *  Used by the HCONCAT memmap path to skip rewriting prefix
         *  columns; set to 0 by all other strategies. */
        std::size_t existing_on_disk = 0;
    };

    /**
     * @brief Lifecycle hook fired once at the start of `select()`, after
     *        voting-grid setup and before the L-loop.
     *
     * @details
     *  Default base implementation: no-op. Subclasses may override to perform
     *  one-shot setup (e.g. precomputing cluster structure) that the L-loop
     *  / T-loop drivers depend on.
     */
    virtual void on_select_begin();

    /** @brief Old name of on_select_begin(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use on_select_begin(). */
    [[deprecated("Use on_select_begin()")]]
    virtual void onSelectBegin() final { return on_select_begin(); }

    /**
     * @brief Per-L-iteration dummy-preparation hook.
     *
     * @details
     *  Default base implementation: dispatches on `ctx.strategy` and performs
     *  the canonical T-Rex dummy work via `dummy_gen_` (and invalidates
     *  `warm_start_mgr_` when fresh dummy data has been produced). Subclasses
     *  that bypass `dummy_gen_` (e.g. cluster-aware MVN draws in GVS) may
     *  override this hook to populate their own per-experiment dummy state
     *  while still inheriting the L-loop control flow.
     *
     *  Subclasses MUST set `ctx.existing_on_disk` to the appropriate value
     *  (typically 0 unless they explicitly implement an HCONCAT memmap
     *  variant).
     *
     * @param ctx Per-iteration context (input + output).
     */
    virtual void prepare_dummies_for_L_step(LStepContext& ctx);

    /** @brief Old name of prepare_dummies_for_L_step(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use prepare_dummies_for_L_step(). */
    [[deprecated("Use prepare_dummies_for_L_step()")]]
    virtual void prepareDummiesForLStep(LStepContext& ctx) final { return prepare_dummies_for_L_step(ctx); }

    /**
     * @brief Outcomes of the K random experiments of the last step, for the jackknife.
     *
     * @details Default: the records of the last call of the experiment runner. A selector with a
     *  K-loop of its own overrides it.
     *
     * @return records[k][t - 1], the original variables active in experiment k at t dummies.
     */
    virtual fj::ExperimentRecords take_experiment_records();

    /**
     * @brief Jackknife of the FDP estimate of the selected cell over the K random experiments.
     *
     * @details Called from `select()` after `store_results()`. It sets mean_FDP_hat and sd_FDP_hat
     *  of the selector and of `result` and changes nothing else. Default: the estimate of
     *  compute_Phi_prime() and compute_FDP_hat() at (v_thresh, T_star), with the relative
     *  occurrences of the full run held for the selection. A selector with another estimate
     *  overrides it.
     *
     * @param result The result of the run, which receives the two numbers.
     */
    virtual void run_FDP_hat_jackknife(TRexResult& result);

    /**
     * @brief Final result post-processing hook.
     *
     * @details
     *  Called from `select()` after `selected_variables()` and `store_results()`,
     *  but before warm-start / memmap cleanup and before X is denormalized.
     *  Subclasses may override to widen the returned object (e.g. into a
     *  derived result struct) and to perform variant-specific cleanup of
     *  any extra resources allocated in `on_select_begin()` or in the L-loop.
     *
     *  Default base implementation: returns `base_result` unchanged.
     *
     * @param base_result The base TRexResult produced by the standard pipeline.
     * @return The (possibly widened) TRexResult to return from `select()`.
     */
    virtual TRexResult finalize_selection_result(TRexResult&& base_result);

    /** @brief Old name of finalize_selection_result(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use finalize_selection_result(). */
    [[deprecated("Use finalize_selection_result()")]]
    virtual TRexResult finalizeSelectionResult(TRexResult&& base_result) final {
        return finalize_selection_result(std::move(base_result));
    }

    /**
     * @brief Bundle of per-step outputs shared by the L-loop and T-loop drivers.
     *
     * @details
     *  Subclasses (e.g. dependency-aware variants) override `evaluate_step` to
     *  inject extra processing — typically a deflation step — between the
     *  experiment runner and the FDP computation.
     *  They populate `FDP_hat` with the canonical 1D channel that the base
     *  drivers rely on for the L-loop reference-point guard, the T-loop
     *  edge guard, and stagnation tracking. Side data (e.g. per-rho 2D matrices)
     *  is stashed in subclass-private member state.
     */
    struct StepView {
        /** @brief Raw experiment-runner output (Phi, phi_T_mat, etc.). */
        er::ExperimentResults exp_results;

        /** @brief Canonical FDP estimates for the voting grid (length v_len). */
        Eigen::VectorXd FDP_hat;

        /** @brief Canonical Phi vector (length p). For DA-BT variants this is
         *  the deflated Phi at the calibration rho-level. */
        Eigen::VectorXd Phi;

        /** @brief Canonical Phi_prime vector (length p). */
        Eigen::VectorXd Phi_prime;
    };

    /**
     * @brief Run one experiment step and produce the canonical FDP/Phi view.
     *
     * @details
     *  Default base implementation: runs the experiment runner, computes
     *  `Phi_prime = compute_Phi_prime(...)` and `FDP_hat = compute_FDP_hat(...)`.
     *  Subclasses may override to insert a deflation step.
     *
     *  Subclasses MUST populate `view.FDP_hat`, `view.Phi`, and
     *  `view.Phi_prime` with vectors that the L-loop reference-point guard,
     *  the T-loop edge guard, and the base accumulator append logic can use.
     *
     * @param num_dummies        Number of dummies for this step.
     * @param T_stop             Stopping time for this step.
     * @param use_warm_start     Pass-through to the experiment runner.
     * @param strategy           Experiment strategy.
     * @param seed_factor        Seed factor for the runner config.
     * @param existing_on_disk   `existing_cols_on_disk` for HCONCAT memmap.
     * @return Populated StepView.
     */
    virtual StepView evaluate_step(
        std::size_t num_dummies,
        std::size_t T_stop,
        bool use_warm_start,
        er::ExperimentStrategy strategy,
        std::size_t seed_factor,
        std::size_t existing_on_disk);

    /** @brief Old name of evaluate_step(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use evaluate_step(). */
    [[deprecated("Use evaluate_step()")]]
    virtual StepView evaluateStep(std::size_t num_dummies,
                                  std::size_t T_stop,
                                  bool use_warm_start,
                                  er::ExperimentStrategy strategy,
                                  std::size_t seed_factor,
                                  std::size_t existing_on_disk) final {
        return evaluate_step(num_dummies, T_stop, use_warm_start, strategy, seed_factor, existing_on_disk);
    }

    /**
     * @brief Initialise T-loop accumulators with the given capacity.
     *
     * @details
     *  Default base: zero-initialises `Phi_mat_` (capacity x p) and
     *  `FDP_hat_mat_` (capacity x v_len). Subclasses may extend to allocate
     *  their own per-rho accumulators.
     */
    virtual void init_T_accumulators(std::size_t capacity, std::size_t v_len);

    /** @brief Old name of init_T_accumulators(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use init_T_accumulators(). */
    [[deprecated("Use init_T_accumulators()")]]
    virtual void initTAccumulators(std::size_t capacity, std::size_t v_len) final {
        return init_T_accumulators(capacity, v_len);
    }

    /**
     * @brief Grow T-loop accumulators to a larger capacity (capacity-doubling).
     *
     * @details
     *  Default base: `conservativeResize` on `Phi_mat_` / `FDP_hat_mat_` and
     *  zero the newly added bottom rows.
     */
    virtual void grow_T_accumulators(std::size_t old_capacity,
                                   std::size_t new_capacity);

    /** @brief Old name of grow_T_accumulators(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use grow_T_accumulators(). */
    [[deprecated("Use grow_T_accumulators()")]]
    virtual void growTAccumulators(std::size_t old_capacity, std::size_t new_capacity) final {
        return grow_T_accumulators(old_capacity, new_capacity);
    }

    /**
     * @brief Append the current step's row at the given index.
     *
     * @details
     *  Default base: writes `view.Phi` and `view.FDP_hat` into row `row_idx`
     *  of `Phi_mat_` and `FDP_hat_mat_`.
     */
    virtual void append_T_row(Eigen::Index row_idx, const StepView& view);

    /** @brief Old name of append_T_row(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use append_T_row(). */
    [[deprecated("Use append_T_row()")]]
    virtual void appendTRow(Eigen::Index row_idx, const StepView& view) final { return append_T_row(row_idx, view); }

    /**
     * @brief Trim T-loop accumulators to the actually populated rows.
     *
     * @details Default base: `conservativeResize` to `n_rows` rows.
     */
    virtual void trim_T_accumulators(Eigen::Index n_rows);

    /** @brief Old name of trim_T_accumulators(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use trim_T_accumulators(). */
    [[deprecated("Use trim_T_accumulators()")]]
    virtual void trimTAccumulators(Eigen::Index n_rows) final { return trim_T_accumulators(n_rows); }


    // ============================================================
    // L-Loop Calibration Strategies
    // ============================================================

    /**
     * @brief Dispatch L-loop strategy.
     *
     * @param FDP_hat Current FDP estimates (updated in-place).
     * @param exp_results Current experiment results (updated in-place).
     */
    void run_lloop(Eigen::VectorXd& FDP_hat, er::ExperimentResults& exp_results);

    /**
     * @brief Per-iteration policy context for the unified L-loop driver.
     *
     * Bundles the strategy enum, a flag telling the driver whether to forward
     * the current `dummy_multiplier_L_` as `seed_factor` (vs. fixed 0), and
     * the strategy-specific dummy-generation callable.
     */
    struct LLoopPolicyContext {
        /** Experiment strategy to forward to ExperimentRunnerConfig. */
        er::ExperimentStrategy strategy;
        /** If true, pass `dummy_multiplier_L_` as `seed_factor`; else 0. */
        bool seed_factor_uses_LL;
        /**
         * @brief Strategy-specific per-iteration dummy work.
         * @param LL Current value of `dummy_multiplier_L_` (1-based).
         * @param num_dummies `LL * p_` for this iteration.
         * @param existing_on_disk_out Output: columns already on memmap disk
         *        (used by HCONCAT for the runner config); set to 0 if N/A.
         *
         * Contract: the callable must perform any required calls on
         * `dummy_gen_` (e.g. `generate_and_store`, `expand_stored`,
         * `store_base_dummies`) and invoke `warm_start_mgr_.invalidate()`
         * whenever it mutates dummy data that previously cached solvers
         * depend on.
         */
        std::function<void(std::size_t LL,
                           std::size_t num_dummies,
                           std::size_t& existing_on_disk_out)> policy;
    };

    /**
     * @brief Unified L-loop calibration driver shared by the five looping
     *        strategies (STANDARD, HCONCAT, PERMUTATION, SEEDED,
     *        PERMUTATION_SEEDED).
     *
     * Implements the common while-loop skeleton:
     *   - guard `dummy_multiplier_L_ <= max_dummy_multiplier &&
     *           (FDP_hat empty || FDP_hat(opt_point_) > tFDR_)`,
     *   - compute `num_dummies_ = dummy_multiplier_L_ * p_`,
     *   - delegate strategy-specific dummy work to `ctx.policy`,
     *   - build runner config + run experiments,
     *   - update `Phi_prime` and `FDP_hat` via `compute_Phi_prime` /
     *     `compute_FDP_hat`,
     *   - increment `dummy_multiplier_L_`.
     *
     * @note SKIPL is intentionally NOT routed through this driver: it has no
     *       loop, performs a single shot with `num_dummies_ =
     *       max_dummy_multiplier * p_`, and never increments
     *       `dummy_multiplier_L_`.
     *
     * @param ctx Strategy policy context.
     * @param FDP_hat Current FDP estimates (updated in-place).
     * @param exp_results Current experiment results (updated in-place).
     */
    void run_lloop_calibration(const LLoopPolicyContext& ctx,
                             Eigen::VectorXd& FDP_hat,
                             er::ExperimentResults& exp_results);

    /**
     * @brief Run L-loop calibration using the SKIPL strategy.
     *
     * @param FDP_hat Current FDP estimates (updated in-place).
     * @param exp_results Current experiment results (updated in-place).
     */
    void run_lloop_calibration_skipl(Eigen::VectorXd& FDP_hat, er::ExperimentResults& exp_results);

    /**
     * @brief Run L-loop calibration using the STANDARD strategy.
     *
     * @param FDP_hat Current FDP estimates (updated in-place).
     * @param exp_results Current experiment results (updated in-place).
     */
    void run_lloop_calibration_standard(Eigen::VectorXd& FDP_hat, er::ExperimentResults& exp_results);

    /**
     * @brief Run L-loop calibration using the HCONCAT strategy.
     *
     * @param FDP_hat Current FDP estimates (updated in-place).
     * @param exp_results  Current experiment results (updated in-place).
     */
    void run_lloop_calibration_hconcat(Eigen::VectorXd& FDP_hat, er::ExperimentResults& exp_results);

    /**
     * @brief Run L-loop calibration using the PERMUTATION strategy.
     *
     * @param FDP_hat Current FDP estimates (updated in-place).
     * @param exp_results Current experiment results (updated in-place).
     */
    void run_lloop_calibration_permutation(Eigen::VectorXd& FDP_hat,
                                         er::ExperimentResults& exp_results);

    /**
     * @brief Run L-loop calibration using the SEEDED or the PERMUTATION_SEEDED strategy.
     *
     * @param FDP_hat Current FDP estimates (updated in-place).
     * @param exp_results Current experiment results (updated in-place).
     */
    void run_lloop_calibration_seeded(Eigen::VectorXd& FDP_hat, er::ExperimentResults& exp_results);


    // ============================================================
    // T-Loop Calibration
    // ============================================================

    /** @brief Run T-loop to determine stopping threshold T_stop.
     *
     * @param FDP_hat Current FDP estimates (updated in-place).
     * @param exp_results Current experiment results (updated in-place).
     */
    void run_tloop(Eigen::VectorXd& FDP_hat, er::ExperimentResults& exp_results);


    // ============================================================
    // Utilities
    // ============================================================

    /** @brief Validate the sizes of X and y, the response and the control,
     *  and give the warnings of the control. */
    void validate_trex_parameters() const;

    /**
    * @brief Print progress message (if verbose).
    *
    * @param message Message to print.
    */
    void print_progress(const std::string& message) const;

    /**  @brief Update selected_indices_ from selected_var_. */
    void update_selected_indices();

    /**
     * @brief Store results after selection.
     *
     * @param result Selection result to store. Its selected_indices are set from its selected_var.
     */
    void store_results(TRexResult& result);

    /**
     * @brief Build an ExperimentRunnerConfig from current TRex state.
     *
     * @param num_dummies Number of dummies for this iteration.
     * @param T_stop Stopping threshold.
     * @param use_warm_start Whether to use warm start.
     * @param strategy Experiment strategy.
     * @param seed_factor L-loop iteration multiplier for seed mixing (default: 0).
     * @param existing_cols_on_disk Columns already on disk for HCONCAT memmap path (default: 0).
     *
     * @note Virtual so selector variants can post-process the config
     *       (TRexTikhonovSelector injects its Tikhonov matrix and the
     *       CV-resolved lambda2).
     *
     * @return Populated ExperimentRunnerConfig.
     */
    virtual er::ExperimentRunnerConfig build_runner_config(
        std::size_t num_dummies,
        std::size_t T_stop,
        bool use_warm_start,
        er::ExperimentStrategy strategy,
        std::size_t seed_factor = 0,
        std::size_t existing_cols_on_disk = 0) const;

    /** @brief Old name of build_runner_config(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use build_runner_config(). */
    [[deprecated("Use build_runner_config()")]]
    virtual er::ExperimentRunnerConfig buildRunnerConfig(std::size_t num_dummies,
                                                         std::size_t T_stop,
                                                         bool use_warm_start,
                                                         er::ExperimentStrategy strategy,
                                                         std::size_t seed_factor = 0,
                                                         std::size_t existing_cols_on_disk = 0) const final {
        return build_runner_config(num_dummies, T_stop, use_warm_start, strategy, seed_factor, existing_cols_on_disk);
    }

// -----------------------------------------------------------------------
}; /* End of class TRexSelector */

// ===================================================================================
} /* End of namespace trex::trex_selector_methods::ad::trex_core */
// ===================================================================================
#endif /* TREX_SELECTOR_METHODS_TREX_CORE_HPP */
