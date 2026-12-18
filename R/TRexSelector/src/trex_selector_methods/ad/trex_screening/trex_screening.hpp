// ===================================================================================
// trex_screening.hpp
// ===================================================================================
#ifndef TREX_SELECTOR_METHODS_TREX_SCREENING_HPP
#define TREX_SELECTOR_METHODS_TREX_SCREENING_HPP
// ===================================================================================
/**
 * @file trex_screening.hpp
 *
 * @brief T-Rex screening selector (T-Rex+Screening): fast screening with an
 *        FDR estimate at T = 1, L = p.
 */
// ===================================================================================

// std includes
#include <cstddef>
#include <utility>
#include <vector>
#include <optional>

// Eigen includes
#include <Eigen/Dense>

// TRex base
#include <trex_selector_methods/ad/trex_core/trex.hpp>

// ===================================================================================

namespace trex::trex_selector_methods::ad::trex_screening {

// Namespace aliases
namespace tc = trex::trex_selector_methods::ad::trex_core;
namespace er = trex::trex_selector_methods::ad::utils::experiment_runner;

// ===================================================================================
// Enums & Control Structures for T-Rex+Screening
// ===================================================================================

/**
 * @brief Variants of the screening: without or with a dependency-aware filter
 *        on the relative occurrences.
 */
enum class ScreeningMethod {
    /** @brief Screening without a dependency-aware filter. */
    TREX,

    /** @brief Screening with the dependency-aware filter for a first-order
     *  autoregressive dependency: a variable is compared with the neighbors
     *  inside the AR(1) window. */
    TREX_DA_AR1,

    /** @brief Screening with the dependency-aware filter for equi-correlated
     *  variables: a variable is compared with all other variables. */
    TREX_DA_EQUI,

    /** @brief Screening with the dependency-aware filter for block
     *  equi-correlated variables: the same comparison inside contiguous
     *  blocks. */
    TREX_DA_BLOCK_EQUI,

    /** @brief Screening with the dependency-aware filter of the nearest
     *  neighbors: a variable is compared with the neighbors inside the AR(1)
     *  window whose sample correlation reaches rho_thresh_da, and a variable
     *  without such a neighbor keeps its relative occurrence. With a
     *  threshold at or above the correlation of the data no neighbor is
     *  left, and the variant selects as TREX. */
    TREX_DA_NN
};

/** @brief Old name of ScreeningMethod.
 *  @deprecated Use ScreeningMethod. */
using ScreenTRexMethod [[deprecated("Use ScreeningMethod")]] = ScreeningMethod;


/** @brief Control of the T-Rex+Screening selector: the settings of the base control and
 *  the screening-specific ones on one level.
 *  @details Three base settings follow a rule of the selector. `max_dummy_multiplier` is
 *  pinned to 1, because the screening runs with exactly L = p dummies. The L-loop
 *  strategies HCONCAT and SKIPL of `lloop_strategy` are refused, because they describe the
 *  growth of the L-loop, which the screening does not have. `tFDR` has no effect, because
 *  the screening estimates the FDR. */
struct TRexScreeningControl : tc::TRexControl {
    /** @brief Whether the confidence-based screening (bootstrap) makes the
     *  selection (default: false). The FDR estimate stays one over the number
     *  of selected variables. With a dependency-aware variant it mostly
     *  selects nothing: the filter lowers the ordinary count that the
     *  confidence level has to reach, and in simulations no level reached it
     *  in 90 % to 100 % of the runs. */
    bool use_bootstrap_ci = false;

    /** @brief Number of bootstrap resamples, at least 2 (default: 1000). */
    std::size_t R_boot = 1000;

    /** @brief Step of the grid over the confidence level, in (0, 1] (default: 0.001). */
    double ci_grid_step = 0.001;

    /** @brief Variant of the screening (default: TREX). See ScreeningMethod. */
    ScreeningMethod screening_method = ScreeningMethod::TREX;

    /** @brief Correlation threshold of the dependency-aware variants (default: 0.02).
     *  TREX_DA_AR1: the window around a variable reaches
     *  ceil(log(rho_thresh_da) / log(|corr_coef|)) columns to each side, up to
     *  the first lag whose correlation |corr_coef|^lag has fallen to the
     *  threshold, range [0, 1).
     *  TREX_DA_NN: the same window, of which the variables stay whose sample
     *  correlation with the variable reaches the threshold, range [0, 1). A
     *  threshold at or above the correlation of the data leaves no neighbor,
     *  the variant then selects as TREX and the filter protects no longer,
     *  so the threshold stays below the correlation that the filter is meant
     *  to guard against. At the default the variant selected as TREX_DA_AR1
     *  in simulations.
     *  TREX_DA_EQUI and TREX_DA_BLOCK_EQUI: the filter is skipped when
     *  |corr_coef| does not exceed the threshold, range [0, 1].
     */
    double rho_thresh_da = 0.02;

    /** @brief Manually specified correlation coefficient.
     *  AUTO_ESTIMATE_CORRELATION (−2.0, the default) triggers automatic estimation. The
     *  dependency-aware variants use the magnitude of a supplied coefficient.
     *  A supplied value outside [−1, 1] gives a warning and is replaced by
     *  the estimate.
     */
    double corr_coef = tc::AUTO_ESTIMATE_CORRELATION;

    /** @brief Number of blocks for block-equicorrelated DA variant (default: 5).
     *  TREX_DA_BLOCK_EQUI takes values between 1 and the number of variables.
     */
    std::size_t n_blocks = 5;
};

/** @brief Old name of TRexScreeningControl.
 *  @deprecated Use TRexScreeningControl. */
using ScreenTRexControlParameter [[deprecated("Use TRexScreeningControl")]] = TRexScreeningControl;

/**
 * @brief Checks the fields of a T-Rex+Screening control beyond its base part.
 *
 * @details The solver must not need the data of another selector (TIENET, TIENET_AUG, TIKNET). The
 *          L-loop strategy is one of STANDARD, SEEDED, PERMUTATION and PERMUTATION_SEEDED, because
 *          HCONCAT and SKIPL describe the growth of an L-loop, which screening does not have.
 *          `rho_thresh_da` must be in [0, 1], and in [0, 1) for TREX_DA_AR1 and TREX_DA_NN, whose
 *          window has no lag left at a threshold of 1. `n_blocks` must be in [1, p] for
 *          TREX_DA_BLOCK_EQUI. `R_boot` is at least 2 and `ci_grid_step` in (0, 1], whether or not
 *          `use_bootstrap_ci` is set, because the biobank screening applies the bootstrap to every
 *          phenotype. TRexScreeningSelector runs the check inside the base constructor, behind the
 *          checks of the base and before X is standardized, and TRexBiobankScreeningSelector at
 *          construction.
 *
 * @param screening_control The control.
 * @param p Number of predictors.
 * @param selector Name of the selector, the prefix of the text.
 *
 * @throws std::invalid_argument for a value out of range or an unsupported choice.
 */
void validate_screening_control(const TRexScreeningControl& screening_control, std::size_t p,
                                const char* selector = "TRexScreeningSelector");


/** @brief Result structure for T-Rex+Screening, extending TRexResult.
 *
 * @details
 *  Adds T-Rex+Screening specific diagnostics on top of the standard result.
 *  The screening runs at one stopping time, so T_stop and T_star are 1.
 */
struct TRexScreeningResult : public tc::TRexResult {
    /** @brief Estimated FDR = min(1, R) / max(1, R) with R selected
     *  variables: 1 / R for a selection, and 0 for an empty selection, which
     *  makes no false discovery. It rests on the expected number of false
     *  discoveries, about one, and is no bound on the FDP of a run (see "A
     *  response without signal" in the class text). */
    double estimated_FDR = 0.0;

    /** @brief Whether the confidence-based screening (bootstrap) made the
     *  selection. */
    bool bootstrap_used = false;

    /** @brief Confidence level that the grid search of the bootstrap picked.
     *  0 without the bootstrap. */
    double confidence_level = 0.0;

    /** @brief Coefficients of the variables, averaged over the K experiments
     *  (one per variable, p x 1). */
    Eigen::VectorXd avg_beta;

    /** @brief Non-zero coefficients of the dummies, collected over the K
     *  experiments. They are the sample of the bootstrap. */
    Eigen::VectorXd dummy_betas;

    /** @brief Correlation coefficient of the dependency-aware variants: the
     *  supplied value, or the estimate from the data. 0 for TREX. */
    double corr_coef_used = 0.0;
};

/** @brief Old name of TRexScreeningResult.
 *  @deprecated Use TRexScreeningResult. */
using ScreenTRexSelectionResult [[deprecated("Use TRexScreeningResult")]] = TRexScreeningResult;


// ===================================================================================
// TRexScreeningSelector
// ===================================================================================

/**
 * @brief T-Rex screening selector (T-Rex+Screening): fast variable screening with
 *        an FDR estimate, in one pass of the random experiments, until one dummy is
 *        included (T = 1), with as many dummies as variables.
 *
 * @details
 *  Overrides TRexSelector::select() to run K experiments at T=1, L=p with no
 *  T-loop or L-loop calibration.  Supports ordinary thresholding (Phi > 0.5),
 *  a bootstrap-CI variant, and dependency-aware filters on Phi for AR(1) and
 *  equi-correlated designs.
 *
 *  Getters of the base class after a screening run:
 *  ------------------------------------------------
 *  The screening has no target FDR and no calibration, so the getters of the
 *  base class hold fixed values: get_T_stop() is 1, get_dummy_multiplier_L() is 1,
 *  get_num_dummies() is p, get_v_thresh() is 0.5 and get_tFDR() is 0.
 *  get_R_mat() is a 1 x 1 matrix with the number of selected variables,
 *  get_Phi_prime() equals the relative occurrences, and get_FDP_hat_mat() is a
 *  1 x 1 matrix with 0, because no FDP is estimated per voting level. The FDR
 *  estimate of the run is estimated_FDR of the result.
 *  get_mean_FDP_hat() and get_sd_FDP_hat() are NaN: the estimate 1 / R cannot move
 *  over the random experiments once the selection is held, so no jackknife runs.
 *
 *  A response without signal:
 *  --------------------------
 *  The screening stops at the first dummy, so about one null variable is
 *  expected to enter before it. On a response of pure noise it selected at
 *  least one variable in a quarter to a half of the runs in simulations, with
 *  fewer than one selected variable on average. A small selection is
 *  therefore no evidence of a signal. The estimate, one over the number of
 *  selected variables, rests on that expected number of false discoveries and
 *  is no bound on the FDP of a run: with two or more variables selected on
 *  noise it is 0.5 or less, while every one of them is false. The biobank
 *  screening accepts a screening result only when the estimate lies in its
 *  window and the selection is not empty, and runs the T-Rex selector
 *  otherwise, which selected nothing on noise in about 99 % of the runs.
 *
 *  Supported dummy strategies: STANDARD, SEEDED, PERMUTATION, and
 *  PERMUTATION_SEEDED (single pass at L = p, T = 1 — the L-loop growth
 *  strategies HCONCAT / SKIPL have no meaning here). SEEDED is the
 *  memory-lean twin of STANDARD: the identical seeded draws, regenerated
 *  one D_k at a time in the serial runner loop and never stored.
 *  PERMUTATION_SEEDED is the stateless twin of PERMUTATION: bit-identical
 *  experiments (both key off the base class's resolved
 *  permutation_base_seed_), but the base matrix is re-derived from the
 *  seed instead of being stored for the selector's lifetime.
 *  Memory-mapped D storage is supported through the base class MemmapManager
 *  when TRexControl::use_memory_mapping is set.
 *
 *  Variants:
 *  1. Ordinary T-Rex+Screening: selects variables where Phi > 0.5.
 *  2. Confidence-Based T-Rex+Screening: bootstrap CI on dummy betas.
 *  3. DA-AR1: adjusts Phi using a local AR(1) neighborhood window.
 *  4. DA-EQUI: adjusts Phi using a global equi-correlation comparison.
 *  5. DA-BLOCK-EQUI: the same comparison inside contiguous blocks.
 *  6. DA-NN: adjusts Phi using the neighbors inside the AR(1) window whose
 *     sample correlation reaches the threshold. A variable without such a
 *     neighbor keeps its Phi.
 *
 *  References:
 *  -----------
 *   J. Machkour, M. Muma, and D. P. Palomar, "False discovery rate control for fast screening of large-scale
 *     genomics biobanks," in Proc. 22nd IEEE Statist. Signal Process. Workshop (SSP), 2023, pp. 666–670,
 *     doi: 10.1109/SSP53291.2023.10207957.
 *   J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
 *     high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
 *     Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
 */
class TRexScreeningSelector : public tc::TRexSelector {

protected:
    // ==========================================================================
    // T-Rex+Screening Data Members
    // ==========================================================================

    /** @brief Control as passed. The base settings of the run are read from trex_control_
     *  of the base class, which holds them resolved. */
    TRexScreeningControl screening_control_;

    /** @brief Sum of betas for original features across K experiments (p × 1). */
    Eigen::MatrixXd accumulated_beta_mat_;

    /** @brief Non-zero dummy betas collected across K experiments. */
    std::vector<double> collected_dummy_betas_;

    /** @brief Full T-Rex+Screening result from the last select() call. */
    TRexScreeningResult screening_result_;

public:
    // ==========================================================================
    // Constructor / Destructor
    // ==========================================================================

    /**
     * @brief Construct a TRexScreeningSelector.
     *
     * @param X             Feature matrix (n × p) — Eigen::Map, not copied.
     * @param y             Response vector (n × 1) — Eigen::Map, copied internally.
     * @param screening_control Control parameters: the base settings (solver, dummy
     *                      strategy, memory mapping), the screening-specific ones,
     *                      the `seed` and the output `verbose`. The field `tFDR` has
     *                      no effect, because the screening estimates the FDR.
     *                      Accepted lloop_strategy: STANDARD, SEEDED, PERMUTATION,
     *                      PERMUTATION_SEEDED (HCONCAT and SKIPL describe the growth
     *                      of the L-loop, which screening does not have).
     *                      `max_dummy_multiplier` is pinned to 1 internally, because
     *                      screening always runs at exactly L = p dummies, which
     *                      also sizes memory-mapped D files at the width in use.
     *
     * @throws std::invalid_argument on an unsupported lloop_strategy
     *         (HCONCAT / SKIPL), a solver of another selector or a value of the
     *         control out of range, as the base selector and before X is
     *         standardized.
     */
    TRexScreeningSelector(
        Eigen::Map<Eigen::MatrixXd>& X,
        Eigen::Map<Eigen::VectorXd>& y,
        TRexScreeningControl screening_control = TRexScreeningControl()
    );

    /**
     * @brief Refuses a derived control when the program compiles: TRexBiobankScreeningControl belongs to
     *        TRexBiobankScreeningSelector, and this selector would drop its own fields. A selector that
     *        derives from this one passes the base part with a cast to `const TRexScreeningControl&`.
     * @tparam Control A control that derives from TRexScreeningControl.
     */
    template <class Control, std::enable_if_t<tc::is_derived_control_v<Control, TRexScreeningControl>, int> = 0>
    TRexScreeningSelector(Eigen::Map<Eigen::MatrixXd>& X, Eigen::Map<Eigen::VectorXd>& y, const Control& control)
        : TRexScreeningSelector(X, y, static_cast<const TRexScreeningControl&>(control))
    {
        static_assert(!tc::is_derived_control_v<Control, TRexScreeningControl>,
                      "TRexScreeningSelector takes a TRexScreeningControl. A derived control, such as "
                      "TRexBiobankScreeningControl, belongs to its own selector, such as "
                      "TRexBiobankScreeningSelector. A selector that derives from TRexScreeningSelector passes the "
                      "base part with static_cast<const TRexScreeningControl&>(control).");
    }

    /**
     * @brief The released form, which takes the seed and the output as
     *        arguments.
     * @deprecated Use TRexScreeningSelector(X, y, screening_control) with the
     *             fields seed and verbose of the control. The arguments of the
     *             call overwrite these fields of a copy of screening_control,
     *             and an output that the call leaves out keeps the value of the
     *             control.
     */
    [[deprecated("Use TRexScreeningSelector(X, y, screening_control) with screening_control.seed and .verbose")]]
    TRexScreeningSelector(
        Eigen::Map<Eigen::MatrixXd>& X,
        Eigen::Map<Eigen::VectorXd>& y,
        TRexScreeningControl screening_control,
        int seed,
        std::optional<bool> verbose = std::nullopt
    );

    /**
     * @brief Refuses a derived control in the released form as well, with the text of the form with the
     *        control.
     * @tparam Control A control that derives from TRexScreeningControl.
     */
    template <class Control, std::enable_if_t<tc::is_derived_control_v<Control, TRexScreeningControl>, int> = 0>
    TRexScreeningSelector(Eigen::Map<Eigen::MatrixXd>& X, Eigen::Map<Eigen::VectorXd>& y, const Control& control,
                          int, std::optional<bool> = std::nullopt)
        : TRexScreeningSelector(X, y, control)
    {
    }

    /** @brief Virtual destructor. */
    virtual ~TRexScreeningSelector() = default;

    /** @brief Deleted copy constructor. */
    TRexScreeningSelector(const TRexScreeningSelector&) = delete;

    /** @brief Deleted copy assignment. */
    TRexScreeningSelector& operator=(const TRexScreeningSelector&) = delete;

    /** @brief Deleted move constructor. */
    TRexScreeningSelector(TRexScreeningSelector&&) = delete;

    /** @brief Deleted move assignment. */
    TRexScreeningSelector& operator=(TRexScreeningSelector&&) = delete;

    // ==========================================================================
    // Main method
    // ==========================================================================

    /**
     * @brief Run T-Rex+Screening selection (T=1, L=p).
     *
     * @details Overrides the base class select().  Bypasses the T-loop and L-loop
     *          to run exactly one fixed-budget experiment set, then selects variables
     *          via ordinary thresholding or bootstrap CI on dummy betas.
     *
     * @return TRexResult (sliced to base type). Use get_result() for
     *         full T-Rex+Screening diagnostics.
     */
    virtual tc::TRexResult select() override;

    // ==========================================================================
    // Public Getter
    // ==========================================================================

    /**
     * @brief Retrieve the full T-Rex+Screening result from the last select() call.
     *
     * @return Const reference to TRexScreeningResult.
     */
    const TRexScreeningResult& get_result() const;

    // The getters below read one field of get_result() each. Before select() they give its defaults.

    /** @brief Estimated FDR of the last run, 1 / R with R selected variables, and 0 for an empty selection. */
    double get_estimated_FDR() const noexcept { return screening_result_.estimated_FDR; }

    /** @brief Whether the confidence-based screening (bootstrap) made the selection of the last run. */
    bool get_bootstrap_used() const noexcept { return screening_result_.bootstrap_used; }

    /** @brief Confidence level that the grid search of the bootstrap picked, 0 without the bootstrap. */
    double get_confidence_level() const noexcept { return screening_result_.confidence_level; }

    /** @brief Correlation coefficient of the dependency-aware variants in the last run: the supplied
     *  value or the estimate from the data, 0 for TREX. */
    double get_corr_coef_used() const noexcept { return screening_result_.corr_coef_used; }

    /** @brief Coefficients of the variables, averaged over the K experiments (length p). */
    const Eigen::VectorXd& get_avg_beta() const noexcept { return screening_result_.avg_beta; }

    /** @brief Non-zero coefficients of the dummies, collected over the K experiments. */
    const Eigen::VectorXd& get_dummy_betas() const noexcept { return screening_result_.dummy_betas; }


    /**
     * @brief Apply bootstrap screening to an existing ordinary T-Rex+Screening result.
     *
     * @details Reuses Phi, avg_beta, and dummy_betas from a prior ordinary
     *          select() call to derive the confidence-based T-Rex+Screening result
     *          without re-running the K experiments.  This is used by the biobank
     *          orchestrator (Algorithm 1) to obtain both α̂ and α̂_C from a single
     *          set of K experiments.
     *
     * @param ordinary_result  Result from a prior ordinary select() call.
     *                         Must contain non-empty dummy_betas and avg_beta.
     *
     * @return TRexScreeningResult with bootstrap-based selection.
     */
    TRexScreeningResult apply_bootstrap_to_ordinary_result(
        const TRexScreeningResult& ordinary_result
    );


protected:
    // =========================================================================
    // Core T-Rex+Screening Operations
    // =========================================================================

    /**
     * @brief Run K experiments at T=1, L=p and collect beta statistics.
     *
     * @details  Uses ExperimentRunner with collect_screening_betas=true.
     *           Populates accumulated_beta_mat_ and collected_dummy_betas_.
     *
     * @return ExperimentResults containing phi_T_mat and Phi.
     */
    er::ExperimentResults run_screening_experiments();


    /**
     * @brief Ordinary T-Rex+Screening: select variables where Phi > 0.5.
     *
     * @param Phi        Relative occurrences (p × 1).
     * @param result_out Result object to populate.
     */
    void perform_ordinary_selection(
        const Eigen::VectorXd&    Phi,
        TRexScreeningResult& result_out
    ) const;


    /**
     * @brief Confidence-Based T-Rex+Screening: bootstrap CI on dummy betas.
     *
     * @details Grid-searches gamma ∈ [0, 1) for the smallest confidence level
     *          such that the number of selections ≤ ordinary T-Rex+Screening count.
     *
     * @param Phi        Relative occurrences (p × 1).
     * @param beta_means Averaged beta coefficients (p × 1).
     * @param result     Result object to populate with bootstrap diagnostics.
     */
    void perform_bootstrap_selection(
        const Eigen::VectorXd&    Phi,
        const Eigen::VectorXd&    beta_means,
        TRexScreeningResult& result
    );


    /**
     * @brief Compute estimated FDR = min(1, R) / max(1, R): 1 / R, and 0 for an empty selection.
     *
     * @param result Reference to result object (read selected_var, write estimated_FDR).
     */
    void compute_estimated_FDR(TRexScreeningResult& result) const;


    /**
     * @brief Calculate a bias-corrected normal bootstrap confidence interval.
     *
     * @details Matches R's boot::boot.ci(type = "norm"):
     *          center = 2·t₀ − mean(t*),  CI = center ± z·se(t*).
     *
     * @param boot_means       Bootstrap distribution of means (t*).
     * @param t0               Original statistic computed on the full sample.
     * @param confidence_level Confidence level in (0, 1).
     *
     * @return Pair {lower_bound, upper_bound}.
     */
    std::pair<double, double> calculate_bootstrap_ci(
        const std::vector<double>& boot_means,
        double t0,
        double confidence_level
    ) const;


    /**
     * @brief Inverse normal CDF (probit).
     *
     * @details Uses Boost Math erf_inv: z = √2 · erfinv(2p − 1).
     *
     * @param p Probability in (0, 1).
     * @return Corresponding z-score.
     */
    double probit(double p) const;


    // =========================================================================
    // Dependency-Aware (DA) Helpers
    // =========================================================================

    /**
     * @brief Apply Dependency-Aware Phi adjustment (AR1 or EQUI variant).
     *
     * @param Phi Relative occurrences (modified in-place).
     */
    void apply_dependency_aware_adjustment(Eigen::VectorXd& Phi);

    /**
     * @brief Estimate AR(1) correlation coefficient from X.
     *
     * @details Row-wise Yule-Walker estimator, averaged over n rows.
     *
     * @return Absolute average AR(1) autocorrelation.
     */
    double estimate_ar1_corr() const;

    /**
     * @brief Estimate equi-correlation coefficient from X.
     *
     * @details Uses variance of row sums: ρ̄ = (‖row_sums‖² − p) / (p(p−1)).
     *
     * @return Average off-diagonal correlation.
     */
    double estimate_equi_corr() const;

    /**
     * @brief Compute DA adjustment deltas for AR(1) strategy.
     *
     * @details Window size κ = ⌈log(ρ_thr) / log(ρ)⌉.  For each j, finds the
     *          minimum |Phi[j] − Phi[k]| in [j−κ, j+κ].
     *
     * @param Phi Relative occurrences (p × 1).
     * @param rho AR(1) correlation estimate.
     *
     * @return DA_delta adjustment vector (p × 1).
     */
    Eigen::VectorXd compute_da_ar1_delta(
        const Eigen::VectorXd& Phi, double rho) const;

    /**
     * @brief Compute DA adjustment deltas for equi-correlation strategy.
     *
     * @details Exact O(p²) global minimum |Phi[j] − Phi[k]|.
     *          Skipped entirely when |ρ| ≤ ρ_thr_DA.
     *
     * @param Phi Relative occurrences (p × 1).
     * @param rho Equi-correlation estimate.
     *
     * @return DA_delta adjustment vector (p × 1).
     */
    Eigen::VectorXd compute_da_equi_delta(
        const Eigen::VectorXd& Phi, double rho) const;

    /**
     * @brief Estimate within-block equi-correlation from X.
     *
     * @details Averages the equi-correlation estimate over each block.
     *
     * @return Average within-block correlation.
     */
    double estimate_block_equi_corr() const;

    /**
     * @brief Compute DA adjustment deltas for block-equi-correlation strategy.
     *
     * @details Within-block neighbors only: for each j, finds
     *          min_{k ∈ block(j), k≠j} |Phi[j] − Phi[k]|.
     *
     * @param Phi Relative occurrences (p × 1).
     * @param rho Block equi-correlation estimate.
     *
     * @return DA_delta adjustment vector (p × 1).
     */
    Eigen::VectorXd compute_da_block_equi_delta(
        const Eigen::VectorXd& Phi, double rho) const;

    /**
     * @brief Compute DA adjustment deltas for the nearest-neighbor strategy.
     *
     * @details The group of j holds the variables k in the AR(1) window
     *          [j−κ, j+κ], k≠j, whose sample correlation |corr(x_j, x_k)|
     *          reaches ρ_thr_DA. DA_delta[j] = 2 − min over the group of
     *          |Phi[j] − Phi[k]|. An empty group gives DA_delta[j] = 1, so
     *          the variable keeps its Phi. Cost O(n p κ).
     *
     * @param Phi Relative occurrences (p × 1).
     * @param rho AR(1) correlation estimate, which sets the window.
     *
     * @return DA_delta adjustment vector (p × 1).
     */
    Eigen::VectorXd compute_da_nn_delta(
        const Eigen::VectorXd& Phi, double rho) const;


};

/** @brief Old name of TRexScreeningSelector.
 *  @deprecated Use TRexScreeningSelector. */
using ScreenTRexSelector [[deprecated("Use TRexScreeningSelector")]] = TRexScreeningSelector;

// ===================================================================================
} /* End of namespace trex::trex_selector_methods::ad::trex_screening */
// ===================================================================================
#endif /* End of TREX_SELECTOR_METHODS_TREX_SCREENING_HPP */
