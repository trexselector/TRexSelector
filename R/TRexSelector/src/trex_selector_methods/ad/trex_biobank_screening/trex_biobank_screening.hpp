// ===================================================================================
// trex_biobank_screening.hpp
// ===================================================================================
#ifndef TREX_SELECTOR_METHODS_TREX_BIOBANK_SCREENING_HPP
#define TREX_SELECTOR_METHODS_TREX_BIOBANK_SCREENING_HPP
// ===================================================================================
/**
 * @file trex_biobank_screening.hpp
 *
 * @brief Genomics biobank screening implementing Algorithm 1 from the screening paper.
 *
 * @details Coordinates T-Rex+Screening and T-Rex selectors for efficient large-scale
 *          phenotype screening of genomics biobanks.
 */
// ===================================================================================

// std includes
#include <cstddef>
#include <string>
#include <vector>
#include <optional>

// Eigen includes
#include <Eigen/Dense>

// TRex includes
#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <trex_selector_methods/ad/trex_screening/trex_screening.hpp>

// ===================================================================================

namespace trex::trex_selector_methods::ad::trex_biobank_screening {

// Namespace aliases
namespace tc = trex::trex_selector_methods::ad::trex_core;
namespace ts = trex::trex_selector_methods::ad::trex_screening;

// ===================================================================================


// =========================================================
// Structures & Enums
// =========================================================

/** @brief Result of screening a single phenotype. */
struct TRexBiobankScreeningResult {

    /** @brief Index of the screened phenotype in matrix Y. */
    std::size_t phenotype_index;

    /** @brief Final selected variable indices (from chosen method). */
    std::vector<std::size_t> selected_indices;

    /** @brief FDR level of the final selection.
     *
     * @details The estimate of the accepted screening variant, or, for a
     *  fallback result, the target level `tFDR` of the selector, at which the
     *  T-Rex selector aims to control the FDR. An estimate can equal the target, so
     *  `fallback_used` tells the two cases apart.
     */
    double estimated_FDR;

    /** @brief Method that gave the final selection: "Screen-TRex (ordinary)",
     *  "Screen-TRex (bootstrap-CI)" or "T-Rex (fallback)". */
    std::string method_used;

    /** @brief Estimated FDR of the ordinary screening, stored for every
     *  phenotype, a fallback result included. */
    double estimated_FDR_ordinary;

    /** @brief Estimated FDR of the bootstrap screening, stored for every
     *  phenotype, a fallback result included. */
    double estimated_FDR_bootstrap;

    /** @brief Selected indices from ordinary T-Rex+Screening
     *
     * @details Stored for every phenotype, also when another method gave the
     *  final selection.
     */
    std::vector<std::size_t> selected_indices_ordinary;

    /** @brief Selected indices from bootstrap T-Rex+Screening
     *
     * @details Stored for every phenotype, also when another method gave the
     *  final selection.
     */
    std::vector<std::size_t> selected_indices_bootstrap;

    /** @brief True if the fallback T-Rex selector gave the final selection.
     *  `estimated_FDR` then holds the target level and not an estimate. */
    bool fallback_used;
};

/** @brief Old name of TRexBiobankScreeningResult.
 *  @deprecated Use TRexBiobankScreeningResult. */
using BiobankScreenTRexResult [[deprecated("Use TRexBiobankScreeningResult")]] = TRexBiobankScreeningResult;


/**
 * @brief Control of the biobank screening (Algorithm 1): the settings of the base control,
 *        the ones of the T-Rex+Screening runs and the two FDR bounds on one level.
 * @details The base settings are shared by the T-Rex+Screening runs and the fallback T-Rex
 *  runs. `use_bootstrap_ci` has no effect: the biobank screening computes the ordinary and
 *  the bootstrap variant for every phenotype. The L-loop strategies HCONCAT and SKIPL of
 *  `lloop_strategy` are refused, as by the T-Rex+Screening selector.
 */
struct TRexBiobankScreeningControl : ts::TRexScreeningControl {

    /** @brief A fresh control sets `verbose` to false, the default of the biobank
     *  screening. `tFDR` is the target of the fallback T-Rex runs. */
    TRexBiobankScreeningControl() { verbose = false; }

    /**
     * @brief Lower bound α_l for acceptable estimated FDR (default: 0.05).
     *
     * @details If estimated FDR < α_l, power might be too low.
     *          Algorithm 1 uses this to determine whether to accept T-Rex+Screening result.
     *          The selector refuses bounds outside 0 <= lower_bound_FDR <= upper_bound_FDR <= 1.
     */
    double lower_bound_FDR = 0.05;

    /**
     * @brief Upper bound α_u for acceptable estimated FDR (default: 0.15).
     *
     * @details If estimated FDR > α_u, false discoveries might be too many.
     *          Algorithm 1 uses this to determine whether to accept T-Rex+Screening result.
     */
    double upper_bound_FDR = 0.15;
};

/** @brief Old name of TRexBiobankScreeningControl.
 *  @deprecated Use TRexBiobankScreeningControl. */
using BiobankScreenTRexControl [[deprecated("Use TRexBiobankScreeningControl")]] = TRexBiobankScreeningControl;


/**
 * @brief Summary statistics across all phenotypes.
 */
struct TRexBiobankScreeningStatistics {
    /** @brief Total number of phenotypes. */
    std::size_t num_phenotypes;

    /** @brief Number using ordinary T-Rex+Screening result. */
    std::size_t num_ordinary_used = 0;

    /** @brief Number using bootstrap-CI T-Rex+Screening result. */
    std::size_t num_bootstrap_used = 0;

    /** @brief Number of phenotypes using fallback T-Rex result. */
    std::size_t num_trex_used = 0;

    /** @brief Average of `estimated_FDR` across all phenotypes: estimates
     *  for screening results and the target level for fallback results. */
    double avg_estimated_FDR;

    /** @brief Average number of selected variables across all phenotypes. */
    double avg_num_selected;
};

/**
 * @brief Biobank screening with the T-Rex selector: per phenotype the fast screening
 *        (T-Rex+Screening), and the T-Rex selector as fallback when no FDR estimate of
 *        the screening lies in the accepted range or the accepted selection is empty.
 *
 * @details Implements Algorithm 1 of the screening paper, a way to screen thousands of
 *          phenotypes efficiently.
 *
 *  Decision rule per phenotype:
 *  ----------------------------
 *  The screening gives two FDR estimates, the one of its ordinary variant and the one of
 *  its bootstrap variant. A variant is accepted when its estimate lies in
 *  [lower_bound_FDR, upper_bound_FDR]. Of two accepted variants the one with the larger
 *  estimate is taken, and the bootstrap variant on a tie. With no accepted variant the
 *  T-Rex selector runs at the target level tFDR, and so it does when the taken variant
 *  selected nothing (step 2.3 of Algorithm 1). The estimate of an empty selection is 0.
 *
 *  Both estimates come from one set of K experiments. The screening runs once, and the
 *  bootstrap variant is derived from its coefficients.
 *
 *  L-loop strategies: STANDARD (default), SEEDED, PERMUTATION and PERMUTATION_SEEDED, as
 *  for TRexScreeningSelector. HCONCAT and SKIPL are refused.
 *
 *  Warnings: a warning of a run that the screening builds starts with the name of that
 *  run, "TRexScreeningSelector: " for the screening of a phenotype and "TRexSelector: " for
 *  the fallback. The checks at construction speak under the name of this selector.
 *
 *  References:
 *  -----------
 *   J. Machkour, M. Muma, and D. P. Palomar, "False discovery rate control for fast screening of large-scale
 *     genomics biobanks," in Proc. 22nd IEEE Statist. Signal Process. Workshop (SSP), 2023, pp. 666–670,
 *     doi: 10.1109/SSP53291.2023.10207957.
 *   F. Scheidt, J. Machkour, and M. Muma, "Solving FDR-controlled sparse regression problems with five
 *     million variables on a laptop," in Proc. IEEE 9th Int. Workshop Comput. Adv. Multi-Sensor Adapt.
 *     Process. (CAMSAP), 2023, pp. 116–120, doi: 10.1109/CAMSAP58249.2023.10403478.
 *   J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
 *     high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
 *     Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
 */
class TRexBiobankScreeningSelector {
protected:
    // ======================================================================
    // Protected Members
    // ======================================================================

    /** @brief Pointer to design matrix (n x p) */
    Eigen::Map<Eigen::MatrixXd>* X_;

    /** @brief Phenotype vector for single phenotype mode (n x 1) */
    Eigen::VectorXd y_;

    /** @brief Pointer to phenotype matrix for multiple phenotype mode (n x q) */
    Eigen::Map<Eigen::MatrixXd>* Y_;

    /** @brief Target FDR level of the fallback T-Rex selector (TRexControl::tFDR) */
    double tFDR_;

    /** @brief Control: base settings, T-Rex+Screening settings and the two FDR bounds */
    TRexBiobankScreeningControl biobank_screening_control_;

    /** @brief Random seed for reproducibility (TRexControl::seed). Phenotype i
     *  runs with seed + i, see phenotype_seed(). */
    int seed_;

    /** @brief Verbosity flag (TRexControl::verbose) */
    bool verbose_;

    /** @brief True from the start of the first run. A selector runs once. */
    bool has_run_{false};


public:
    // ======================================================================
    // Constructors
    // ======================================================================

    /**
     * @brief Constructor for single phenotype screening.
     *
     * @param X Design matrix (n x p)
     * @param y Phenotype vector (n x 1)
     * @param biobank_screening_control Control parameters: the target FDR level
     *             `tFDR` of the fallback T-Rex selector, the base settings, the
     *             settings of the T-Rex+Screening runs, the two FDR bounds, the
     *             `seed` and the output `verbose` (default: false), see
     *             TRexBiobankScreeningControl
     *
     * @throws std::invalid_argument for a value of the control out of range
     *         (`tFDR`, the two FDR bounds, `K`, the thread options, the
     *         settings of the screening and so on), an unsupported L-loop
     *         strategy, a solver of another selector, a response of the wrong
     *         length, a non-finite entry of X or y, or a dead column of X. The
     *         constructor reads X and does not change it.
     */
    TRexBiobankScreeningSelector(
        Eigen::Map<Eigen::MatrixXd>& X,
        Eigen::Map<Eigen::VectorXd>& y,
        TRexBiobankScreeningControl biobank_screening_control = TRexBiobankScreeningControl()
    );

    /**
     * @brief The released form, which takes the seed and the output as
     *        arguments.
     * @deprecated Use TRexBiobankScreeningSelector(X, y, biobank_screening_control)
     *             with the fields seed and verbose of the control. The arguments
     *             of the call overwrite these fields of a copy of
     *             biobank_screening_control, and an output that the call leaves
     *             out keeps the value of the control.
     */
    [[deprecated("Use TRexBiobankScreeningSelector(X, y, biobank_screening_control) with "
                 "biobank_screening_control.seed and .verbose")]]
    TRexBiobankScreeningSelector(
        Eigen::Map<Eigen::MatrixXd>& X,
        Eigen::Map<Eigen::VectorXd>& y,
        TRexBiobankScreeningControl biobank_screening_control,
        int seed,
        std::optional<bool> verbose = std::nullopt
    );


    /**
     * @brief Constructor for multiple phenotype screening.
     *
     * @param X Design matrix (n x p)
     * @param Y Phenotype matrix (n x q). Only read, one column at a time, so
     *          its memory may be read-only, for example a memory-mapped file
     *          opened ReadOnly (MemoryMappedMatrix::get_reader_map()).
     * @param biobank_screening_control Control parameters: the target FDR level
     *             `tFDR` of the fallback T-Rex selector, the base settings, the
     *             settings of the T-Rex+Screening runs, the two FDR bounds, the
     *             `seed` and the output `verbose` (default: false), see
     *             TRexBiobankScreeningControl. Phenotype i (0-based) runs with
     *             seed + i, so the phenotypes draw independent dummies and a
     *             single phenotype is reproduced by a single-phenotype run with
     *             that seed.
     *
     * @throws std::invalid_argument as the constructor on a response vector,
     *         with a response matrix of another number of rows than X or with
     *         a non-finite entry.
     */
    TRexBiobankScreeningSelector(
        Eigen::Map<Eigen::MatrixXd>& X,
        Eigen::Map<Eigen::MatrixXd>& Y,
        TRexBiobankScreeningControl biobank_screening_control = TRexBiobankScreeningControl()
    );

    /**
     * @brief The released form, which takes the seed and the output as
     *        arguments.
     * @deprecated Use TRexBiobankScreeningSelector(X, Y, biobank_screening_control)
     *             with the fields seed and verbose of the control. The arguments
     *             of the call overwrite these fields of a copy of
     *             biobank_screening_control, and an output that the call leaves
     *             out keeps the value of the control.
     */
    [[deprecated("Use TRexBiobankScreeningSelector(X, Y, biobank_screening_control) with "
                 "biobank_screening_control.seed and .verbose")]]
    TRexBiobankScreeningSelector(
        Eigen::Map<Eigen::MatrixXd>& X,
        Eigen::Map<Eigen::MatrixXd>& Y,
        TRexBiobankScreeningControl biobank_screening_control,
        int seed,
        std::optional<bool> verbose = std::nullopt
    );


    /** @brief Virtual destructor */
    virtual ~TRexBiobankScreeningSelector() = default;


    // Delete copy and move constructors and assignment operators
    /** @brief Deleted copy constructor */
    TRexBiobankScreeningSelector(const TRexBiobankScreeningSelector&) = delete;


    /** @brief Deleted copy assignment operator */
    TRexBiobankScreeningSelector& operator=(const TRexBiobankScreeningSelector&) = delete;


    /** @brief Deleted move constructor */
    TRexBiobankScreeningSelector(TRexBiobankScreeningSelector&&) = delete;


    /** @brief Deleted move assignment operator */
    TRexBiobankScreeningSelector& operator=(TRexBiobankScreeningSelector&&) = delete;


    // ======================================================================
    // Main Methods
    // ======================================================================

    /**
     * @brief Screen a single phenotype using the biobank screening (Algorithm 1).
     *
     * @details Procedure:
     *          1. Run T-Rex+Screening once: get α̂ and A_p(0.5, 1) of the ordinary variant, and
     *             derive α̂_C and A_G^(C)(γ, 1) of the bootstrap variant from the same coefficients
     *          2. Apply Algorithm 1 decision logic
     *          3. Return selected set (T-Rex+Screening) or run fallback T-Rex
     *
     * @return Screening result with selected variables and metadata.
     *
     * @throws std::logic_error if the selector was constructed on a response matrix Y
     *         (use screen_phenotypes() instead).
     * @throws std::logic_error if the selector has run already. A selector runs once, as
     *         the selectors of the T-Rex family.
     */
    TRexBiobankScreeningResult screen_phenotype();


    /**
     * @brief Screen all phenotypes in matrix Y using the biobank screening (Algorithm 1).
     *
     * @return Screening results for all phenotypes with selected variables and metadata.
     *
     * @throws std::logic_error if the selector was constructed on a response vector y
     *         (use screen_phenotype() instead).
     * @throws std::logic_error if the selector has run already.
     */
    std::vector<TRexBiobankScreeningResult> screen_phenotypes();


    /**
     * @brief Screen every phenotype of the object.
     *
     * @details Calls screen_phenotype() on an object of a response vector and
     *          screen_phenotypes() on an object of a response matrix. The R and Python
     *          packages name this method select() as well. They return the one result of
     *          a response vector by itself and a list of results for a response matrix.
     *
     * @return One result per phenotype in the order of the columns of Y. An object of a
     *         response vector gives one result.
     */
    std::vector<TRexBiobankScreeningResult> select();

    /**
     * @brief Whether select() can still run. A selector runs once.
     *
     * @return True before a run. False after select(), also one that ended with an exception.
     */
    bool can_select() const noexcept { return !has_run_; }


    // ======================================================================
    // Public Getters and Structures
    // ======================================================================

    /** @brief Old name of TRexBiobankScreeningStatistics.
     *  @deprecated Use TRexBiobankScreeningStatistics. */
    using BiobankScreenTRexStatistics [[deprecated("Use TRexBiobankScreeningStatistics")]] =
        TRexBiobankScreeningStatistics;


    /**
     * @brief Get the summary statistics of the screening results of several phenotypes.
     *
     * @param results Vector of individual phenotype screening results.
     *
     * @return TRexBiobankScreeningStatistics object containing summary statistics.
     */
    TRexBiobankScreeningStatistics get_statistics(
        const std::vector<TRexBiobankScreeningResult>& results
    ) const;


protected:
    // ======================================================================
    // Protected Methods - Algorithm 1
    // ======================================================================

    /**
     * @brief Seed of one phenotype.
     *
     * @details Phenotype i runs its screening and its fallback selector with
     *  seed + i, so the phenotypes draw independent dummies. Phenotype 0 and
     *  the single-phenotype mode keep the seed itself. A negative seed is
     *  passed on, so every selector draws its own entropy.
     *
     * @param phenotype_index Index of the phenotype (0-based).
     *
     * @return The seed for that phenotype.
     */
    int phenotype_seed(std::size_t phenotype_index) const;

    /** @brief Screen a single phenotype column.
     *
     * @param y Phenotype vector.
     * @param phenotype_index Index of the phenotype being screened.
     *
     * @return Result from Screening after applying Algorithm 1.
     */
    TRexBiobankScreeningResult screen_single_phenotype(
        const Eigen::VectorXd& y,
        std::size_t phenotype_index
    );

    /**
     * @brief Convert binary selection vector to index vector.
     *
     * @param mask Binary vector (0/1) indicating selected variables.
     *
     * @return Vector of indices where mask == 1.
     */
    std::vector<std::size_t> selected_vars_to_indices(const Eigen::VectorXi& mask) const;


    /**
     * @brief Apply Algorithm 1's decision logic (Steps 2.2 and 2.3).
     *
     * @details Chooses between:
     *      - Bootstrap-CI T-Rex+Screening result A_G^(C)(γ, 1) with estimate α̂_C
     *      - Ordinary T-Rex+Screening result A_p(0.5, 1) with estimate α̂
     *      - Fallback T-Rex selector result, also when the chosen screening set is empty
     *
     * @param sctrex_result_bootstrap Result from bootstrap-CI T-Rex+Screening.
     * @param sctrex_result_ordinary Result from ordinary T-Rex+Screening.
     * @param y Phenotype vector.
     * @param phenotype_index Index of the phenotype being screened.
     *
     * @return Final screening result after applying decision logic.
     */
    TRexBiobankScreeningResult apply_decision_logic(
        const ts::TRexScreeningResult& sctrex_result_bootstrap,
        const ts::TRexScreeningResult& sctrex_result_ordinary,
        const Eigen::VectorXd& y,
        std::size_t phenotype_index
    );


    /**
     * @brief Run the fallback T-Rex selector (Algorithm 1, Step 2.3).
     *
     * @param y Phenotype vector.
     * @param phenotype_idx Index of the phenotype being screened.
     *
     * @return Result from the T-Rex selector.
     */
    TRexBiobankScreeningResult run_fallback_trex_selector(
        const Eigen::VectorXd& y,
        std::size_t phenotype_idx
    );


    /**
     * @brief Run the fallback because the accepted screening set is empty (Algorithm 1, Step 2.3).
     *
     * @param final_result The result with the diagnostics of the screening.
     * @param y Phenotype vector.
     * @param phenotype_index Index of the phenotype being screened.
     *
     * @return final_result with the selection of the fallback T-Rex selector.
     */
    TRexBiobankScreeningResult run_fallback_after_empty_set(
        TRexBiobankScreeningResult& final_result,
        const Eigen::VectorXd& y,
        std::size_t phenotype_index
    );


    /**
     * @brief Run the fallback T-Rex selector and merge its selection into a result.
     *
     * @param final_result The result with the diagnostics of the screening, which stay.
     * @param y Phenotype vector.
     * @param phenotype_index Index of the phenotype being screened.
     *
     * @return final_result with the selection, the target level and the method of the fallback.
     */
    TRexBiobankScreeningResult merge_fallback(
        TRexBiobankScreeningResult& final_result,
        const Eigen::VectorXd& y,
        std::size_t phenotype_index
    );


    /** @brief Print progress message if verbosity is enabled.
     *
     * @param msg Message to print
     */
    void print_progress_message(const std::string& msg) const;

    /** @brief Validate the configured dummy strategy at construction.
     *
     * @details Mirrors TRexScreeningSelector's gate so an unsupported strategy
     *  fails immediately instead of mid-way through the per-phenotype loop
     *  (the per-phenotype selectors are only built inside screening).
     *
     * @throws std::invalid_argument on an unsupported lloop_strategy.
     */
    void validate_biobank_strategy() const;

    /** @brief What the selectors inside select() would refuse, checked at
     *  construction: the sizes and the responses, the base part and the
     *  screening part of the control, the two FDR bounds and the design,
     *  which is read and not changed.
     *
     * @throws std::invalid_argument for a value out of range or data that
     *  the run cannot take.
     */
    void validate_at_construction() const;

    /** @brief Entry of a run: throws std::logic_error if the selector has
     *  run already, and marks it as run. */
    void begin_run();

};

/** @brief Old name of TRexBiobankScreeningSelector.
 *  @deprecated Use TRexBiobankScreeningSelector. */
using BiobankScreenTRex [[deprecated("Use TRexBiobankScreeningSelector")]] = TRexBiobankScreeningSelector;

// ===================================================================================
} /* End of namespace trex::trex_selector_methods::ad::trex_biobank_screening */
// ===================================================================================
#endif /* End of TREX_SELECTOR_METHODS_TREX_BIOBANK_SCREENING_HPP */
