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
     *  T-Rex selector controls the FDR. An estimate can equal the target, so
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
 * @brief Control parameters for biobank screening (Algorithm 1).
 */
struct TRexBiobankScreeningControl {

    /**
     * @brief Lower bound α_l for acceptable estimated FDR.
     *
     * @details If estimated FDR < α_l, power might be too low.
     *          Algorithm 1 uses this to determine whether to accept T-Rex+Screening result.
     */
    double lower_bound_FDR = 0.05;

    /**
     * @brief Upper bound α_u for acceptable estimated FDR.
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
 * @brief Get summary statistics across all phenotypes.
 */
struct TRexBiobankScreeningStatistics {
    /** @brief Total number of phenotypes. */
    std::size_t num_phenotypes;

    /** @brief Number using ordinary T-Rex+Screening result. */
    std::size_t num_ordinary_used = 0;

    /** @brief Number using bootstrap-CI T-Rex+Screening result. */
    std::size_t num_bootstrap_used = 0;

    /** @brief Number of phenotypes using fallback T-REx result. */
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
 *        the screening lies in the accepted range.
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
 *  T-Rex selector runs at the target level tFDR.
 *
 *  Both estimates come from one set of K experiments. The screening runs once, and the
 *  bootstrap variant is derived from its coefficients.
 *
 *  L-loop strategies: STANDARD (default), SEEDED, PERMUTATION and PERMUTATION_SEEDED, as
 *  for TRexScreeningSelector. HCONCAT and SKIPL are refused.
 *
 *  References:
 *  -----------
 *   J. Machkour, M. Muma, and D. P. Palomar, "False Discovery Rate Control for Fast Screening of Large-Scale
 *     Genomics Biobanks," in Proc. 22nd IEEE Statist. Signal Process. Workshop (SSP), 2023, pp. 666-670.
 *   F. Scheidt, J. Machkour, and M. Muma, "Solving FDR-Controlled Sparse Regression Problems with Five
 *     Million Variables on a Laptop," in Proc. IEEE 9th Int. Workshop Comput. Adv. Multi-Sensor Adapt.
 *     Process. (CAMSAP), 2023, pp. 116-120.
 *   J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments Selector: Fast
 *     High-Dimensional Variable Selection with False Discovery Rate Control," Signal Process., vol. 231,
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

    /** @brief Target FDR level of the fallback T-Rex selector */
    double tFDR_;

    /** @brief Control parameters for the biobank screening */
    TRexBiobankScreeningControl biobank_screening_control_;

    /** @brief Control parameters of the T-Rex+Screening runs. Its use_bootstrap_ci has no
     *  effect: the biobank screening computes the ordinary and the bootstrap variant for
     *  every phenotype. */
    ts::TRexScreeningControl screening_control_;

    /** @brief Base control, shared by the T-Rex+Screening runs and the fallback T-Rex runs */
    tc::TRexControl trex_control_;

    /** @brief Random seed for reproducibility. Phenotype i runs with
     *  seed + i, see phenotype_seed(). */
    int seed_;

    /** @brief Verbosity flag */
    bool verbose_;


public:
    // ======================================================================
    // Constructors
    // ======================================================================

    /** @brief The base control that this selector runs with when none is passed: the default
     *  of TRexControl, whose strategy STANDARD is one of the accepted ones. */
    static tc::TRexControl default_trex_control() { return tc::TRexControl(); }

    /**
     * @brief Constructor for single phenotype screening.
     *
     * @param X Design matrix (n x p)
     * @param y Phenotype vector (n x 1)
     * @param tFDR Target FDR level of the fallback T-Rex selector (default: 0.1)
     * @param biobank_screening_control Control parameters for the biobank screening
     * @param screening_control Control parameters of the T-Rex+Screening runs. Its
     *             use_bootstrap_ci has no effect: the biobank screening computes the
     *             ordinary and the bootstrap variant for every phenotype.
     * @param trex_control Base control, shared by the T-Rex+Screening runs and the
     *             fallback T-Rex runs (default: default_trex_control())
     * @param seed Random seed. A negative value (default: -1) gives a run that is
     *             not reproducible.
     * @param verbose If true, print progress messages (default: false)
     */
    TRexBiobankScreeningSelector(
        Eigen::Map<Eigen::MatrixXd>& X,
        Eigen::Map<Eigen::VectorXd>& y,
        double tFDR = 0.1,
        TRexBiobankScreeningControl biobank_screening_control = TRexBiobankScreeningControl(),
        ts::TRexScreeningControl screening_control = ts::TRexScreeningControl(),
        tc::TRexControl trex_control = default_trex_control(),
        int seed = -1,
        bool verbose = false
    );


    /**
     * @brief Constructor for multiple phenotype screening.
     *
     * @param X Design matrix (n x p)
     * @param Y Phenotype matrix (n x q). Only read, one column at a time, so
     *          its memory may be read-only, for example a memory-mapped file
     *          opened ReadOnly (MemoryMappedMatrix::get_reader_map()).
     * @param tFDR Target FDR level of the fallback T-Rex selector (default: 0.1)
     * @param biobank_screening_control Control parameters for the biobank screening
     * @param screening_control Control parameters of the T-Rex+Screening runs
     * @param trex_control Base control, shared by the T-Rex+Screening runs and the
     *             fallback T-Rex runs (default: default_trex_control())
     * @param seed Random seed. A negative value (default: -1) gives a run that is
     *             not reproducible.
     *             Phenotype i (0-based) runs with seed + i, so the phenotypes
     *             draw independent dummies and a single phenotype is
     *             reproduced by a single-phenotype run with that seed.
     * @param verbose If true, print progress messages (default: false)
     */
    TRexBiobankScreeningSelector(
        Eigen::Map<Eigen::MatrixXd>& X,
        Eigen::Map<Eigen::MatrixXd>& Y,
        double tFDR = 0.1,
        TRexBiobankScreeningControl biobank_screening_control = TRexBiobankScreeningControl(),
        ts::TRexScreeningControl screening_control = ts::TRexScreeningControl(),
        tc::TRexControl trex_control = default_trex_control(),
        int seed = -1,
        bool verbose = false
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
     *          1. Run bootstrap-CI T-Rex+Screening: get α̂_C and A_G^(C)(γ, 1)
     *          2. Run ordinary T-Rex+Screening: get α̂ and A_p(0.5, 1)
     *          3. Apply Algorithm 1 decision logic
     *          4. Return selected set (T-Rex+Screening) or run fallback T-REx
     *
     * @return Screening result with selected variables and metadata.
     *
     * @throws std::runtime_error if called with multiple phenotypes
     *         (use screen_phenotypes() instead).
     */
    TRexBiobankScreeningResult screen_phenotype();


    /**
     * @brief Screen all phenotypes in matrix Y using the biobank screening (Algorithm 1).
     *
     * @return Screening results for all phenotypes with selected variables and metadata.
     *
     * @throws std::runtime_error if called without Y matrix (use screen_phenotype() instead).
     */
    std::vector<TRexBiobankScreeningResult> screen_phenotypes();


    // ======================================================================
    // Public Getters and Structures
    // ======================================================================

    /** @brief Old name of TRexBiobankScreeningStatistics.
     *  @deprecated Use TRexBiobankScreeningStatistics. */
    using BiobankScreenTRexStatistics [[deprecated("Use TRexBiobankScreeningStatistics")]] =
        TRexBiobankScreeningStatistics;


    /**
     * @brief Get the Biobank Screen T-REx Result object.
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
     * @brief Apply Algorithm 1's decision logic (Step 2.2).
     *
     * @details Choses between:
     *      - Bootstrap-CI T-Rex+Screening result A_G^(C)(γ, 1) with estimate α̂_C
     *      - Ordinary T-Rex+Screening result A_p(0.5, 1) with estimate α̂
     *      - Fallback T-REx selector result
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
     * @brief Run fallback T-REx selector selector (Algorithm 1, Step 2.3).
     *
     * @param y Phenotype vector.
     * @param phenotype_idx Index of the phenotype being screened.
     *
     * @return Result from T-REx selector.
     */
    TRexBiobankScreeningResult run_fallback_trex_selector(
        const Eigen::VectorXd& y,
        std::size_t phenotype_idx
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

};

/** @brief Old name of TRexBiobankScreeningSelector.
 *  @deprecated Use TRexBiobankScreeningSelector. */
using BiobankScreenTRex [[deprecated("Use TRexBiobankScreeningSelector")]] = TRexBiobankScreeningSelector;

// ===================================================================================
} /* End of namespace trex::trex_selector_methods::ad::trex_biobank_screening */
// ===================================================================================
#endif /* End of TREX_SELECTOR_METHODS_TREX_BIOBANK_SCREENING_HPP */
