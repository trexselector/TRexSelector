// =============================================================================
//  tsolver_lasso.hpp
// =============================================================================
#ifndef TSOLVERS_TSOLVER_LASSO_HPP
#define TSOLVERS_TSOLVER_LASSO_HPP
// =============================================================================
/**
 * @file tsolver_lasso.hpp
 *
 * @brief Header file for the Terminating LASSO (T-LASSO) solver class,
 * extending T-LARS solver.
 */
// =============================================================================

// std includes
#include <string>
#include <utility>
#include <vector>

// Cereal includes
#include <cereal/cereal.hpp>
#include <cereal/types/base_class.hpp>
#include <cereal/archives/portable_binary.hpp>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>

// =============================================================================

// Embed into trex::tsolvers::ad::linear_model::lars_based namespace
namespace trex::tsolvers::ad::linear_model::lars_based {

// =============================================================================

/**
 * @brief Terminating LASSO (T-LASSO) solver.
 *
 * The solver follows the LARS-LASSO path, the exact LASSO path up to its stop. A variable whose
 * coefficient crosses zero leaves the active set and can enter again later. The actions report an
 * entry with a positive index and a removal with a negative one.
 *
 * @details
 *  Implements T-LASSO regression by extending T-LARS with variable removal
 *  logic:
 *  - Monitors coefficient sign changes during T-LARS steps
 *  - Removes variables when coefficients cross zero (L1 penalty enforcement)
 *  - Performs Cholesky downdate using Givens rotations for numerical stability
 *  - Supports variable cycling (add → remove → re-add sequences)
 *  - Tracks dummy variables for the variable selection of the T-Rex selector
 *  - Supports early stopping when T_stop dummies enter active set
 *  - Produces exact T-LASSO solution path equivalent to standard LASSO
 *
 *   Algorithm Overview:
 *   1. Perform standard T-LARS step (add variable with max absolute
 *       correlation)
 *   2. Compute two step sizes:
 *      - gamma_lars: Standard T-LARS step size to next variable entry
 *      - gamma_sign: Distance to first coefficient zero-crossing
 *   3. Take minimum gamma = min(gamma_lars, gamma_sign)
 *   4. If gamma = gamma_sign:
 *      - Remove all zero-crossing variables from active set
 *      - Downdate Cholesky factor R using Givens rotations
 *      - Record removal actions (negative indices)
 *   5. Track dummy variable entries for early stopping
 *   6. Repeat until stopping criteria met
 *
 *   Stopping Criteria:
 *   - Active set becomes empty
 *   - Maximum correlation falls below 100·eps
 *   - Early stopping: count_active_dummies >= T_stop
 *   - Maximum steps reached (maxSteps_)
 *
 *   Cycling Behavior:
 *   High cycling ratios (num_removals / num_additions > 0.5) may indicate:
 *   - Strong collinearity in design matrix
 *   - Numerical instability in updates/downdates
 *   - Need for regularization parameter tuning
 *
 *  References:
 *  -----------
 *   R. Tibshirani, "Regression shrinkage and selection via the lasso," J. R. Stat. Soc. Ser. B Stat.
 *     Methodol., vol. 58, no. 1, pp. 267–288, 1996, doi: 10.1111/j.2517-6161.1996.tb02080.x.
 *   B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann. Statist., vol. 32,
 *     no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
 *   M. R. Osborne, B. Presnell, and B. A. Turlach, "On the LASSO and its dual," J. Comput. Graph. Statist.,
 *     vol. 9, no. 2, pp. 319–337, 2000, doi: 10.1080/10618600.2000.10474883.
 *   J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
 *     high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
 *     Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
 */
class TSolverLASSO: public TSolverLARS {

protected:

    // ==========================================================================
    // T-LASSO specific state variables
    // ==========================================================================


    // ==================================================================================
    // Constructor protected for inheritance
    // ==================================================================================
    /**
     * @brief Protected constructor for inheritance by derived classes.
     *
     * @param solver_type Algorithm variant as SolverTypeLarsBased enum
     *                   (e.g., SolverTypeLarsBased::TLASSO).
     */
    explicit TSolverLASSO(SolverTypeLarsBased solver_type) :
                            TSolverLARS(solver_type) {}

    /**
     * @brief Data constructor of a reader that starts with a drop set, the internal hook of the solvers by
     *        row augmentation (see the matching constructor of TSolverLARS).
     * @param X Design matrix of the augmented system (n x p), not copied.
     * @param D Dummy matrix of the augmented system (n x L), not copied.
     * @param y Response of the augmented system.
     * @param options Options of a reader: normalize and intercept off.
     * @param preset_dropped Unified column indices (< p + L), in the order of the twin's drop set.
     */
    TSolverLASSO(Eigen::Map<Eigen::MatrixXd>& X,
                  Eigen::Map<Eigen::MatrixXd>& D,
                  Eigen::Map<Eigen::VectorXd>& y,
                  const TSolverOptions& options,
                  std::vector<std::size_t> preset_dropped)
        : TSolverLARS(X, D, y, options, SolverTypeLarsBased::TLASSO, std::move(preset_dropped)) {}

    // The solvers by row augmentation build their inner solver through the hook above
    friend class TSolverENETAug;
    friend class TSolverIENETAug;

public:
    /** @brief The class of the solver in its archive (TSolverBase::archive_class()). */
    const char* archive_class() const noexcept override { return "TSolverLASSO"; }

    // ==========================================================================
    // Constructors/Destructors
    // ==========================================================================

    /**
     * @brief Construct a new T-LASSO solver with data and configuration.
     *
     * @param X Predictor matrix (n x p).
     * @param D Dummy matrix (n x num_dummies).
     * @param y Response vector (size n).
     * @param options Every other input (TSolverOptions): the preprocessing flags
     *        normalize (unit L2-norm columns, default true), intercept
     *        (centering, default true), verbose (detailed status and
     *        diagnostics, default false) and scaling_mode (L2 or z-score,
     *        default L2), the tolerance and the tie-breaking.
     */
    TSolverLASSO(Eigen::Map<Eigen::MatrixXd>& X,
                  Eigen::Map<Eigen::MatrixXd>& D,
                  Eigen::Map<Eigen::VectorXd>& y,
                  const TSolverOptions& options = TSolverOptions{})
        : TSolverLARS(X, D, y, options, SolverTypeLarsBased::TLASSO) {}

    /**
     * @brief Default constructor for serialization or deferred initialization.
     */
    TSolverLASSO() : TSolverLARS(SolverTypeLarsBased::TLASSO) {}

    /**
     * @brief Deleted copy constructor to avoid raw pointer ownership problems.
     */
    TSolverLASSO(const TSolverLASSO&) = delete;

    /**
     * @brief Deleted copy assignment operator to avoid raw pointer ownership problems.
     */
    TSolverLASSO& operator=(const TSolverLASSO&) = delete;

    /**
     * @brief Move constructor (defaulted).
     */
    TSolverLASSO(TSolverLASSO&&) = default;

    /**
     * @brief Deleted move assignment operator to avoid raw pointer ownership problems.
     */
    TSolverLASSO& operator=(TSolverLASSO&&) = delete;

    /** @brief Virtual destructor. */
    ~TSolverLASSO() override = default;


    // ==========================================================================
    // Core Algorithm Execution
    // ==========================================================================

    /**
     * @brief Execute T-LASSO solution path with zero-crossing detection
     *        and dummy tracking.
     *
     * @param T_stop Number of dummies for early stopping threshold
     *               (0 = full solution path, default).
     * @param early_stop If true, stop when count_active_dummies_ >= T_stop. Default true.
     *
     * @note Overrides base T-LARS execute_step() with variable removal logic.
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;


    // ==========================================================================
    // Output & Accessors
    // ==========================================================================

    // ============================================================================
    // Serialization & State Management
    // ============================================================================

    friend class cereal::access;

    /**
     * @brief Serialize all internal T-LASSO solver state except for input matrices.
     *
     * @tparam Archive Cereal archive type (e.g., cereal::PortableBinaryOutputArchive).
     *
     * @param archive  Output/input archive object.
     */
    template<class Archive>
    void serialize(Archive& archive) {
        archive(
            cereal::base_class<TSolverLARS>(this)
        );
    }

    /**
     * @brief Save T-LASSO solver/model state to file (binary serialization).
     *
     * @details Must be class specific implemented because Cereal does not use virtual dispatch.
     * When you write oarchive(*this), cereal resolves the serialize template based on the static
     * type of *this at the call site — not the runtime type.
     *
     * @param filename Output file path for checkpoint.
     */
    void save(const std::string& filename) const override;

    /**
     * @brief Load T-LASSO solver state from file (binary serialization).
     *
     * @param filename Path to input file.
     * @param X Map to feature matrix.
     * @param D Map to dummy matrix.
     *
     * @return Deserialized TSolverLASSO object connected to X and ready for
     *         warm-start.
     * @throws std::runtime_error if the file holds the tie-break engine in the text form of another C++
     *         standard library (TSolverBase), or if it is damaged.
     */
    static TSolverLASSO load(const std::string& filename,
                              Eigen::Map<Eigen::MatrixXd>& X,
                              Eigen::Map<Eigen::MatrixXd>& D);

};

/** @brief Old name of TSolverLASSO.
 *  @deprecated Use TSolverLASSO. */
using TLASSO_Solver [[deprecated("Use TSolverLASSO")]] = TSolverLASSO;

// =============================================================================
} // End of namespace trex::tsolvers::ad::linear_model::lars_based

// =============================================================================
// Cereal polymorphic registration
// =============================================================================
// Required to serialize a TSolverLASSO held through a TSolverLARS pointer
// (e.g. TSolverENETAug's inner solver). The type is registered in
// tsolver_lasso.cpp, so its serialization code is compiled once. The macro
// below links that source into every program that includes this header.
#include <cereal/types/polymorphic.hpp>
CEREAL_FORCE_DYNAMIC_INIT(trex_tlasso_solver)

#endif /* TSOLVERS_TSOLVER_LASSO_HPP */
