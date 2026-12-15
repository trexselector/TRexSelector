// ==================================================================================
// tsolver_mp.hpp
// ==================================================================================
#ifndef TSOLVERS_LINEAR_MODEL_OMP_BASED_TSOLVER_MP_HPP
#define TSOLVERS_LINEAR_MODEL_OMP_BASED_TSOLVER_MP_HPP
// ==================================================================================
/**
* @file tsolver_mp.hpp
*
* @brief Header file for the Terminating Matching Pursuit (T-MP) solver.
*
* @note Atom RE-SELECTION: MP may pick the same atom repeatedly; every pick is
* recorded as a positive entry in get_actions(), so an index can appear in
* several steps while num_additions_ counts only first activations.
* On correlation ties the lowest index wins, which favors real predictors
* over dummies (dummies occupy the upper index range).
*/
// ==================================================================================

// tsolvers includes
#include <tsolvers/ad/linear_model/omp_based/tsolver_omp.hpp>

// ==================================================================================

// Embedded into trex::tsolvers::ad::linear_model::omp_based namespace
namespace trex::tsolvers::ad::linear_model::omp_based {

// ==================================================================================
/**
* @class TSolverMP
*
 * @brief Terminating matching pursuit (T-MP) solver.
 *
 * Each step selects the variable with the largest absolute correlation with the residual and updates
 * the coefficient of this variable alone, after Blumensath and Davies. No least-squares refit takes
 * place, so a step costs one pass over the candidates, and the same variable can be selected in
 * several steps.
*
* @details
* Implements T-MP based on Blumensath & Davies (2008): "Gradient Pursuits" (Section III-A):
* - Selects a single-atom update per iteration
* - Lowest computational complexity: O(np) per iteration
*   - Dominated by the full correlation update X^T r
*   - No matrix-vector products beyond a single column subtraction
*
* Notation convention used throughout this class (differs from paper):
*   y        response vector                       (their: x)
*   X        design matrix (n x p)                 (their: Phi)
*   beta_A   active coefficients                   (their: y_{Gamma^n})
*   r        residual = y - X_A beta_A             (their: r^n)
*   c^n      correlations = X^T r                  (their: g^n)
*   alpha^n  step size = c^n_{i^n}                 (their: a^n)
*   i^n      selected atom index                   (their: lambda^n)
*
* @note T-MP selects the single most correlated atom and updates only its coefficient
*       (Blumensath & Davies, Eq. 3):
*
*         alpha^n = c^n_{i^n} = <r^{n-1}, x_{i^n}>
*
*       For normalized columns ||x_{i^n}||^2 = 1 this is exact. The residual
*       update follows directly (Eq. 5):
*
*         r^n = r^{n-1} - alpha^n * x_{i^n}
*
* @note Unlike OMP, MP may re-select the same atom multiple times. This is by
*       algorithmic design: each step greedily reduces the projection of the
*       residual onto the most correlated direction.
*
* @note The Cholesky factorization inherited from TSolverOMP is intentionally
*       unused. MP requires no matrix factorization — collinearity is handled
*       implicitly via |alpha^n| < eps_ in the outer loop.
*
*  References:
*  -----------
*   S. G. Mallat and Z. Zhang, "Matching pursuits with time-frequency dictionaries," IEEE Trans. Signal
*     Process., vol. 41, no. 12, pp. 3397–3415, 1993, doi: 10.1109/78.258082.
*   F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false discovery rate control,"
*     in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026, pp. 2511–2515.
*/
class TSolverMP : public TSolverOMP {

protected:

    // ==================================================================================
    // TMP specific state variables
    // ==================================================================================

    /**
    * @brief Step size alpha^n = c^{n}_{i^{n}} = <r^{n-1}, x_{i^{n}}> .
    *   Equals the correlation of the selected atom for normalized columns.
    */
    double step_size_{0.0};

    /**
    * @brief Coefficient vector for active variables only.
    *   Updated incrementally: beta_A^{n}[i^{n}] = beta_A^{n-1}[i^{n}] + alpha^{n}.
    *   Size grows by one when a new atom is selected (re-selected atoms
    *   do not extend the vector).
    */
    Eigen::VectorXd active_coefficients_{};

    /** @brief Algorithm variant type. */
    SolverTypeOMPBased algo_type_{SolverTypeOMPBased::TMP};

    // ==================================================================================
    // Constructor protected for inheritance
    // ==================================================================================

    /**
    * @brief Protected constructor for inheritance.
    *
    * @param solver_type Type of the solver.
    */
    explicit TSolverMP(SolverTypeOMPBased solver_type);

public:
    /** @brief The class of the solver in its archive (TSolverBase::archive_class()). */
    const char* archive_class() const noexcept override { return "TSolverMP"; }


    // ==================================================================================
    // Constructor/Destructor
    // ==================================================================================

    /**
    * @brief Construct a TSolverMP object using data and configuration.
    *
    * @param X Map to the predictor matrix (n x p).
    * @param D Map to the dummy predictor matrix (n x num_dummies).
    * @param y Map to the response vector (n x 1).
    * @param options Every other input (TSolverOptions): the preprocessing flags
    *        normalize (each column of X and D scaled to unit L2-norm),
    *        intercept (X, D and y centered, intercept fitted) and verbose
    *        (status and diagnostics during execution), the tolerance and the
    *        tie-breaking (exch_tie_alpha / exch_tie_floor, the
    *        exchangeable-tie band of the greedy solvers).
    */
    TSolverMP(Eigen::Map<Eigen::MatrixXd>& X,
            Eigen::Map<Eigen::MatrixXd>& D,
            Eigen::Map<Eigen::VectorXd>& y,
            const TSolverOptions& options = TSolverOptions{})
        : TSolverOMP(X, D, y, options, SolverTypeOMPBased::TMP) {}

    /**
    * @brief Default constructor for serialization or deferred initialization.
    */
    TSolverMP() : TSolverOMP(SolverTypeOMPBased::TMP) {}

    /** @brief Deleted copy constructor to avoid raw pointer ownership problems. */
    TSolverMP(const TSolverMP&) = delete;

    /** @brief Deleted copy assignment operator to avoid raw pointer ownership problems. */
    TSolverMP& operator=(const TSolverMP&) = delete;

    /** @brief Move constructor (default implementation). */
    TSolverMP(TSolverMP&&) = default;

    /** @brief Deleted move assignment operator to avoid raw pointer ownership problems. */
    TSolverMP& operator=(TSolverMP&&) = delete;

    /** @brief Virtual destructor. */
    ~TSolverMP() override = default;

    // ==================================================================================
    // Main algorithm
    // ==================================================================================

    /**
    * @brief Compute T-MP solution path with single-atom updates and early stopping
    *   based on dummy threshold.
    *
    * @param T_stop    Number of dummies for early stopping threshold
    *                  (0 = full solution path).
    * @param early_stop  If true, stop when count_active_dummies_ >= T_stop.
    *
    * @note Overrides TSolverOMP::execute_step() with T-MP from Blumensath & Davies (2008).
    */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    /** @brief TSolverOMP::get_memory_bytes() plus the active coefficients. */
    std::size_t get_memory_bytes() const noexcept override;

    // ==================================================================================
    // De-/Serialization
    // ==================================================================================

    /** @brief Friend class for Cereal serialization. */
    friend class cereal::access;

    /**
    * @brief Serialize TMP-specific state plus base class state.
    *
    * @tparam Archive  Cereal archive type.
    * @param archive   Output/input archive object.
    *
    * @note X_ and D_ must be reconnected via reconnect() after deserialization.
    */
    template <class Archive>
    void serialize(Archive& archive) {
        archive(
            cereal::base_class<TSolverOMP>(this),
            CEREAL_NVP(step_size_),
            CEREAL_NVP(active_coefficients_)
        );
    }

    /**
    * @brief Save the current T-MP solver/model state to the given file
    *   (binary serialization).
    *
    * @details Must be class-specific because Cereal does not use virtual dispatch.
    *
    * @param filename  Output file path.
    *
    * @note Numerical quantities are saved up to a precision of 1e-12.
    */
    void save(const std::string& filename) const override;

    /**
    * @brief Load a T-MP solver state from file (binary serialization).
    *
    * @param filename  Path to input file.
    * @param X         Map to feature matrix.
    * @param D         Map to dummy matrix.
    *
    * @return Deserialized TSolverMP object reconnected to X and D.
    * @throws std::runtime_error if the file holds the tie-break engine in the text form of another C++
    *         standard library (TSolverBase), or if it is damaged.
    */
    static TSolverMP load(const std::string& filename,
                            Eigen::Map<Eigen::MatrixXd>& X,
                            Eigen::Map<Eigen::MatrixXd>& D);

protected:

    // ==================================================================================
    // MP-Specific Algorithm Components
    // ==================================================================================

    /**
    * @brief Find maximum |correlation| among ALL non-dropped variables.
    *
    * @return Pair of (max_correlation, vector of tied indices at maximum).
    *
    * @note MP override: searches all non-dropped variables to allow re-selection.
    */
    std::pair<double, std::vector<std::size_t>> find_tied_max_correlations() const override;

    /**
    * @brief Update the active set by adding the selected atom.
    *
    * @details Distinguishes between:
    *   - NEW atom: appended to actives_, coefficient slot initialized to 0.
    *   - RE-SELECTED atom: action recorded only; coefficient incremented via
    *     increment_coefficient().
    *
    * @param new_vars  Candidate indices (typically one atom; ties possible).
    *
    * @return Vector of actions for this step (positive index = accepted).
    */
    std::vector<int> update_active_set(const std::vector<std::size_t>& new_vars) override;

    /**
    * @brief Increment coefficient of selected atom: beta_A^{n}[i^{n}] += alpha^{n}.
    *
    * @param atom_idx  Position of selected atom within actives_.
    */
    void increment_coefficient(std::size_t atom_idx);

    /**
    * @brief Update residual: r^{n} = r^{n-1} - alpha^{n} * x_{i^{n}}.
    *
    * @param col_idx  Column index i^{n} of the selected atom in X.
    */
    void subtract_atom(std::size_t col_idx);

    /**
    * @brief Record the sparse path step from active_coefficients_ over actives_.
    */
    void update_beta_path() override;

    /**
    * @brief Update correlations c^{n} = X^T r for ALL non-dropped variables.
    *
    * @note MP override: updates all variables (not just inactives) to allow re-selection.
    */
    void update_correlations() override;

};

/** @brief Old name of TSolverMP.
 *  @deprecated Use TSolverMP. */
using TMP_Solver [[deprecated("Use TSolverMP")]] = TSolverMP;

// ==================================================================================
} /* End of namespace trex::tsolvers::ad::linear_model::omp_based */

#endif /* TSOLVERS_LINEAR_MODEL_OMP_BASED_TSOLVER_MP_HPP */
