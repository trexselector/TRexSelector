// ==================================================================================
// tsolver_gp.hpp
// ==================================================================================
#ifndef TSOLVERS_LINEAR_MODEL_OMP_BASED_TSOLVER_GP_HPP
#define TSOLVERS_LINEAR_MODEL_OMP_BASED_TSOLVER_GP_HPP
// ==================================================================================
/**
 * @file tsolver_gp.hpp
 *
 * @brief Header file for the Terminating Gradient Pursuit (T-GP) solver.
 *
 * @details The TSolverGP class implements the T-GP algorithm for variable selection
 * in linear regression, with support for dummy variable driven early stopping, as
 * necessary for the T-Rex framework.
 * It inherits state management, standardization, and diagnostics from the TSolverOMP
 * class.
 */
// ===================================================================================

// tsolvers includes
#include <tsolvers/ad/linear_model/omp_based/tsolver_omp.hpp>

// ===================================================================================

// Embedded into trex::tsolvers::ad::linear_model::omp_based namespace
namespace trex::tsolvers::ad::linear_model::omp_based {

// ==================================================================================
/**
* @class TSolverGP
*
 * @brief Terminating gradient pursuit (T-GP) solver.
 *
 * Each step selects a variable as T-OMP does and then moves the coefficients of the active set along
 * the gradient with the optimal step size, in place of the least-squares refit, after Blumensath and
 * Davies. The same variable can be selected in several steps.
*
* @details
* Implements T-GP based on Blumensath & Davies (2008): "Gradient Pursuits" (Section III-B):
* - Gradient-based directional updates instead of orthogonal projections
* - Computational complexity: O(np + nk) per iteration
*   - Dominated by O(np) for correlation updates (X^T r)
*   - Avoids the O(nk + k^3) Cholesky solve required by OMP
* - All T-OMP infrastructure usable: dummy variables, early stopping, path tracking
*
* Notation convention used throughout this class (differs from paper):
*   y        response vector                       (their: x)
*   X        design matrix (n x p)                 (their: Phi)
*   X_A      active columns of X                   (their: Phi_{Gamma^n})
*   beta_A   active coefficients                   (their: y_{Gamma^n})
*   r        residual = y - X_A beta_A             (their: r^n)
*   c^n_A    active correlations = X_A^T r         (their: g^n_{Gamma^n})
*   d^n      update direction (k x 1)              (their: d^n_{Gamma^n})
*   p^n      projected direction = X_A d^n         (their: c^n)
*   alpha^n  step size                             (their: a^n)
*   G        Gram matrix = X_A^T X_A               (their: G_{Gamma^n})
*
* @note T-GP sets the direction to the active correlations (Blumensath & Davies, Eq. 7):
*
*         d^n = c^n_A
*
*       followed by the optimal step size (Eq. 8):
*
*         alpha^n = <r^{n-1}, p^n> / ||p^n||^2,   p^n = X_A d^n
*
* @note Unlike OMP, GP may select the same atom multiple times if the residual is not
*       sufficiently orthogonal to previously selected atoms. This is by design and
*       allows GP to auto-calibrate how many directional updates it needs per atom.
*
* @note The Cholesky factorization inherited from TSolverOMP is intentionally unused.
*       Collinearity is handled implicitly: collinear variables produce ||p^n||^2 ≈ 0,
*       which drives alpha^n ≈ 0 and terminates progress on that variable.
*
*  References:
*  -----------
*   T. Blumensath and M. E. Davies, "Gradient pursuits," IEEE Trans. Signal Process., vol. 56, no. 6,
*     pp. 2370–2382, 2008, doi: 10.1109/TSP.2007.916124.
*   F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false discovery rate control,"
*     in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026, pp. 2511–2515.
*/
class TSolverGP : public TSolverOMP {

protected:

    // ==================================================================================
    // TGP specific state variables
    // ==================================================================================

    /**
     * @brief Update direction for active variables d^{n} = c^{n}_A.
     * Size matches actives_.size().
     */
    Eigen::VectorXd direction_{};

    /**
     * @brief Projected direction p^{n} = X_A * d^{n}.
     * Used for step size computation and residual update.
     */
    Eigen::VectorXd projected_direction_{};

    /**
     * @brief Step size alpha^{n} for current directional update.
     *   Computed as alpha^{n} = <r^{n-1}, p^{n}> / ||p^{n}||^2.
     */
    double step_size_{0.0};

    /**
     * @brief Current coefficient vector for active variables only.
     * Updated incrementally: beta^{n}_A = beta^{n-1}_A + alpha^{n} * d^{n}.
     */
    Eigen::VectorXd active_coefficients_{};

    // ==================================================================================
    // Constructor protected for inheritance
    // ==================================================================================

    /** @brief Protected constructor for inheritance.
     *
     *  @param solver_type Type of the solver.
     */
    explicit TSolverGP(SolverTypeOMPBased solver_type);

public:
    /** @brief The class of the solver in its archive (TSolverBase::archive_class()). */
    const char* archive_class() const noexcept override { return "TSolverGP"; }


    // ==================================================================================
    // Constructor/Destructor
    // ==================================================================================

    /**
     * @brief Construct a new TSolverGP object using data and configuration.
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
    TSolverGP(Eigen::Map<Eigen::MatrixXd>& X,
               Eigen::Map<Eigen::MatrixXd>& D,
               Eigen::Map<Eigen::VectorXd>& y,
               const TSolverOptions& options = TSolverOptions{})
        : TSolverOMP(X, D, y, options, SolverTypeOMPBased::TGP) {}

    /**
     * @brief Default constructor for serialization or deferred initialization.
     */
    TSolverGP() : TSolverOMP(SolverTypeOMPBased::TGP) {}

    /** @brief Deleted copy constructor to avoid raw pointer ownership problems. */
    TSolverGP(const TSolverGP&) = delete;

    /** @brief Deleted copy assignment operator to avoid raw pointer ownership problems. */
    TSolverGP& operator=(const TSolverGP&) = delete;

    /** @brief Move constructor (default implementation). */
    TSolverGP(TSolverGP&&) = default;

    /** @brief Deleted move assignment operator to avoid raw pointer ownership problems. */
    TSolverGP& operator=(TSolverGP&&) = delete;

    /** @brief Virtual destructor. */
    ~TSolverGP() override = default;


    // ==================================================================================
    // Main algorithm and Overrides
    // ==================================================================================

    /**
     * @brief Compute T-GP solution path with gradient-based directional updates and
     *        early stopping based on dummy threshold.
     *
     * @param T_stop Number of dummies for early stopping threshold (0 = full solution path,
     *               default).
     * @param early_stop If true, stop when count_active_dummies_ >= T_stop.
     *
     * @note Overrides base class T-OMP with T-GP from Blumensath & Davies (2008).
     *       Uses gradient direction d^n = c^n_A instead of orthogonal projections.
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    /** @brief TSolverOMP::get_memory_bytes() plus the direction, its projection and
     *  the active coefficients. */
    std::size_t get_memory_bytes() const noexcept override;

    // ==================================================================================
    // De-/Serialization
    // ==================================================================================

    /** @brief Friend class for Cereal serialization. */
    friend class cereal::access;

    /**
     * @brief Serialize TGP-specific state plus base class state.
     *
     * @details Must be class specific implemented because Cereal does not use virtual dispatch.
     * When you write oarchive(*this), cereal resolves the serialize template based on the
     * static type of *this at the call site — not the runtime type.
     *
     * @tparam Archive Cereal archive type.
     *
     * @param archive Output/input archive object.
     *
     * @note X_ and D_ must be reconnected via reconnect() after deserialization.
     */
    template <class Archive>
    void serialize(Archive& archive) {
        archive(
            cereal::base_class<TSolverOMP>(this),
            CEREAL_NVP(direction_),
            CEREAL_NVP(projected_direction_),
            CEREAL_NVP(step_size_),
            CEREAL_NVP(active_coefficients_)
        );
    }

    /**
     * @brief Save the current TGP solver/model state to the given file (binary serialization).
     *
     * @details Must be class specific implemented because Cereal does not use virtual dispatch.
     * When you write oarchive(*this), cereal resolves the serialize template based on the static
     * type of *this at the call site — not the runtime type.
     *
     * @param filename Output file path.
     *
     * @note Numerical quantities are saved up to a precision of 1e-12.
     */
    virtual void save(const std::string& filename) const override;

    /**
     * @brief Load a TGP solver state from file (binary serialization)
     *
     * @param filename Path to input file.
     * @param X Map to feature matrix.
     * @param D Map to dummy matrix.
     *
     * @return Deserialized TSolverGP object connected to X.
     * @throws std::runtime_error if the file holds the tie-break engine in the text form of another C++
     *         standard library (TSolverBase), or if it is damaged.
     */
    static TSolverGP load(const std::string& filename,
                           Eigen::Map<Eigen::MatrixXd>& X,
                           Eigen::Map<Eigen::MatrixXd>& D);

protected:

    // ==================================================================================
    // GP-Specific Algorithm Components
    // ==================================================================================

    /**
     * @brief Compute gradient direction for active variables: d^{n} = c^{n}_A.
     *
     * @note Overriden by descendant TSolverACGP to add conjugate correction.
     */
    virtual void compute_gradient_direction();

    /** @brief Old name of compute_gradient_direction(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use compute_gradient_direction(). */
    [[deprecated("Use compute_gradient_direction()")]]
    virtual void computeGradientDirection() final { return compute_gradient_direction(); }

    /**
     * @brief Project direction into data space: c^{n} = X_A * d^{n}.
     *
     * @note Used for step size computation and residual updates.
     */
    void project_direction();

    /**
     * @brief Compute step size alpha^{n} for current directional update.
     *
     * @details Here: alpha^{n} = <r^{n-1}, c^{n}> / ||c^{n}||^2.
     * Returns 0 if ||p^{n}||^2 < eps^2 (implicit collinerity check).
     *
     * @return Step size alpha^{n} for directional update.
     */
    double compute_step_size();

    /**
     * @brief Update active coefficients: beta_A^n = beta_A^{n-1} + alpha^n * d^n.
     */
    void update_active_coefficients();

    // ==================================================================================
    // Overrides of Base Class Methods
    // ==================================================================================

    /**
     * @brief Find maximum |correlation| among ALL non-dropped variables.
     *
     * @return Pair of (max_correlation, vector of tied indices at maximum).
     *
     * @note GP override: searches all non-dropped variables to allow re-selection.
     *       Base class only searches inactives.
     */
    std::pair<double, std::vector<std::size_t>> find_tied_max_correlations() const override;

    /**
     * @brief Update the active set by adding new variables.
     *
     * @details For GP, distinguishes between:
     *          - New atoms: Add directly to active set (no Cholesky check).
     *          - Re-selected atoms: Record action only (coefficients updated via gradient step).
     *
     *          Supports batch additions when multiple atoms are tied at maximum
     *          correlation |c^{n}|.
     *
     * @note No Cholesky factorization is performed. Collinearity is handled
     *       implicitly via ||p^n||^2 ≈ 0 in compute_step_size().
     *
     * @param new_vars Candidate indices for addition (may contain multiple tied atoms).
     *
     * @return Vector of actions for this step: positive index = accepted (no drops in pure GP).
     */
    std::vector<int> update_active_set(const std::vector<std::size_t>& new_vars) override;

    /**
     * @brief Update residual using GP directional update:
     *        r^{n} = r^{n-1} - alpha_n * p^{n}.
     *
     * @note GP override: uses incremental directional update instead of full recomputation.
     */
    void update_residuals() override;

    /**
     * @brief Record the sparse path step from active_coefficients_ over actives_.
     *
     * @note GP override: avoids Cholesky solve, directly uses active_coefficients_.
     */
    void update_beta_path() override;

    /**
     * @brief Update correlations c^{n} = X^{T} r^{n} for ALL non-dropped variables.
     *
     * @note GP override: computes for all variables (not just inactives) to allow re-selection.
     *       Base class TSolverOMP only updates inactives.
     */
    void update_correlations() override;

};

/** @brief Old name of TSolverGP.
 *  @deprecated Use TSolverGP. */
using TGP_Solver [[deprecated("Use TSolverGP")]] = TSolverGP;

// ==================================================================================
} /* End of namespace trex::tsolvers::ad::linear_model::omp_based */

#endif /* TSOLVERS_LINEAR_MODEL_OMP_BASED_TSOLVER_GP_HPP */
