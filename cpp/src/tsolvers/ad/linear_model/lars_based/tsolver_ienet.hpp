// ============================================================================
// tsolver_ienet.hpp
// ============================================================================
#ifndef TSOLVERS_LINEAR_MODEL_LARS_BASED_TSOLVER_IENET_HPP
#define TSOLVERS_LINEAR_MODEL_LARS_BASED_TSOLVER_IENET_HPP
// ============================================================================
/**
 * @file tsolver_ienet.hpp
 *
 * @brief Terminating Informed Elastic Net solver via the native pathwise
 * LARS-IEN algorithm (no row augmentation), extending the T-LASSO solver.
 *
 * @details
 *  Implements the Informed Elastic Net (IEN) Lagrangian
 *
 *      L(beta) = 1/2 ||y - X beta||^2 + lambda1 ||beta||_1
 *                + (lambda2/2) sum_m (1_m^T beta)^2 / p_m
 *
 *  over M disjoint variable groups G_1, ..., G_M as a terminating LARS-type
 *  path algorithm, absorbing the rank-M group penalty W = sum_m 1_m 1_m^T/p_m
 *  directly into the algorithm state (LARS-IEN):
 *
 *  - Modified correlations  c_j = x_j^T r - (lambda2/p_m) sigma_m with the
 *    group sums sigma_m = sum_{i in G_m} beta_i maintained as O(M)
 *    bookkeeping (no augmented residual, no split state, no d1/d2 scaling;
 *    r stays in the observation space R^n).
 *  - Group Gram matrix G_A = X_A^T X_A + lambda2 W_A maintained through its
 *    Cholesky factor: the rank-1 update adds the within-group coupling
 *    lambda2/p_m to the cross-products of same-group active members and to
 *    the new diagonal entry. The downdate is penalty-agnostic (Givens), so
 *    the shared T-LASSO drop machinery applies unchanged.
 *  - Joining rate of an inactive variable j in G_m along the equiangular
 *    direction:  a_j = x_j^T u + (lambda2/p_m) tau_m,  where
 *    tau_m = sum_{i in G_m ∩ A} w_i is the group direction sum. The coupling
 *    term reflects the drift of sigma_m along the step (equivalently, the
 *    penalty-row component of the augmented-system inner product); it
 *    vanishes only when G_m has no active members.
 *  - Coefficients are in the natural parameterization (no back-transform);
 *    lambda_ records Cmax per step, which equals lambda1 at the breakpoints.
 *
 *  Dummy handling (T-Rex+GVS convention, identical to TSolverIENETAug):
 *  D consists of w = L/p layers of p columns; dummy column j of every layer
 *  belongs to the same group as original variable j and contributes to the
 *  same group sum; the group size p_m remains the REAL group size.
 *
 *  Degenerate cases: lambda2 == 0 reduces exactly to T-LASSO; all-singleton
 *  groups give the isotropic elastic net penalty (per-variable ridge)
 *  WITHOUT the Zou-Hastie augmented scaling of TSolverENET.
 *
 *  Equivalence: the path coincides with T-LASSO run on the pure Theorem-1
 *  augmented system [X; B], [y; 0_M] WITHOUT re-normalization of the
 *  augmented columns — exactly what TSolverIENETAug builds (both solvers
 *  standardize the DATA blocks before augmentation and leave the penalty
 *  rows raw), so the two produce identical solution paths.
 */
// ============================================================================

// std includes
#include <string>
#include <vector>

// Cereal includes
#include <cereal/cereal.hpp>
#include <cereal/archives/portable_binary.hpp>
#include <cereal/types/vector.hpp>
#include <cereal/types/base_class.hpp>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>

// ============================================================================

// Embedded into namespace trex::tsolvers::ad::linear_model::lars_based
namespace trex::tsolvers::ad::linear_model::lars_based {

// ============================================================================

/**
 * @brief Terminating informed elastic net (T-IENET) solver, computed along the native LARS-IEN path.
 *
 * The ridge part of the penalty acts on the groups of variables (the group-ridge penalty) with the
 * weight `lambda2`, and the solver makes no augmented copy of the data. The T-Rex+GVS selector runs it
 * for the type IEN with the solver type TIENET.
 *
 *  References:
 *  -----------
 *   J. Machkour, M. Muma, and D. P. Palomar, "The informed elastic net for fast grouped variable selection
 *     and FDR control in genomics research," in Proc. IEEE 9th Int. Workshop Comput. Adv. Multi-Sensor Adapt.
 *     Process. (CAMSAP), 2023, pp. 466–470, doi: 10.1109/CAMSAP58249.2023.10403489.
 *   H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R. Stat. Soc. Ser.
 *     B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005, doi: 10.1111/j.1467-9868.2005.00503.x.
 *   B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann. Statist., vol. 32,
 *     no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
 *   J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
 *     high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
 *     Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
 */
class TSolverIENET: public TSolverLARS {

protected:
    // ============================================================================
    // IEN specific state variables
    // ============================================================================

    /** @brief Group-ridge parameter lambda2 (>= 0). */
    double lambda2_{0.0};

    /** @brief 0-based group id per original variable (length p). */
    Eigen::VectorXi groups_;

    /** @brief Number of disjoint groups M. */
    std::size_t M_{0};

    /** @brief Unified group id per column of [X D] (dummy layers share the
     *  group of their originating variable). */
    std::vector<int> group_of_unified_{};

    /** @brief REAL group sizes p_m (dummy copies do not enlarge p_m). */
    Eigen::VectorXd group_size_{};

    /** @brief Precomputed lambda2 / p_m per group. */
    Eigen::VectorXd l2_over_pm_{};

    /** @brief Group sums sigma_m = sum_{i in G_m} beta_i (reals + dummy
     *  copies), maintained incrementally along the path. */
    Eigen::VectorXd group_sums_{};

    /** @brief Per-step group direction sums tau_m = sum_{i in G_m ∩ A} w_i. */
    Eigen::VectorXd group_dir_sums_{};

    // ============================================================================
    // Protected constructor for inheritance
    // ============================================================================
    /**
     * @brief Protected constructor for derived classes.
     * @param solver_type Algorithm variant as SolverTypeLarsBased enum.
     */
    explicit TSolverIENET(SolverTypeLarsBased solver_type) :
                           TSolverLARS(solver_type) {}

public:
    /** @brief The class of the solver in its archive (TSolverBase::archive_class()). */
    const char* archive_class() const noexcept override { return "TSolverIENET"; }

    // ============================================================================
    // Constructors / Destructors
    // ============================================================================

    /**
     * @brief Construct a new T-IENET solver with data, groups, and
     * configuration.
     *
     * @param X         Predictor matrix (n x p).
     * @param D         Dummy matrix (n x L) with L a multiple of p for
     *                  lambda2 > 0; dummy column j of each layer shares
     *                  original variable j's group.
     * @param y         Response vector (size n).
     * @param groups    0-based contiguous group ids in [0, M-1], length p.
     * @param options   Every other input (TSolverOptions); this solver reads
     *                  lambda2, the group-ridge (L2) regularization parameter
     *                  (>= 0), and the preprocessing flags normalize (unit
     *                  L2-norm columns, default true), intercept (centering,
     *                  default true), verbose (detailed status, default
     *                  false) and scaling_mode (L2 or z-score, default L2).
     */
    TSolverIENET(Eigen::Map<Eigen::MatrixXd>& X,
                  Eigen::Map<Eigen::MatrixXd>& D,
                  Eigen::Map<Eigen::VectorXd>& y,
                  const Eigen::VectorXi& groups,
                  const TSolverOptions& options = TSolverOptions{});

    /**
     * @brief Default constructor for Cereal deserialization.
     */
    TSolverIENET() : TSolverLARS(SolverTypeLarsBased::TIENET) {}

    /** @brief Deleted copy constructor. */
    TSolverIENET(const TSolverIENET&) = delete;

    /** @brief Deleted copy assignment. */
    TSolverIENET& operator=(const TSolverIENET&) = delete;

    /** @brief Default move constructor. */
    TSolverIENET(TSolverIENET&&) = default;

    /** @brief Deleted move assignment. */
    TSolverIENET& operator=(TSolverIENET&&) = delete;

    /** @brief Virtual destructor. */
    ~TSolverIENET() override = default;

    // ============================================================================
    // Core Algorithm Execution
    // ============================================================================

    /**
     * @brief Execute the T-IENET solution path with zero-crossing removal and
     * dummy tracking (LARS-IEN with the T-LASSO drop machinery).
     *
     * @param T_stop     Number of dummies for early stopping threshold
     *                   (0 = full path).
     * @param early_stop If true, stop when count_active_dummies_ >= T_stop.
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    // ============================================================================
    // Output & Accessors
    // ============================================================================

    /** @brief Group-ridge parameter used. */
    double get_lambda2() const noexcept { return lambda2_; }

    /** @brief 0-based group id per original variable (length p). */
    const Eigen::VectorXi& get_groups() const noexcept { return groups_; }

    /** @brief Number of disjoint groups M. */
    std::size_t get_num_groups() const noexcept { return M_; }

    /** @brief Current group sums sigma_m (valid after execute_step()). */
    const Eigen::VectorXd& get_group_sums() const noexcept { return group_sums_; }

    /** @brief TSolverLARS::get_memory_bytes() plus the group map and the per-group
     *  sizes, penalty weights and sums. */
    std::size_t get_memory_bytes() const noexcept override;

    // ============================================================================
    // Serialization & State Management
    // ============================================================================

    friend class cereal::access;

    /**
     * @brief Serialize all internal T-IENET solver state except input
     * matrices.
     *
     * @tparam Archive Cereal archive type.
     * @param archive  Output/input archive object.
     */
    template<class Archive>
    void serialize(Archive& archive) {
        archive(
            cereal::base_class<TSolverLARS>(this),
            CEREAL_NVP(lambda2_),
            CEREAL_NVP(groups_),
            CEREAL_NVP(M_),
            CEREAL_NVP(group_of_unified_),
            CEREAL_NVP(group_size_),
            CEREAL_NVP(l2_over_pm_),
            CEREAL_NVP(group_sums_),
            CEREAL_NVP(group_dir_sums_)
        );
    }

    /**
     * @brief Save solver state to file (binary serialization).
     * @param filename Output file path.
     */
    void save(const std::string& filename) const override;

    /**
     * @brief Load solver state from file and reconnect to data matrices.
     * @param filename Path to input file.
     * @param X        Map to feature matrix.
     * @param D        Map to dummy matrix.
     * @return Deserialized TSolverIENET connected to X and D.
     * @throws std::runtime_error if the file holds the tie-break engine in the text form of another C++
     *         standard library (TSolverBase), or if it is damaged.
     */
    static TSolverIENET load(const std::string& filename,
                              Eigen::Map<Eigen::MatrixXd>& X,
                              Eigen::Map<Eigen::MatrixXd>& D);

protected:
    // ============================================================================
    // IEN-specific path machinery
    // ============================================================================

    /**
     * @brief Active set update with the IEN Cholesky rank-1 update: the
     * cross-products of same-group active members and the new diagonal entry
     * receive the within-group coupling lambda2 / p_m. Mirrors
     * TSolverLARS::update_active_set otherwise (collinear rejection via the
     * pivot guard, sign tracking, dummy counting).
     *
     * @param new_vars Candidate indices for addition.
     * @return Vector of actions for this step.
     */
    std::vector<int> update_active_set_ienet(const std::vector<std::size_t>& new_vars);

    /**
     * @brief IEN Cholesky rank-1 update for the group Gram matrix
     * G_A = X_A^T X_A + lambda2 W_A (needs the entering variable's index for
     * its group, hence not an override of the column-only update_R()).
     *
     * @param j_new Entering unified column index.
     * @param eps   Numerical tolerance for collinearity detection.
     * @return Updated (k+1 x k+1) upper-triangular Cholesky factor.
     */
    Eigen::MatrixXd update_R_ienet(std::size_t j_new, double eps);

    /**
     * @brief Compute the group direction sums tau_m = sum_{i in G_m ∩ A} w_i
     * for the current step (O(q_k)).
     */
    void compute_group_dir_sums(const Eigen::Ref<const Eigen::VectorXd>& w_A);

    /**
     * @brief Maximal feasible step size with the IEN joining rate
     * a_j = x_j^T u + (lambda2/p_m) tau_m (the group-coupling term reflects
     * the drift of sigma_m along the step).
     *
     * @param Cmax Current maximal modified correlation.
     * @param u    Equiangular predictor combination (observation space).
     * @return Pair of {gamma, projection vector a over inactives}. With the active set at its
     *         bound gamma is the full least-squares step Cmax / A_A, and no step is longer
     *         (R lars).
     */
    std::pair<double, Eigen::VectorXd> compute_step_size_ienet(
        double Cmax,
        const Eigen::Ref<const Eigen::VectorXd>& u) const;

    /**
     * @brief Update modified correlations incrementally
     * (c_j -= gamma * a_j with Kahan compensation) or refresh them fully as
     * c_j = x_j^T r - (lambda2/p_m) sigma_m every kahan_refresh_interval_
     * steps. Assumes group_sums_ are already advanced to the current step.
     */
    void update_correlations_ienet(double gamma,
                               const Eigen::Ref<const Eigen::VectorXd>& a);

    /**
     * @brief Refresh the modified correlation of a variable removed from the
     * active set (overrides the plain-residual default of T-LASSO).
     */
    void refresh_dropped_correlation(std::size_t dropped_var) override;
};

/** @brief Old name of TSolverIENET.
 *  @deprecated Use TSolverIENET. */
using TIENET_Solver [[deprecated("Use TSolverIENET")]] = TSolverIENET;

// ============================================================================
} /* End of namespace trex::tsolvers::ad::linear_model::lars_based */

// ============================================================================
// Cereal polymorphic registration
// ============================================================================
// The type is registered in tsolver_ienet.cpp, so its serialization code is
// compiled once. The macro below links that source into every program that
// includes this header.
#include <cereal/types/polymorphic.hpp>
CEREAL_FORCE_DYNAMIC_INIT(trex_tienet_solver)

#endif /* End of TSOLVERS_LINEAR_MODEL_LARS_BASED_TSOLVER_IENET_HPP */
