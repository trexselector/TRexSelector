// ===================================================================================
// tsolver_lars.hpp
// ===================================================================================
#ifndef TSOLVERS_LINEAR_MODEL_LARS_BASED_TSOLVER_LARS_HPP
#define TSOLVERS_LINEAR_MODEL_LARS_BASED_TSOLVER_LARS_HPP
// ===================================================================================
/**
 * @file tsolver_lars.hpp
 *
 * @brief Header file for the Terminating Least Angle Regression (T-LARS) solver.
 *
 * @details The TSolverLARS class implements the T-LARS algorithm for variable
 * selection in linear regression, with support for dummy variable augmentation.
 * It inherits state management, standardization, and diagnostics from the
 * TSolverBase class.
 *
 * Furthermore, it serves as mother class for:
 * - TLASSO_solver,
 * - TSTEPWISE_solver,
 * - TENET_solver,
 * - TIENET_solver.
 */
// ===================================================================================

// std includes
#include <string>
#include <utility>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// Cereal includes
#include <cereal/archives/portable_binary.hpp>
#include <cereal/types/base_class.hpp>
#include <cereal/types/polymorphic.hpp>

// TSolver Base class include
#include <tsolvers/ad/tsolver_base.hpp>

// ===================================================================================

// Embedded into trex::tsolvers::ad::linear_model::lars_based namespace
namespace trex::tsolvers::ad::linear_model::lars_based {

// ===================================================================================

/**
 * @brief Enumerates all supported T-Solver family algorithms with
 * step-wise solution path based on the Least Angle Regression (LARS) framework.
 *
 * Used for algorithm selection, configuration, and logging/reporting.
 */
enum class SolverTypeLarsBased: int {
    TLARS      = 0,       // Terminating Least Angle Regression (T-LARS)
    TLASSO     = 1,       // T-LARS/LASSO with variable removal
    TSTEPWISE  = 2,       // T-Stepwise selection (forward stepwise without variable removal)
    TENET      = 3,       // T-Elastic Net (L1 + L2) regularization
    TIENET     = 4,       // T-Informed Elastic Net
    TSTAGEWISE = 5,       // T-Stagewise regression
    TIKNET     = 6        // T-Tikhonov Net (general sparse-K quadratic penalty)
};


/**
 * @brief Terminating least angle regression (T-LARS) solver.
 *
 * The solver follows the least angle regression path on the design X and the dummies D and stops when
 * `T_stop` dummies are in the active set. A variable that entered the active set stays in it. T-LARS
 * is the default solver of the T-Rex selector.
 *
 *  References:
 *  -----------
 *   B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann. Statist., vol. 32,
 *     no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
 *   J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
 *     high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
 *     Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
 */
class TSolverLARS : public TSolverBase {
protected:
    // ==========================================================================
    // LARS specific state variables
    // ==========================================================================

    /** @brief Regularization parameter sequence: the knot at the start of each step
     *  (max. correlation that the step uses). */
    std::vector<double> lambda_;

    /**
    * @brief Kahan summation compensation vector for incremental correlation updates.
     * Used to maintain numerical precision across multiple steps.
     */
    Eigen::VectorXd correlation_compensation_{};

    /** @brief Equiangular vector normalization value for current step. */
    double A_A_{};

    /** @brief Signs for active set variables (+1 or -1). */
    std::vector<int> Sign_;

    /** @brief Kahan summation refresh interval (steps before full recomputation). */
    std::size_t kahan_refresh_interval_{20};

    /** @brief Algorithm variant type. */
    SolverTypeLarsBased algo_type_{SolverTypeLarsBased::TLARS};

    /** @brief Monotonic counter of variable removals. Stays 0 in plain T-LARS;
     *  maintained by cycling descendants (T-LASSO, T-ENET, T-Stagewise). */
    std::size_t num_removals_{0};

    /** @brief Pending drop-recovery step, shared by the
     *  cycling descendants (T-LASSO, T-ENET, T-IENET): set when the previous
     *  step ended in a LASSO-style drop. The next execute_step iteration then
     *  adds NO variable and moves along the REDUCED active set until an
     *  inactive genuinely catches up -- the R-lars / CRAN-tlars
     *  drop-breakpoint semantics. Without it, the just-dropped variable
     *  (still exactly at the equicorrelation level) was re-added immediately
     *  and its coefficient rode a non-lasso branch (sign(beta) != sign(c)).
     *  Stays false in plain T-LARS (no drops). Serialized so warm starts
     *  resume correctly. */
    bool drop_recovery_pending_{false};

    /** @brief Variables dropped by the MOST RECENT process_lasso_drops call.
     *  The following recovery step excludes them from candidacy: a dropped
     *  variable cannot catch up at the very breakpoint it left (its
     *  correlation falls strictly below the active level along the reduced
     *  direction -- Efron's lemma); only a scale-DEPENDENT fp-noise root of
     *  the step-size computation says otherwise. Genuine re-entry happens
     *  at a later breakpoint. Serialized for warm-start correctness. */
    std::vector<std::size_t> last_dropped_vars_{};

    /** @brief Protected constructor for inheritance. */
    explicit TSolverLARS(SolverTypeLarsBased type);

    /**
     * @brief Protected data constructor for inheritance: the public
     *        constructor with the algorithm variant passed through.
     */
    TSolverLARS(Eigen::Map<Eigen::MatrixXd>& X,
                 Eigen::Map<Eigen::MatrixXd>& D,
                 Eigen::Map<Eigen::VectorXd>& y,
                 const TSolverOptions& options,
                 SolverTypeLarsBased algorithm_type);

    /**
     * @brief Data constructor of a reader that starts with a drop set, the internal hook of the solvers by
     *        row augmentation: their own standardization drops the degenerate columns, and the inner solver
     *        excludes them before it derives its limits, as the pathwise twin does after preprocess().
     * @param X Design matrix of the augmented system (n x p), not copied.
     * @param D Dummy matrix of the augmented system (n x L), not copied.
     * @param y Response of the augmented system.
     * @param options Options of a reader: normalize and intercept off.
     * @param algorithm_type TLARS or TLASSO.
     * @param preset_dropped Unified column indices (< p + L), in the order of the twin's drop set.
     * @throws std::invalid_argument for a writer (normalize or intercept) with drops.
     * @throws std::out_of_range for an index out of range.
     */
    TSolverLARS(Eigen::Map<Eigen::MatrixXd>& X,
                 Eigen::Map<Eigen::MatrixXd>& D,
                 Eigen::Map<Eigen::VectorXd>& y,
                 const TSolverOptions& options,
                 SolverTypeLarsBased algorithm_type,
                 std::vector<std::size_t> preset_dropped);

    /**
     * @brief Archive migration of an inner writer of the solvers by row augmentation at lambda2 = 0 (released
     *        layout): the statistics move to the wrapper, and the solver becomes the reader of the present
     *        route with the same row bound (precentered = intercept_dof()).
     * @param meansx, normsx, meansd, normsd Receive the column statistics; empty for a reader.
     * @param mu_y Receives the mean of the response.
     * @param y Receives a copy of the response the solver works on, centered under intercept, which a fresh
     *        wrapper holds as its own response.
     */
    void hand_over_statistics(Eigen::VectorXd& meansx, Eigen::VectorXd& normsx, Eigen::VectorXd& meansd,
                              Eigen::VectorXd& normsd, double& mu_y, Eigen::VectorXd& y);

    /**
     * @brief Archive migration of an inner reader of the solvers by row augmentation at lambda2 > 0 (released
     *        layout) whose wrapper carries an intercept: the solver counts it itself, as precentered on the
     *        augmented system, which adds 1 to every DoF and lowers the row bound by 1.
     */
    void count_intercept_dof();

    // The solvers by row augmentation build and migrate their inner solver through the hooks above,
    // and read its coefficient path for the data-row statistics
    friend class TSolverENETAug;
    friend class TSolverIENETAug;

public:
    /** @brief The class of the solver in its archive (TSolverBase::archive_class()). */
    const char* archive_class() const noexcept override { return "TSolverLARS"; }


    // ============================================================================
    // Constructor/Destructor
    // ============================================================================

    /**
     * @brief Construct a TSolverLARS object using data and options.
     *
     * @param X Original design matrix (n x p).
     * @param D Dummy design matrix (n x num_dummies).
     * @param y Response vector (n).
     * @param options Every other input (TSolverOptions): preprocessing flags,
     *        tolerance and tie-breaking. Plain T-LARS reads no family
     *        hyperparameter.
     *
     * @note X and D are not copied nor owned, so changes to X or D alter the underlying
     *       data.
     *
     * @note Has an internal column-dropping logic for unit L2-norm columns
     *       which is active if options.normalize is true. Otherwise ensure
     *       that you exclude collinear columns a priori before passing X to
     *       the algorithm.
     */
    TSolverLARS(Eigen::Map<Eigen::MatrixXd>& X,
                 Eigen::Map<Eigen::MatrixXd>& D,
                 Eigen::Map<Eigen::VectorXd>& y,
                 const TSolverOptions& options = TSolverOptions{});

    /**
     * @brief Default constructor for serialization or deferred initialization.
     * @note X_ must be set via reconnect() before running any algorithm.
     */
    TSolverLARS();

    /**
     * @brief Virtual destructor (X_ pointer is not owned, so not deleted).
     * @note Present for completeness and to support inheritance.
     */
    virtual ~TSolverLARS() override = default;

    /** @brief Deleted copy constructor and assignment. */
    TSolverLARS(const TSolverLARS&) = delete;

    /** @brief Deleted copy assignment operator. */
    TSolverLARS& operator=(const TSolverLARS&) = delete;

    /** @brief Defaulted move constructor. */
    TSolverLARS(TSolverLARS&&) = default;

    /** @brief Deleted move assignment operator. */
    TSolverLARS& operator=(TSolverLARS&&) = delete;

    // ============================================================================
    // Main Algorithm (Overrides Pure Virtual)
    // ============================================================================

    /**
     * @brief Compute T-LARS solution path with early stopping based on dummy
     * threshold.
     *
     * @param T_stop Number of dummies for early stopping threshold,
     * (0 = full solution path, default).
     * @param early_stop If true, stop when count_active_dummies_ >= T_stop.
     *
     * @note Internal state is updated in-place; supports warm-starts and
     * serialization.
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    /**
     * @brief Convert enum to human-readable string for reporting/logging.
     *
     * Converts the solver's own SolverTypeLarsBased value (algo_type_).
     *
     * @return Static string name.
     */
    std::string solver_type_to_string() const override{
        switch(algo_type_) {
            case SolverTypeLarsBased::TENET:       return "TENET";
            case SolverTypeLarsBased::TIENET:      return "TIENET";
            case SolverTypeLarsBased::TLARS:       return "TLARS";
            case SolverTypeLarsBased::TLASSO:      return "TLASSO";
            case SolverTypeLarsBased::TSTEPWISE:   return "TSTEPWISE";
            case SolverTypeLarsBased::TSTAGEWISE:  return "TSTAGEWISE";
            case SolverTypeLarsBased::TIKNET:      return "TIKNET";
            default:                               return "UnknownSolver";
        }
    }

    // ============================================================================
    // Specific Getters and Setters for TLARS
    // ============================================================================

    /** @brief Get regularization parameter sequence: one value per step, the knot at its
     *  start, i.e. the max. correlation that the step uses (size() == steps). */
    const std::vector<double>& get_lambda() const noexcept { return lambda_; }

    /**
     * @brief Set Kahan summation refresh interval (steps between full recomputations).
     *
     * @param interval Number of steps between full refreshes computations.
     *                 Smaller values (10-20) provide higher numerical stability.
     *                 Larger values (50-100) reduce computational cost for stability.
     *
     * @note Must be called before execute_step(); Typical range: 10 - 50.
     *
     * @throws std::invalid_argument for an interval of 0. The interval stays as
     *         it was then. An interval above 100 is taken with a warning.
     */
    void set_kahan_refresh_interval(std::size_t interval);

    /**
     * @brief Get current Kahan summation refresh interval.
     */
    std::size_t get_kahan_refresh_interval() const noexcept { return kahan_refresh_interval_; }

    /**
     * @brief Get total number of variable removals (negative actions).
     * @return Monotonic count of all drops throughout the solution path
     *         (always 0 for non-cycling solvers).
     */
    std::size_t get_num_removals() const noexcept { return num_removals_; }

    /**
     * @brief Get cycling ratio (removals / additions).
     * @return Ratio, or 0.0 if no additions yet.
     */
    double get_cycling_ratio() const {
        if (num_additions_ == 0) { return 0.0; }
        return static_cast<double>(num_removals_) /
               static_cast<double>(num_additions_);
    }

    /** @brief TSolverBase::get_memory_bytes() plus the lambda sequence (reserved for
     *  maxSteps + 1 entries), the Kahan compensation and the sign and drop records. */
    std::size_t get_memory_bytes() const noexcept override;

    // ============================================================================
    // De-/Serialization
    // ============================================================================

    friend class cereal::access;

    /**
     * @brief Serialize all internal model and path state except for input matrices.
     *
     * @tparam Archive Cereal archive type.
     *
     * @param archive Output/input archive object.
     */
    template<class Archive>
    void serialize(Archive& archive) {
        // Enum passes through a local int (reinterpret_cast aliasing is UB);
        // the assignment after archive() applies the loaded value and is a
        // no-op round-trip on save.
        int algo_type = static_cast<int>(algo_type_);
        archive(
            cereal::base_class<TSolverBase>(this),
            cereal::make_nvp("algo_type", algo_type),
            CEREAL_NVP(lambda_),
            CEREAL_NVP(correlation_compensation_),
            CEREAL_NVP(A_A_),
            CEREAL_NVP(Sign_),
            CEREAL_NVP(kahan_refresh_interval_),
            CEREAL_NVP(num_removals_),
            CEREAL_NVP(drop_recovery_pending_),
            CEREAL_NVP(last_dropped_vars_)
        );
        algo_type_ = static_cast<SolverTypeLarsBased>(algo_type);
    }

    /**
     * @brief Save the current TLARS solver/model state to file (binary serialization).
     *
     * @details Must be class specific implemented because Cereal does not use virtual dispatch.
     * When you write oarchive(*this), cereal resolves the serialize template based on the static
     * type of *this at the call site — not the runtime type.
     *
     * @param filename Path to output file.
     *
     * @note Numerical quantities are saved up to a precision of 1e-12.
     */
    virtual void save(const std::string& filename) const;

    /**
     * @brief Load TLARS solver state from file (binary serialization).
     *
     * @param filename Path to input file.
     * @param X Map to feature matrix.
     * @param D Map to dummy matrix.
     *
     * @return Deserialized TSolverLARS object connected to X and D.
     * @throws std::runtime_error if the file holds the tie-break engine in the text form of another C++
     *         standard library (TSolverBase), or if it is damaged.
     */
    static TSolverLARS load(const std::string& filename,
                             Eigen::Map<Eigen::MatrixXd>& X,
                             Eigen::Map<Eigen::MatrixXd>& D);

protected:

    // ============================================================================
    // Internal LARS math helper
    // ============================================================================

    /**
     * @brief Update correlations incrementally with periodic refresh.
     *
     * @details Uses Kahan's algorithm for incremental updates c_j = c_j - gamma * a_j,
     *          maintaining numerical stability. Full recomputation from residuals every
     *          20th step prevents long-term error drift accumulation.
     *
     * @param gamma Step size taken along equiangular direction.
     * @param a Projection vector where a[i] = X^T_{inactives[i]} * u from compute_step_size().
     *
     * @note Uses parallelized inner products for speed (OpenMP if available).
     */
    virtual void update_correlations(double gamma, const Eigen::Ref<const Eigen::VectorXd>& a);

    /** @brief Old name of update_correlations(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use update_correlations(). */
    [[deprecated("Use update_correlations()")]]
    virtual void updateCorrelations(double gamma, const Eigen::Ref<const Eigen::VectorXd>& a) final {
        return update_correlations(gamma, a);
    }

    /**
     * @brief Attempt to update the active set by adding new variables and performing Cholesky
     * updates.
     *
     * @details For each candidate, tries Cholesky rank-1 update and accepts
     *          on rank increase, or flags column as dropped otherwise.
     *          Updates actives, dropped indices, and sign tracking.
     *          In non-cycling algorithms only additions are performed.
     *          Descendants with cycling may override to implement drops or
     *          cycling logic.
     *
     * @param new_vars Candidate indices for addition.
     *
     * @return Vector of actions for this step: positive index = accepted,
     *         negative = dropped.
     */
    std::vector<int> update_active_set(const std::vector<std::size_t>& new_vars);

    /**
     * @brief Update and record the solution path coefficients after each
     *        algorithmic step.
     *
     * @param w_A Current equiangular direction weights (for actives).
     * @param gamma Step size to move along direction.
     */
    void update_beta_path(const Eigen::Ref<const Eigen::VectorXd>& w_A, double gamma);

    /**
     * @brief Construct sign vector (+1/-1) for current active set correlations.
     *
     * @return Eigen vector of size |active set| with entries +1/-1.
     */
    Eigen::VectorXd sign_vector() const;

    /**
     * @brief Compute T-LARS/Stagewise equiangular direction for current
     *        actives/signs.
     *
     * @param sign Sign vector over actives (+1/-1).
     *
     * @return Direction vector in active set space.
     */
    Eigen::VectorXd equiangular_direction(const Eigen::Ref<const Eigen::VectorXd>& sign);

    /**
     * @brief Compute the equiangular predictor vector for current actives.
     *
     * @param w_A Direction weights for actives.
     *
     * @return Combined predictor vector u.
     */
    virtual Eigen::VectorXd equiangular_vector(const Eigen::Ref<const Eigen::VectorXd>& w_A) const;

    /** @brief Old name of equiangular_vector(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use equiangular_vector(). */
    [[deprecated("Use equiangular_vector()")]]
    virtual Eigen::VectorXd equiangularVector(const Eigen::Ref<const Eigen::VectorXd>& w_A) const final {
        return equiangular_vector(w_A);
    }

    /**
     * @brief Compute maximal feasible step size along equiangular direction.
     *
     * @param Cmax Current maximal correlation (step size scaling).
     * @param u Equiangular predictor combination.
     *
     * @return Pair of {gamma, projection_vector} where projection[i] = X^T_{inactives} u.
     *         Maximum safe increment (gamma), constrained to no over-shooting/ties. With the
     *         active set at its bound (max_actives_) no variable can join, and gamma is the full
     *         least-squares step Cmax / A_A, as in R lars and tlars. No step is longer
     *         than Cmax / A_A (the cap of R lars).
     */
    virtual std::pair<double, Eigen::VectorXd> compute_step_size(
        double Cmax,
        const Eigen::Ref<const Eigen::VectorXd>& u) const;

    /** @brief Old name of compute_step_size(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use compute_step_size(). */
    [[deprecated("Use compute_step_size()")]]
    virtual std::pair<double, Eigen::VectorXd> computeStepSize(double Cmax,
                                                               const Eigen::Ref<const Eigen::VectorXd>& u) const final {
        return compute_step_size(Cmax, u);
    }

    // ============================================================================
    // Shared LASSO-style drop machinery (used by cycling descendants:
    // T-LASSO, T-ENET; T-Stagewise reuses the correlation-refresh hook)
    // ============================================================================

    /**
     * @brief Compute the minimum positive step size to a coefficient
     *        zero-crossing (LASSO modification of the LARS step).
     *
     * @param gamhat Step size from the LARS entry logic.
     * @param drops  Output: marks active variables crossing zero at the
     *               returned step size (size = |actives_|).
     * @param w_A    Equiangular direction weights for the active set.
     *
     * @return Smallest positive crossing step size, or gamhat if no
     *         coefficient crosses zero before the next variable entry.
     */
    double compute_gamma_sign_change(double gamhat,
                                  std::vector<bool>& drops,
                                  const Eigen::Ref<const Eigen::VectorXd>& w_A) const;

    /**
     * @brief Remove zero-crossing variables from the active set.
     *
     * @details Processes drops in reverse index order: downdates the Cholesky
     * factor, zeroes the coefficient at the current step, records a negative
     * action, re-adds the variable to inactives_ (cycling), refreshes its
     * correlation via refresh_dropped_correlation(), and updates the dummy and
     * removal counters.
     *
     * @param drops Boolean vector marking which active variables to drop.
     */
    void process_lasso_drops(std::vector<bool>& drops);

    /**
     * @brief Refresh correlations_ for a variable removed from the active set
     * so it can compete for re-entry (its entry is stale from activation time).
     *
     * @details Default: plain correlation with the current residual plus a
     * Kahan-compensation reset. Penalized descendants (T-ENET) override with
     * their augmented formula.
     */
    /**
     * @brief Cap a recovery-step gamma at the earliest GENUINE catch-up of
     * the excluded (just-dropped) variables. They cannot be ADDED during
     * the recovery step, but they still BOUND it: on near-tie data a
     * dropped variable can genuinely overtake the decaying active level
     * mid-step, and overshooting past that point makes the next entry
     * lambda jump upward (non-monotone path). Roots below
     * floor_rel * (Cmax / A_A) are the scale-invariant fp-noise band of
     * the just-dropped variable's gamma = 0 crossing and are ignored.
     *
     * @param gamma Step size from the (excluded-free) entry computation.
     * @param Cmax Current active correlation level.
     * @param ac Per-excluded-variable (a_v, c_v) pairs in the solver's
     *           modified-correlation convention.
     * @param floor_rel Relative root floor (default 1e-6).
     */
    double cap_gamma_by_excluded(
        double gamma, double Cmax,
        const std::vector<std::pair<double, double>>& ac,
        double floor_rel = 1e-6) const;

    virtual void refresh_dropped_correlation(std::size_t dropped_var);

    /** @brief Old name of refresh_dropped_correlation(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use refresh_dropped_correlation(). */
    [[deprecated("Use refresh_dropped_correlation()")]]
    virtual void refreshDroppedCorrelation(std::size_t dropped_var) final {
        return refresh_dropped_correlation(dropped_var);
    }
};

/** @brief Old name of TSolverLARS.
 *  @deprecated Use TSolverLARS. */
using TLARS_Solver [[deprecated("Use TSolverLARS")]] = TSolverLARS;

// ===================================================================================

} /* End of namespace trex::tsolvers::ad::linear_model::lars_based */


#endif /* TSOLVERS_LINEAR_MODEL_LARS_BASED_TSOLVER_LARS_HPP */
