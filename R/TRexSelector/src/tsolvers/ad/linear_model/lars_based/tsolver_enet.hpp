// ============================================================================
// tsolver_enet.hpp
// ============================================================================
#ifndef TSOLVERS_LINEAR_MODEL_LARS_BASED_TSOLVER_ENET_HPP
#define TSOLVERS_LINEAR_MODEL_LARS_BASED_TSOLVER_ENET_HPP
// ============================================================================
/**
 * @file tsolver_enet.hpp
 *
 * @brief T-Elastic Net solver via T-LARS-EN algorithm with L2-modified
 * Cholesky updates and dummy variables
 */
// ============================================================================

// std includes
#include <optional>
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
 * @brief Terminating elastic net (T-ENET) solver, computed along the native LARS-EN path.
 *
 * The penalty is the L1 norm plus `lambda2` times the squared L2 norm, and `lambda2 = 0` gives the
 * T-LASSO path. RSS, R² and `get_residuals()` count the n data rows, the fit of the naive elastic net,
 * and Mallows' Cp takes the rule of TSolverBase::get_cp(). The p + L penalty rows of the augmented
 * residual stay internal.
 *
 * @details Implements T-ElasticNet by T-LARS-EN path algorithm with:
 *  - Dummy variable augmentation for the variable selection of the T-Rex selector
 *  - Early stopping when T_stop dummies enter active set
 *  - L1 penalty (LASSO): Variable selection via zero-crossing removal
 *  - L2 penalty (Ridge): Gram matrix modification G_A -> G_A + λ₂I
 *  - When λ₂ = 0, reduces to T-Lasso
 *
 *  References:
 *  -----------
 *   H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R. Stat. Soc. Ser.
 *     B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005, doi: 10.1111/j.1467-9868.2005.00503.x.
 *   B. Efron, T. Hastie, I. Johnstone, and R. Tibshirani, "Least angle regression," Ann. Statist., vol. 32,
 *     no. 2, pp. 407–499, 2004, doi: 10.1214/009053604000000067.
 *   J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
 *     high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
 *     Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
 */
class TSolverENET: public TSolverLARS {

protected:
    // ============================================================================
    // Elastic Net specific state variables
    // ============================================================================
    double lambda2_{0.0}; ///< L2 regularization parameter
    double d1_{0.0};      ///< Derived parameter: sqrt(lambda2)
    double d2_{0.0};      ///< Derived parameter: 1 / sqrt(1 + lambda2)
    double l1norm_{0.0};  ///< L1 norm of active coefficients (scaled by d2)

    /** @brief Current lambda1, the level after the last step, kept by the recursion
     *  lambda1 - |gamma * A| apart from the knots in lambda_; unset before the first step. */
    std::optional<double> lambda_current_;

    // ============================================================================
    // Protected constructor for inheritance
    // ============================================================================
    /**
     * @brief Protected constructor for derived classes.
     * @param solver_type Algorithm variant as SolverTypeLarsBased enum.
     */
    explicit TSolverENET(SolverTypeLarsBased solver_type) :
                          TSolverLARS(solver_type) {}

public:
    /** @brief The class of the solver in its archive (TSolverBase::archive_class()). */
    const char* archive_class() const noexcept override { return "TSolverENET"; }

    // ============================================================================
    // Constructors / Destructors
    // ============================================================================

    /**
     * @brief Construct a new T-ElasticNet solver with data and configuration.
     *
     * @param X         Predictor matrix (n x p).
     * @param D         Dummy matrix (n x num_dummies).
     * @param y         Response vector (size n).
     * @param options   Every other input (TSolverOptions); this solver reads
     *                  lambda2, the ridge (L2) regularization parameter
     *                  (>= 0), and the preprocessing flags normalize (unit
     *                  L2-norm columns, default true), intercept (centering,
     *                  default true), verbose (detailed status, default
     *                  false) and scaling_mode (L2 or z-score, default L2).
     */
    TSolverENET(Eigen::Map<Eigen::MatrixXd>& X,
                 Eigen::Map<Eigen::MatrixXd>& D,
                 Eigen::Map<Eigen::VectorXd>& y,
                 const TSolverOptions& options = TSolverOptions{});

    /**
     * @brief Default constructor for Cereal deserialization.
     */
    TSolverENET() : TSolverLARS(SolverTypeLarsBased::TENET) {}

    /** @brief Deleted copy constructor. */
    TSolverENET(const TSolverENET&) = delete;

    /** @brief Deleted copy assignment. */
    TSolverENET& operator=(const TSolverENET&) = delete;

    /** @brief Default move constructor. */
    TSolverENET(TSolverENET&&) = default;

    /** @brief Deleted move assignment. */
    TSolverENET& operator=(TSolverENET&&) = delete;

    /** @brief Virtual destructor. */
    ~TSolverENET() override = default;

    // ============================================================================
    // Core Algorithm Execution
    // ============================================================================

    /**
     * @brief Execute T-ElasticNet solution path.
     *
     * @param T_stop    Number of dummies for early stopping threshold (0 = full path).
     * @param early_stop If true, stop when count_active_dummies_ >= T_stop.
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    // ============================================================================
    // Output & Accessors
    // ============================================================================

    /**
     * @brief Get EN-corrected coefficient vector at a given path step.
     * @param step Path step index (-1 = last step).
     * @return Coefficient vector with EN scaling removed.
     */
    Eigen::VectorXd get_beta(int step = -1) const override;

    /**
     * @brief Get the sparse EN-corrected coefficient path (EN scaling
     * removed, sparse layout).
     */
    SparseBetaPath get_beta_path() const override;

    /**
     * @brief Get elastic net mixing parameter alpha = lambda1 / (lambda1 + lambda2), with lambda1
     * the current level after the last step (not a knot of get_lambda()).
     * @return Mixing parameter in [0, 1]; 1.0 before the first step or if no regularization.
     */
    double get_alpha() const;

    /** @brief Ridge parameter used. */
    double get_lambda2() const noexcept { return lambda2_; }

    // ============================================================================
    // Serialization & State Management
    // ============================================================================

    friend class cereal::access;

    /**
     * @brief Serialize all internal T-ElasticNet solver state except input matrices.
     *
     * The lambda slot of the archive holds the k knots followed by the current lambda1, k + 1
     * values, or none before the first step: the layout of the archives of earlier releases,
     * which therefore load unchanged. A load splits the slot by the step count.
     * @tparam Archive Cereal archive type.
     * @param archive  Output/input archive object.
     * @throws std::runtime_error on load if the slot fits neither layout.
     * @note A save swaps a copy of the slot into lambda_ for the time of the archive call and
     *       swaps it back, so the buffer that get_lambda() returns keeps its address. Like the
     *       base archive, a save writes to the solver and must not overlap other calls on it.
     */
    template<class Archive>
    void serialize(Archive& archive) {
        if constexpr (Archive::is_saving::value) {
            if (!lambda_current_) {
                archive_fields(archive);
                return;
            }
            // The slot on file: the knots, then the current lambda1, in a buffer of its own
            std::vector<double> slot;
            slot.reserve(lambda_.size() + 1);
            slot.assign(lambda_.begin(), lambda_.end());
            slot.push_back(*lambda_current_);
            lambda_.swap(slot);
            try {
                archive_fields(archive);
            } catch (...) {
                lambda_.swap(slot);
                throw;
            }
            lambda_.swap(slot);
        } else {
            archive_fields(archive);
            split_lambda_slot();
        }
    }

    /**
     * @brief Save solver state to file (binary serialization).
     * @param filename Output file path.
     * @note The save writes to the solver for its duration (see serialize()), so it must not
     *       run concurrently with other calls on the same solver.
     */
    void save(const std::string& filename) const override;

    /**
     * @brief Load solver state from file and reconnect to data matrices.
     * @param filename Path to input file.
     * @param X        Map to feature matrix.
     * @param D        Map to dummy matrix.
     * @return Deserialized TSolverENET connected to X and D.
     * @throws std::runtime_error if the file holds the tie-break engine in the text form of another C++
     *         standard library (TSolverBase), or if it is damaged.
     */
    static TSolverENET load(const std::string& filename,
                             Eigen::Map<Eigen::MatrixXd>& X,
                             Eigen::Map<Eigen::MatrixXd>& D);

    /**
     * @brief Reconnect solver to data matrices after deserialization.
     * @param X Map to feature matrix.
     * @param D Map to dummy matrix.
     */
    void reconnect(Eigen::Map<Eigen::MatrixXd>& X,
                   Eigen::Map<Eigen::MatrixXd>& D) override;

protected:
    /** @brief The p + L penalty rows after the n data rows of the augmented residual r_. */
    Eigen::Index num_penalty_rows() const noexcept override {
        return static_cast<Eigen::Index>(p_original_ + num_dummies_);
    }

    // ============================================================================
    // EN-specific Cholesky & Correlation Updates
    // ============================================================================

    /**
     * @brief Update correlations using the EN-specific formula after a step.
     */
    void update_correlations_enet();

    /**
     * @brief Update Cholesky factor R with EN Gram matrix scaling.
     * @param xnew New column entering the active set.
     * @param eps  Numerical tolerance for rank detection.
     * @return Updated Cholesky factor.
     */
    Eigen::MatrixXd update_R(const Eigen::Ref<const Eigen::VectorXd>& xnew,
                            double eps) override;

private:
    // ============================================================================
    // EN-specific Internal Helpers
    // ============================================================================

    /**
     * @brief Archive the fields of the solver in their order on file.
     * @tparam Archive Cereal archive type.
     * @param archive  Output/input archive object.
     */
    template<class Archive>
    void archive_fields(Archive& archive) {
        archive(
            cereal::base_class<TSolverLARS>(this),
            CEREAL_NVP(lambda2_),
            CEREAL_NVP(d1_),
            CEREAL_NVP(d2_),
            CEREAL_NVP(l1norm_)
        );
    }

    /**
     * @brief Split the lambda slot of a loaded archive: k + 1 values give the k knots and the
     * current lambda1, none at k = 0 leaves the current lambda1 unset.
     * @throws std::runtime_error for any other length.
     */
    void split_lambda_slot();

    /**
     * @brief Validate that lambda2 is non-negative.
     * @param x Candidate ridge penalty.
     * @return x if valid.
     * @throws std::invalid_argument if x < 0.
     */
    double validate_lambda2(double x);

    /**
     * @brief Compute observation-space equiangular direction for EN.
     * @param w_A Equiangular direction weights for active set.
     * @return u1 vector (size n).
     */
    Eigen::VectorXd equiangular_vector_u1(
        const Eigen::Ref<const Eigen::VectorXd>& w_A) const;

    /**
     * @brief Compute penalty-space equiangular direction for EN.
     * @param w_A Equiangular direction weights for active set.
     * @return u2 vector (size p_total).
     */
    Eigen::VectorXd equiangular_vector_u2(
        const Eigen::Ref<const Eigen::VectorXd>& w_A) const;

    /**
     * @brief Compute EN step size (joining time for next inactive variable).
     * @param Cmax Maximum absolute correlation.
     * @param u1   Observation-space equiangular vector.
     * @param u2   Penalty-space equiangular vector.
     * @return Minimum positive step size.
     */
    double compute_step_size_enet(double Cmax,
                             const Eigen::Ref<const Eigen::VectorXd>& u1,
                             const Eigen::Ref<const Eigen::VectorXd>& u2) const;

    /**
     * @brief Refresh the correlation of a variable removed from the active
     * set using the EN-specific augmented-residual formula (overrides the
     * plain-residual default used by T-LASSO).
     */
    void refresh_dropped_correlation(std::size_t dropped_var) override;

// ============================================================================
};

/** @brief Old name of TSolverENET.
 *  @deprecated Use TSolverENET. */
using TENET_Solver [[deprecated("Use TSolverENET")]] = TSolverENET; /* End of class TSolverENET */

// ============================================================================
} /* End of namespace trex::tsolvers::ad::linear_model::lars_based */
// ============================================================================
#endif // TSOLVERS_LINEAR_MODEL_LARS_BASED_TSOLVER_ENET_HPP
