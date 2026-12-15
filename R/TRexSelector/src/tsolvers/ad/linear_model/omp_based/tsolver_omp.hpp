// ===================================================================================
// tsolver_omp.hpp
// ===================================================================================
#ifndef TSOLVERS_LINEAR_MODEL_OMP_BASED_TSOLVER_OMP_HPP
#define TSOLVERS_LINEAR_MODEL_OMP_BASED_TSOLVER_OMP_HPP
// ===================================================================================
/**
 * @file tsolver_omp.hpp
 *
 * @brief Header file for the Terminating Orthogonal Matching Pursuit (T-OMP) solver.
 *
 * @details The TSolverOMP class implements the T-OMP algorithm for variable selection
 * in linear regression, with support for dummy variable augmentation.
 * It inherits state management, standardization, and diagnostics from the
 * TSolverBase class.
 *
 * Furthermore, it serves as mother class for:
 * - TGP_solver,
 * - TACGP_solver,
 * - TMP_solver,
 * - TOOLS_solver.
 */
// ===================================================================================

// std includes
#include <string>
#include <vector>

// Eigen includes
#include <Eigen/Dense>

// Cereal includes
#include <cereal/archives/portable_binary.hpp>
#include <cereal/types/base_class.hpp>

// Base class
#include <tsolvers/ad/tsolver_base.hpp>

// ===================================================================================

// Embedded into trex::tsolvers::ad::linear_model::omp_based namespace
namespace trex::tsolvers::ad::linear_model::omp_based {

// ===================================================================================
/**
 * @brief Enumerates all supported TOMP-family solver algorithms.
 */
enum class SolverTypeOMPBased: int {
    TOMP = 0,        // Terminating Orthogonal Matching Pursuit
    TGP = 1,         // Terminating Gradient Pursuit
    TACGP = 2,       // Terminating Approximate Conjugate Gradient Pursuit
    TMP = 3,         // Terminating Matching Pursuit
    TOOLS = 4        // Terminating Orthogonal Least Squares (OLS)
};

/**
 * @brief Terminating orthogonal matching pursuit (T-OMP) solver.
 *
 * Each step adds the variable with the largest absolute correlation with the residual and refits the
 * coefficients of the active set by least squares. No variable leaves the active set.
 *
 *  References:
 *  -----------
 *   Y. C. Pati, R. Rezaiifar, and P. S. Krishnaprasad, "Orthogonal matching pursuit: Recursive function
 *     approximation with applications to wavelet decomposition," in Proc. 27th Asilomar Conf. Signals, Syst.,
 *     Comput., 1993, pp. 40–44, doi: 10.1109/ACSSC.1993.342465.
 *   J. A. Tropp, "Greed is good: Algorithmic results for sparse approximation," IEEE Trans. Inf. Theory,
 *     vol. 50, no. 10, pp. 2231–2242, 2004, doi: 10.1109/TIT.2004.834793.
 *   T. Blumensath and M. E. Davies, "On the difference between orthogonal matching pursuit and orthogonal
 *     least squares," unpublished note, draft of March 29, 2007.
 *   F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false discovery rate control,"
 *     in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026, pp. 2511–2515.
 */
class TSolverOMP : public TSolverBase {
protected:
    /** @brief Algorithm variant type. */
    SolverTypeOMPBased algo_type_{SolverTypeOMPBased::TOMP};

    /** @brief Cache of X_A^T y in active-set order for the refit in
     *  update_beta_path(). Not serialized: a load empties it, and the solver
     *  recomputes it on its next step with the same dot products. */
    std::vector<double> xty_active_{};

    /** @brief Protected constructor for inheritance. */
    explicit TSolverOMP(SolverTypeOMPBased type);

    /** @brief Protected data constructor for inheritance: the public
     *  constructor with the algorithm variant passed through. */
    TSolverOMP(Eigen::Map<Eigen::MatrixXd>& X,
                Eigen::Map<Eigen::MatrixXd>& D,
                Eigen::Map<Eigen::VectorXd>& y,
                const TSolverOptions& options,
                SolverTypeOMPBased algorithm_type);

public:
    /** @brief The class of the solver in its archive (TSolverBase::archive_class()). */
    const char* archive_class() const noexcept override { return "TSolverOMP"; }

    // ==========================================================================
    // Constructor/Destructor
    // ==========================================================================

    /**
     * @brief Construct a new TSolverOMP object.
     *
     * @param X Map to predictor matrix (n x p).
     * @param D Map to the dummy predictor matrix (n x num_dummies).
     * @param y Map to the response vector (n x 1).
     * @param options Every other input (TSolverOptions): preprocessing flags,
     *        tolerance and tie-breaking (exch_tie_alpha / exch_tie_floor,
     *        the exchangeable-tie band of the greedy solvers).
     */
    TSolverOMP(Eigen::Map<Eigen::MatrixXd>& X,
                Eigen::Map<Eigen::MatrixXd>& D,
                Eigen::Map<Eigen::VectorXd>& y,
                const TSolverOptions& options = TSolverOptions{});

    /** @brief Default constructor for serialization. */
    TSolverOMP();

    /** @brief Virtual destructor. */
    ~TSolverOMP() override = default;

    /** @brief Deleted copy operations. */
    TSolverOMP(const TSolverOMP&) = delete;

    /** @brief Deleted copy assignment operator. */
    TSolverOMP& operator=(const TSolverOMP&) = delete;

    /** @brief Defaulted move constructor. */
    TSolverOMP(TSolverOMP&&) = default;

    /** @brief Deleted move assignment operator. */
    TSolverOMP& operator=(TSolverOMP&&) = delete;

    // ==========================================================================
    // Main algorithm
    // ==========================================================================

    /**
     * @brief Execute one step of the T-OMP algorithm with early stopping based on
     *        dummy variable count.
     *
     * @param T_stop Number of dummies for early stopping threshold (0 = full path).
     * @param early_stop If true, stop when count_active_dummies_ >= T_stop.
     *
     * @note Internal state is updated in-place; supports warm-starts and
     * serialization.
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    /**
     * @brief Get the string representation of the solver type based on TOMP class.
     *
     * @return String representation of the solver type.
     */
    std::string solver_type_to_string() const override {
        switch (algo_type_) {
            case SolverTypeOMPBased::TOMP:      return "TOMP";
            case SolverTypeOMPBased::TGP:       return "TGP";
            case SolverTypeOMPBased::TACGP:     return "TACGP";
            case SolverTypeOMPBased::TMP:       return "TMP";
            case SolverTypeOMPBased::TOOLS:     return "TOOLS";
            default:                            return "UnknownSolver";
        }
    }

    /** @brief TSolverBase::get_memory_bytes() plus the X_A^T y cache of the refit. */
    std::size_t get_memory_bytes() const noexcept override;

    // ==========================================================================
    // Serialization
    // ==========================================================================

    /** @brief Friend class for Cereal serialization. */
    friend class cereal::access;

    /**
     * @brief Serialize all internal model and path state except for input matrices.
     *
     * @tparam Archive Cereal archive type.
     *
     * @param archive Output/input archive object.
     */
    template <class Archive>
    void serialize(Archive& archive) {
        // Enum passes through a local int (reinterpret_cast aliasing is UB);
        // the assignment after archive() applies the loaded value and is a
        // no-op round-trip on save.
        int algo_type = static_cast<int>(algo_type_);
        archive(
            cereal::base_class<TSolverBase>(this),
            cereal::make_nvp("algo_type", algo_type)
        );
        algo_type_ = static_cast<SolverTypeOMPBased>(algo_type);
        // A load into a built solver replaces the actives and y_, so their cache goes too
        if constexpr (Archive::is_loading::value) { xty_active_.clear(); }
    }

    /**
     * @brief Save the current TOMP solver/model state to the given file (binary serialization).
     *
     * @details Must be class specific implemented because Cereal does not use virtual dispatch.
     * When you write oarchive(*this), cereal resolves the serialize template based on the static
     * type of *this at the call site — not the runtime type.
     *
     * @param filename Output file path.
     *
     * @note Numerical quantities are saved up to a precision of 1e-12.
     */
    virtual void save(const std::string& filename) const;

    /**
     * @brief Load a TOMP solver state from file (binary serialization).
     *
     * @param filename Path to input file.
     * @param X Map to feature matrix.
     * @param D Map to dummy matrix.
     *
     * @return Deserialized TSolverOMP object connected to X and D.
     * @throws std::runtime_error if the file holds the tie-break engine in the text form of another C++
     *         standard library (TSolverBase), or if it is damaged.
     */
    static TSolverOMP load(const std::string& filename,
                            Eigen::Map<Eigen::MatrixXd>& X,
                            Eigen::Map<Eigen::MatrixXd>& D);

protected:

    // ==========================================================================
    // Internal OMP math helper
    // ==========================================================================

    /**
     * @brief Update the correlation vector X^T r for all inactives.
     */
    virtual void update_correlations();

    /** @brief Old name of update_correlations(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use update_correlations(). */
    [[deprecated("Use update_correlations()")]]
    virtual void updateCorrelations() final { return update_correlations(); }

    /**
     * @brief Attempt to update the active set by adding new variables and performing Cholesky
     * updates.
     *
     * @param new_vars Candidate indices for addition.
     *
     * @return Vector of actions for this step: positive index = accepted, negative = dropped.
     */
    virtual std::vector<int> update_active_set(const std::vector<std::size_t>& new_vars);

    /** @brief Old name of update_active_set(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use update_active_set(). */
    [[deprecated("Use update_active_set()")]]
    virtual std::vector<int> updateActiveSet(const std::vector<std::size_t>& new_vars) final {
        return update_active_set(new_vars);
    }

    /**
     * @brief Update residuals for OMP algorithm.
     */
    virtual void update_residuals();

    /** @brief Old name of update_residuals(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use update_residuals(). */
    [[deprecated("Use update_residuals()")]]
    virtual void updateResiduals() final { return update_residuals(); }

    /**
     * @brief Update the beta path for OMP algorithm.
     */
    virtual void update_beta_path();

    /** @brief Old name of update_beta_path(), kept for one release. It is final,
     *  so an override of the old name fails to compile.
     *  @deprecated Use update_beta_path(). */
    [[deprecated("Use update_beta_path()")]]
    virtual void updateBetaPath() final { return update_beta_path(); }
};

/** @brief Old name of TSolverOMP.
 *  @deprecated Use TSolverOMP. */
using TOMP_Solver [[deprecated("Use TSolverOMP")]] = TSolverOMP;

// =============================================================================
} /* End of namespace trex::tsolvers::ad::linear_model::omp_based */
// =============================================================================
#endif /* TSOLVERS_LINEAR_MODEL_OMP_BASED_TSOLVER_OMP_HPP */
