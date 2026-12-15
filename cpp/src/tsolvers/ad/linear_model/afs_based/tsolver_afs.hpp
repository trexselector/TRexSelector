// ===================================================================================
// tsolver_afs.hpp
// ===================================================================================
#ifndef TSOLVERS_LINEAR_MODEL_AFS_BASED_TSOLVER_AFS_HPP
#define TSOLVERS_LINEAR_MODEL_AFS_BASED_TSOLVER_AFS_HPP
// ===================================================================================
/**
 * @file tsolver_afs.hpp
 *
 * @brief Terminating Adaptive Forward Stepwise (T-AFS) solver.
 */
// ===================================================================================

// std includes
#include <string>

// Eigen includes
#include <Eigen/Dense>

// Cereal includes
#include <cereal/archives/portable_binary.hpp>
#include <cereal/types/base_class.hpp>

// Base class
#include <tsolvers/ad/tsolver_base.hpp>

// ===================================================================================

// Embedding into namespace trex::tsolvers::ad::linear_model::afs_based
namespace trex::tsolvers::ad::linear_model::afs_based {

// ===================================================================================

/**
 * @brief Terminating adaptive forward stepwise regression (T-AFS) solver.
 *
 * The solver adapts the adaptive forward stepwise algorithm of Zhang and Tibshirani. Its shrinkage
 * parameter `rho_afs` in (0, 1] interpolates between forward stepwise regression (`rho_afs = 1`) and
 * the LARS-LASSO path (`rho_afs` towards 0). The reported degrees of freedom count the active set and
 * the intercept. With `rho_afs < 1` the fit is shrunken and its effective degrees of freedom are
 * smaller, so a Cp value on this count penalizes conservatively.
 *
 * @note The reported DoF is |active set| + intercept; with rho < 1 the
 * effective degrees of freedom of the shrunken fit are smaller, so
 * Cp values based on it penalize conservatively.
 *
 *  References:
 *  -----------
 *   I. Zhang and R. Tibshirani, "Adaptive forward stepwise: A method for high sparsity regression," J. Mach.
 *     Learn. Res., vol. 27, no. 35, pp. 1–24, 2026.
 *   F. Scheidt and M. Muma, "Terminating greedy pursuits for high-dimensional false discovery rate control,"
 *     in Proc. Eur. Signal Process. Conf. (EUSIPCO), 2026, pp. 2511–2515.
 */
class TSolverAFS : public TSolverBase {
protected:
    /**
     * @brief Shrinkage step size in (0, 1]. Forward Stepwise (rho = 1) to LAR/LASSO
     * (rho -> 0). Set from TSolverOptions::rho_afs, default 0.3.
     */
    double rho_{0.3};

public:
    /** @brief The class of the solver in its archive (TSolverBase::archive_class()). */
    const char* archive_class() const noexcept override { return "TSolverAFS"; }

    // ==========================================================================
    // Constructor/Destructor
    // ==========================================================================

    /**
     * @brief Construct a TSolverAFS object.
     *
     * @param X Map to the predictor matrix.
     * @param D Map to the dummy predictor matrix.
     * @param y Map to the response vector.
     * @param options Every other input (TSolverOptions); this solver reads
     *        rho_afs, the shrinkage parameter in (0, 1] (1 yields forward
     *        stepwise), and exch_tie_alpha / exch_tie_floor.
     */
    TSolverAFS(Eigen::Map<Eigen::MatrixXd>& X,
                Eigen::Map<Eigen::MatrixXd>& D,
                Eigen::Map<Eigen::VectorXd>& y,
                const TSolverOptions& options = TSolverOptions{});

    /** @brief Default constructor for serialization. */
    TSolverAFS();

    /** @brief Virtual destructor. */
    ~TSolverAFS() override = default;

    /** @brief Deleted copy constructor. */
    TSolverAFS(const TSolverAFS&) = delete;

    /** @brief Deleted copy assignment operator. */
    TSolverAFS& operator=(const TSolverAFS&) = delete;

    /** @brief Defaulted move operations. */
    TSolverAFS(TSolverAFS&&) = default;

    /** @brief Deleted move assignment operator. */
    TSolverAFS& operator=(TSolverAFS&&) = delete;

    // ==========================================================================
    // Main algorithm
    // ==========================================================================

    /**
     * @brief Execute T-AFS solution path until T_stop or early stopping criterion
     * is met.
     *
     * @param T_stop Maximum number of steps to execute. If 0, no limit is applied.
     * @param early_stop Whether to stop early if the stopping criterion is met.
     */
    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    /** @brief Return a string identifier for the solver type. */
    std::string solver_type_to_string() const override {
        return "TAFS";
    }

    // ==========================================================================
    // Serialization
    // ==========================================================================

    /** @brief Friend class for cereal serialization. */
    friend class cereal::access;

    /**
     * @brief Serialize the TAFS solver object.
     *
     * @tparam Archive Cereal archive type for serialization.
     * @param archive Cereal archive object to serialize to.
     */
    template <class Archive>
    void serialize(Archive& archive) {
        archive(
            cereal::base_class<TSolverBase>(this),
            CEREAL_NVP(rho_)
        );
    }

    /**
     * @brief Save the current TAFS solver state to a file (binary serialization).
     *
     * @param filename Path to the output file.
     *
     * @note Numerical quantities are saved with a precision of 1e-12.
     */
    virtual void save(const std::string& filename) const;

    /**
     * @brief Load a TAFS solver state from a file (binary serialization).
     *
     * @param filename Path to the input file.
     * @param X Map to the predictor matrix.
     * @param D Map to the dummy predictor matrix.
     *
     * @return Deserialized TSolverAFS object connected to X and D.
     * @throws std::runtime_error if the file holds the tie-break engine in the text form of another C++
     *         standard library (TSolverBase), or if it is damaged.
     */
    static TSolverAFS load(const std::string& filename,
                            Eigen::Map<Eigen::MatrixXd>& X,
                            Eigen::Map<Eigen::MatrixXd>& D);

protected:
    // ==========================================================================
    // Internal Helpers
    // ==========================================================================

    /** @brief Updates the correlation vector against the current residual. */
    void update_correlations();
};

/** @brief Old name of TSolverAFS.
 *  @deprecated Use TSolverAFS. */
using TAFS_Solver [[deprecated("Use TSolverAFS")]] = TSolverAFS;

// ===================================================================================
} /* End of namespace trex::tsolvers::ad::linear_model::afs_based */
// ===================================================================================
#endif /* TSOLVERS_LINEAR_MODEL_AFS_BASED_TSOLVER_AFS_HPP */
