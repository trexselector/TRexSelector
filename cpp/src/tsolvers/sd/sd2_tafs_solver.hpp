// ===================================================================================
// sd2_tafs_solver.hpp
// ===================================================================================
#ifndef TSOLVERS_SD2_TAFS_SOLVER_HPP
#define TSOLVERS_SD2_TAFS_SOLVER_HPP
// ===================================================================================
/**
 * @file sd2_tafs_solver.hpp
 *
 * @brief SD2-TAFS: Adaptive Forward Stepwise specialized to 2-sparse
 *        Rademacher dummies d = s*(e_i - e_j), s = ||x|| / sqrt(2).
 *        Pair-arithmetic twin of SD_TAFS_Solver.
 *
 * @details Blended variant of SD2_TOMP_Solver: the argmax over all
 *          candidates — including already-active features and active pairs,
 *          which may be re-selected — enters (or re-enters) and the fit
 *          moves a fraction rho toward the OLS solution on the active set.
 *          rho = 1 reduces to SD2-TOMP. Only the first entry of a dummy
 *          counts toward the early-stopping threshold T.
 *
 *          All dummy arithmetic is dot-free (see sd2_pair_base.hpp); no
 *          dummy column is ever materialized. Supports both SD2GenPolicy
 *          values: OnDemand (explicit standing pool) and Geometric (exact
 *          pair null per step; failures stay virtual). The RNG draw pattern
 *          replicates SD_TAFS_Solver's partial Fisher-Yates at k = 1, so
 *          for the same seed both solvers race the same dummy stream.
 */
// ===================================================================================

#include "sd2_pair_base.hpp"

#include <utility>

namespace trex::tsolvers::sd {

using trex::tsolvers::sd::SD2GenPolicy;

class SD2_TAFS_Solver : public SD2PairSolver_Base {
private:
    // Real-feature candidate state: 0 = inactive, 1 = active (re-selectable),
    // 2 = banned (collinear append failure; never scanned again).
    enum : uint8_t { kInactive = 0, kActive = 1, kBanned = 2 };

    double rho_{0.3};
    Eigen::VectorXd Xty_active_;
    Eigen::VectorXd mu_;
    std::vector<uint8_t> real_state_;

    struct Candidate {
        double abs_corr{0.0};
        std::size_t j{0};    // global index
        bool is_new{true};   // false: re-selected active feature (blend only)
    };

    Candidate find_best_non_pool() const;

    bool append_to_active_set(std::size_t winning_j, bool is_dummy, int pi, int pj);
    void afs_blend();

public:
    /**
     * @param X     Predictor matrix (n x p), preprocessed to the solver
     *              contract (centered, equal-norm columns); viewed, not copied.
     * @param y     Centered response vector (n); copied.
     * @param L_max Total dummy budget; 0 selects the auto budget 2p.
     * @param T_stop Early-stopping threshold T: the number of included
     *              dummies at which the race ends.
     * @param intercept True when the data were centered, so one degree of
     *              freedom goes to the intercept (effective n = n - 1).
     *              Default true.
     * @param seed  Seed of the dummy RNG; 0 (default) seeds from
     *              std::random_device.
     * @param policy Dummy-generation policy: OnDemand pool (default) or
     *              Geometric exact pair null (see SD2GenPolicy).
     * @param rho   AFS blending fraction in (0, 1]; 1 reduces to OMP.
     */
    SD2_TAFS_Solver(Eigen::Map<Eigen::MatrixXd>& X, Eigen::Map<Eigen::VectorXd>& y,
                    std::size_t L_max, std::size_t T_stop, bool intercept = true,
                    uint64_t seed = 0,
                    SD2GenPolicy policy = SD2GenPolicy::OnDemand,
                    double rho = 0.3);

    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;

    double get_rho() const { return rho_; }
};

} // namespace trex::tsolvers::sd
#endif
