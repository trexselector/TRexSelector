// ===================================================================================
// sd2_tlars_solver.hpp
// ===================================================================================
#ifndef TSOLVERS_SD2_TLARS_SOLVER_HPP
#define TSOLVERS_SD2_TLARS_SOLVER_HPP
// ===================================================================================
/**
 * @file sd2_tlars_solver.hpp
 *
 * @brief SD-TLARS specialized to 2-sparse Rademacher dummies d = s*(e_i - e_j),
 *        s = ||x|| / sqrt(2). Pair-arithmetic twin of SD_TLARS_Solver.
 *
 * @details Every dummy operation is dot-free (see sd2_pair_base.hpp for the
 *          shared pair machinery):
 *            - generation:              O(1) (two uniform index draws)
 *            - correlation  <d, r>:     s * (r_i - r_j)
 *            - step size    <d, u>:     s * (u_i - u_j)
 *            - Cholesky cross products: O(1) per active column
 *            - equiangular vector u:    two entries touched per active dummy
 *          No dummy column is ever materialized; an active dummy is just its
 *          (i, j) pair. Consequently execute_step(T) is not limited by the
 *          constructor's T_stop.
 *
 *          The RNG draw pattern replicates SD_TLARS_Solver's partial
 *          Fisher-Yates at k = 1, so for the same seed both solvers race the
 *          same dummy stream and should produce the same selection path (up
 *          to floating-point rounding differences at exact ties).
 *
 *          Under the Geometric policy virtual dummies contribute no
 *          constraint to the LARS step size.
 */
// ===================================================================================

#include "sd2_pair_base.hpp"

#include <tuple>
#include <utility>

namespace trex::tsolvers::sd {

// SD2GenPolicy lives in sd2_pair_base.hpp (shared by the whole pair
// family); re-exported here so lars_based::SD2GenPolicy keeps resolving.
using trex::tsolvers::sd::SD2GenPolicy;

class SD2_TLARS_Solver : public SD2PairSolver_Base {
private:
    double A_A_{0.0};
    std::vector<int> Sign_;

    bool update_active_set(std::size_t winning_j, bool is_dummy,
                         int pi, int pj, double corr);
    Eigen::VectorXd sign_vector() const;
    Eigen::VectorXd equiangular_direction(const Eigen::Ref<const Eigen::VectorXd>& sign);
    Eigen::VectorXd equiangular_vector(const Eigen::Ref<const Eigen::VectorXd>& w_A) const;
    std::pair<double, Eigen::VectorXd> compute_step_size(double Cmax, const Eigen::Ref<const Eigen::VectorXd>& u);

public:
    /// @param X Predictor matrix (n x p), preprocessed to the solver contract
    ///        (centered, equal-norm columns); viewed, not copied.
    /// @param y Centered response vector (n); copied.
    /// @param L_max Total dummy budget; 0 selects the auto budget 2p.
    /// @param T_stop Early-stopping threshold T: the number of included dummies
    ///        at which the race ends.
    /// @param intercept True when the data were centered, so one degree of
    ///        freedom goes to the intercept (effective n = n - 1). Default true.
    /// @param seed Seed of the dummy RNG; 0 (default) seeds from std::random_device.
    /// @param policy Dummy-generation policy: OnDemand pool (default) or Geometric
    ///        exact pair null (see SD2GenPolicy).
    SD2_TLARS_Solver(Eigen::Map<Eigen::MatrixXd>& X, Eigen::Map<Eigen::VectorXd>& y,
                     std::size_t L_max, std::size_t T_stop, bool intercept = true,
                     uint64_t seed = 0,
                     SD2GenPolicy policy = SD2GenPolicy::OnDemand);

    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;
};

} // namespace trex::tsolvers::sd
#endif
