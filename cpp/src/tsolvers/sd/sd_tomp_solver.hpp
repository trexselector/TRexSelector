// ===================================================================================
// sd_tomp_solver.hpp
// ===================================================================================
#ifndef TSOLVERS_SD_TOMP_SOLVER_HPP
#define TSOLVERS_SD_TOMP_SOLVER_HPP
// ===================================================================================
/**
 * @file sd_tomp_solver.hpp
 *
 * @brief SD-TOMP: Orthogonal Matching Pursuit racing the original features
 *        against sparse balanced Rademacher dummies.
 *
 * @details Greedy twin of SD_TLARS_Solver (same dummy law, same on-demand
 *          pool race): each step takes the argmax of |<., r>| over all
 *          candidates and performs a full OLS refit on the active set
 *          (Cholesky append + triangular solves). The full refit keeps r
 *          orthogonal to the active span, which structurally removes the
 *          duplicate-collinearity problem (a dependent column's correlation
 *          is ~0). Only the first materialization of a dummy counts toward
 *          the early-stopping threshold T.
 */
// ===================================================================================

#include "sd_general_base.hpp"

namespace trex::tsolvers::sd {

class SD_TOMP_Solver : public SDGeneralSolver_Base {
private:
    Eigen::VectorXd Xty_active_;
    Eigen::VectorXd mu_;

    bool append_to_active_set(std::size_t winning_j);
    void ols_refit();

public:
    /**
     * @brief SD-TOMP over sparse balanced Rademacher dummies.
     *
     * @param X     Predictor matrix (n x p), preprocessed to the solver
     *              contract (centered, equal-norm columns); viewed, not copied.
     * @param y     Centered response vector (n); copied.
     * @param rho_d Dummy non-zero fraction (2k ~= rho_d * n). Pass 0 to
     *              auto-calibrate k from the data via sd_calibration.
     *              The result is readable via get_auto_calibration(), and
     *              its table ends at the recommended k.
     * @param L_max Total dummy budget. Pass 0 for the auto budget:
     *              the calibration's L when rho_d == 0, else 2p.
     * @param T_stop Early-stopping threshold T: the number of included
     *              dummies at which the race ends; the materialized dummy
     *              cache holds T_stop columns.
     * @param intercept True when the data were centered, so one degree of
     *              freedom goes to the intercept (effective n = n - 1).
     *              Default true.
     * @param seed  Seed of the dummy RNG; 0 (default) seeds from
     *              std::random_device.
     */
    SD_TOMP_Solver(Eigen::Map<Eigen::MatrixXd>& X, Eigen::Map<Eigen::VectorXd>& y,
                   double rho_d, std::size_t L_max, std::size_t T_stop, bool intercept = true,
                   uint64_t seed = 0);

    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;
};

} // namespace trex::tsolvers::sd
#endif
