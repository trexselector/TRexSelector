// ===================================================================================
// sd_tlars_solver.hpp
// ===================================================================================
#ifndef TSOLVERS_SD_TLARS_SOLVER_HPP
#define TSOLVERS_SD_TLARS_SOLVER_HPP

#include "sd_general_base.hpp"

namespace trex::tsolvers::sd {

class SD_TLARS_Solver : public SDGeneralSolver_Base {
private:
    double A_A_{0.0};
    std::vector<int> Sign_;

    bool update_active_set(std::size_t winning_j);

    Eigen::VectorXd sign_vector() const;
    Eigen::VectorXd equiangular_direction(const Eigen::Ref<const Eigen::VectorXd>& sign);
    Eigen::VectorXd equiangular_vector(const Eigen::Ref<const Eigen::VectorXd>& w_A) const;
    std::pair<double, Eigen::VectorXd> compute_step_size(double Cmax, const Eigen::Ref<const Eigen::VectorXd>& u);

public:
    /**
     * @brief SD-TLARS over sparse balanced Rademacher dummies.
     *
     * @param X     Predictor matrix (n x p), preprocessed to the solver
     *              contract (centered, equal-norm columns); viewed, not copied.
     * @param y     Centered response vector (n); copied.
     * @param rho_d Dummy non-zero fraction (2k ~= rho_d * n). Pass 0 to
     *              auto-calibrate k from the data via sd_calibration
     *              (pilot screen + MC, stopped at the first feasible k). The
     *              result is readable via get_auto_calibration(), and its
     *              table ends at the recommended k.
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
    SD_TLARS_Solver(Eigen::Map<Eigen::MatrixXd>& X, Eigen::Map<Eigen::VectorXd>& y,
                    double rho_d, std::size_t L_max, std::size_t T_stop, bool intercept = true,
                    uint64_t seed = 0);

    void execute_step(std::size_t T_stop = 0, bool early_stop = true) override;
};

} // namespace trex::tsolvers::sd
#endif
