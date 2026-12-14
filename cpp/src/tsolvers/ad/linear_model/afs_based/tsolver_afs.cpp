// ===================================================================================
// tsolver_afs.cpp
// ===================================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

// tsolvers includes
#include "tsolver_afs.hpp"

// utils includes
#include <utils/openmp/utils_openmp.hpp>

// ==================================================================================

namespace trex::tsolvers::ad::linear_model::afs_based {

// ==================================================================================
// Constructor Implementation
// ==================================================================================

TSolverAFS::TSolverAFS(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::MatrixXd>& D,
    Eigen::Map<Eigen::VectorXd>& y,
    const TSolverOptions& options)
    : TSolverBase(X, D, y, options), rho_(options.rho_afs) {

    if (!(rho_ > 0.0 && rho_ <= 1.0)) {
        throw std::invalid_argument("TAFS: rho_afs must be in (0, 1]. Got: " + ::trex::utils::text::number(rho_));
    }

    dropped_indices_.clear();
    if (normalize_ || intercept_) { preprocess(); }
    initialize_inactives();

    std::size_t p_tot = p_original_ + num_dummies_;
    max_actives_ = std::min(p_tot - dropped_indices_.size(), effective_n_);

    // With shrinkage each step moves only rho of the way to the OLS fit, so
    // convergence needs on the order of 1/rho more steps than pure stepwise.
    maxSteps_ = static_cast<std::size_t>(std::ceil(
        8.0 * static_cast<double>(std::min(max_actives_, effective_n_)) / rho_));

    log_info(concat_msg(
            solver_type_to_string(), " sequence\n",
            "  Samples (n): ", X.rows(), "\n",
            "  Features (p): ", p_tot, "\n",
            "  Shrinkage (rho): ", rho_, "\n",
            "  Max steps: ", maxSteps_, "\n"
    ));

    r_ = y_;
    init_beta_path_storage();

    double rss = y_.dot(y_);
    RSS_.emplace_back(rss);
    R2_.emplace_back(0.0);
    DoF_.emplace_back(intercept_dof());
    dummies_at_step_.reserve(maxSteps_ + 1);
    dummies_at_step_.push_back(0);

    initialize_correlations();
}

TSolverAFS::TSolverAFS() : TSolverBase() {}

// ============================================================================
// Core Algorithm Implementation
// ============================================================================

void TSolverAFS::execute_step(std::size_t T_stop, bool early_stop) {
    validate_connected();
    EigenThreadBudgetGuard eigen_thread_budget_guard(n_threads_);

    while (currentStep_ < maxSteps_ && !inactives_.empty() &&
           actives_.size() < effective_n_ &&
           (!early_stop || T_stop == 0 || count_active_dummies_ < T_stop)) {

        // 1. Max Correlation Screening
        // -----------------------------------
        auto [Cmax, new_vars] = find_tied_max_correlations();
        if (new_vars.empty() || Cmax < 100 * eps_) {
            log_info("The largest correlation is about 0 or no variable is left to add, so the path ends here.");
            break;
        }
        prune_tied_dummies(new_vars, T_stop, early_stop);
        apply_exchangeable_tie_break(new_vars);

        currentStep_++;
        std::vector<int> actions_this_step;
        any_dropped_ = false;


        // 2. Active Set & Cholesky Update
        // -----------------------------------
        for (auto j_new : new_vars) {
            // update_R never mutates R_, so only the rank needs restoring on rejection
            int rankR_backup = last_updateR_rank_;

            Eigen::MatrixXd newR = update_R(get_column(j_new), eps_);

            if (last_updateR_rank_ == static_cast<int>(actives_.size())) {
                last_updateR_rank_ = rankR_backup;
                dropped_indices_.push_back(j_new);
                actions_this_step.push_back(action_drop(j_new));
                any_dropped_ = true;
                log_warning(concat_msg("variable ", j_new,
                                       " (0-based) is collinear with the active set and was dropped."));
            } else {
                R_ = std::move(newR);
                actives_.push_back(j_new);
                actions_this_step.push_back(action_add(j_new));
                num_additions_++;
                std::erase(inactives_, j_new);
                if (j_new >= dummy_start_idx_) count_active_dummies_++;
            }
        }
        actions_.push_back(actions_this_step);

        if (actives_.empty() || R_.size() == 0) {
            log_warning("the active set or its Cholesky factor is empty, so the path ends here.");
            // Roll back the aborted step so actions_ stays aligned with the
            // diagnostics arrays (rejections remain in dropped_indices_) and
            // rebuild inactives_ so dropped columns cannot be re-selected.
            actions_.pop_back();
            currentStep_--;
            update_inactive_set();
            break;
        }


        // 3. OLS Estimation on the Active Set
        // -----------------------------------
        std::size_t k = actives_.size();
        Eigen::VectorXd b(k);
        for (std::size_t i = 0; i < k; ++i) {
            b(static_cast<Eigen::Index>(i)) = get_column(actives_[i]).dot(y_);
        }

        Eigen::VectorXd u = backsolve_T(R_, b);
        Eigen::VectorXd nu = backsolve(R_, u); // OLS coefficients


        // 4. Blending / Shrinkage
        // -----------------------------------
        // beta <- (1 - rho) * beta + rho * beta_hat on the sparse running
        // coefficients. actives_ is append-only, so support(beta) is always
        // a subset of the active set: decaying the stored entries and adding
        // rho * nu over the actives is the complete blend.
        for (double& v : beta_val_) { v *= (1.0 - rho_); }
        for (std::size_t i = 0; i < k; ++i) {
            running_beta_ref(actives_[i]) += rho_ * nu(static_cast<Eigen::Index>(i));
        }
        record_beta_step();


        // 5. Update Residuals
        // -----------------------------------
        r_ = y_;
        for (std::size_t j : actives_) {
            r_ -= get_column(j) * running_beta(j);
        }


        // 6. Diagnostics
        // -----------------------------------
        double rss = r_.dot(r_);
        RSS_.push_back(rss);
        R2_.push_back(1.0 - rss / RSS_[0]);
        update_dummy_tracking();
        DoF_.push_back(actives_.size() + intercept_dof());


        // 7. Update Inactives and Correlations
        // -----------------------------------
        update_inactive_set();
        update_correlations();
    }
}

// ==================================================================================
// Math Helpers
// ==================================================================================

void TSolverAFS::update_correlations() {
    refresh_inactive_correlations();
}

// ==================================================================================
// Serialization
// ==================================================================================

void TSolverAFS::save(const std::string& filename) const { save_impl(*this, filename); }

TSolverAFS TSolverAFS::load(const std::string& filename,
                              Eigen::Map<Eigen::MatrixXd>& X,
                              Eigen::Map<Eigen::MatrixXd>& D) {
    return load_impl<TSolverAFS>(filename, X, D);
}

// ==================================================================================
} /* End of namespace trex::tsolvers::ad::linear_model::afs_based */
// ==================================================================================
