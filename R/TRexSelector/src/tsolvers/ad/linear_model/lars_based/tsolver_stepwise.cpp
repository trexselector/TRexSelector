// =============================================================================
// tsolver_stepwise.cpp
// =============================================================================
/**
 * @file tsolver_stepwise.cpp
 * @brief Implementation of TSolverStepwise, a T-LARS-based stepwise
 * regression solver. It is mathematically equivalent to OMP.
 * The method performs no variable removals.
 */
// =============================================================================

// std includes
#include <fstream>
#include <stdexcept>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_stepwise.hpp>


// ============================================================================

// Embedded into namespace trex::tsolvers::ad::linear_model::lars_based
namespace trex::tsolvers::ad::linear_model::lars_based {

// ============================================================================
// Core Algorithm Implementation: execute_step()
// ============================================================================

void TSolverStepwise::execute_step(std::size_t T_stop, bool early_stop) {
    validate_connected();

    // Set openMP dominance for the entire algorithm
    EigenThreadBudgetGuard eigen_thread_budget_guard(n_threads_);

    while (
        currentStep_ < maxSteps_ &&
        !inactives_.empty() &&
        actives_.size() < effective_n_ &&
        (!early_stop || T_stop == 0 || count_active_dummies_ < T_stop)
    ) {

        // ========================================================
        // STEP 1: Use pre-computed correlations
        // ========================================================
        auto [Cmax, new_vars] = find_tied_max_correlations();

        if (new_vars.empty() || Cmax < 100 * eps_) {
            log_info("The largest correlation is about 0 or no variable is left to add, so the path ends here.");
            break;
        }

        prune_tied_dummies(new_vars, T_stop, early_stop);

        // ========================================================
        // STEP 2: Increment step counter and record lambda
        // ========================================================
        currentStep_++;
        lambda_.push_back(Cmax);

        // ========================================================
        // STEP 3: Active set update
        // ========================================================
        actions_.emplace_back(update_active_set(new_vars));

        if (actives_.empty() || R_.size() == 0) {
            log_warning("the active set or its Cholesky factor is empty, so the path ends here.");
            // Roll back the aborted step so actions_/lambda_ stay aligned
            // with the diagnostics arrays (rejections remain recorded in
            // dropped_indices_) and rebuild inactives_ so dropped columns
            // cannot be re-selected.
            actions_.pop_back();
            lambda_.pop_back();
            currentStep_--;
            update_inactive_set();
            break;
        }

        // ========================================================
        // STEP 4: Full step to axis-aligned solution
        // ========================================================
        Eigen::VectorXd sign_vec = sign_vector();
        Eigen::VectorXd w_A = equiangular_direction(sign_vec);
        Eigen::VectorXd u = equiangular_vector(w_A);

        // T-Stepwise takes full orthogonal step (reduces correlations to zero)
        double gamma = Cmax / A_A_;

        // ========================================================
        // STEP 5: Update beta coefficients and residuals
        // ========================================================
        update_beta_path(w_A, gamma);
        record_beta_step();
        r_ -= gamma * u;

        // ========================================================
        // STEP 6: Update diagnostics
        // ========================================================
        double rss = r_.dot(r_);
        RSS_.push_back(rss);
        R2_.push_back(1.0 - rss / RSS_[0]);

        // Track dummy count and compute DoF (includes dummies + intercept)
        update_dummy_tracking();
        DoF_.push_back(actives_.size() + intercept_dof());

        // ========================================================
        // STEP 7: Update inactive set and recompute correlations
        // ========================================================
        // Update inactives first because we completely recompute correlations
        // from the residual (unlike TLARS/TLASSO which do incremental updates)
        update_inactive_set();
        zero_all_signs();
        recompute_correlations();
    }
}


// ============================================================================
// Internal Helper
// ============================================================================

void TSolverStepwise::zero_all_signs() {
    // Reset signs to zero for orthogonal (axis-aligned) steps.
    // This ensures each new variable enters with fresh correlation sign.
    Sign_.assign(Sign_.size(), 0);
}

void TSolverStepwise::recompute_correlations() {
    // Full recomputation X^T r over inactives (shared base helper)
    refresh_inactive_correlations();
}


// ============================================================================
// Serialization Implementation
// ============================================================================

void TSolverStepwise::save(const std::string& filename) const { save_impl(*this, filename); }


TSolverStepwise TSolverStepwise::load(const std::string& filename,
                                        Eigen::Map<Eigen::MatrixXd>& X,
                                        Eigen::Map<Eigen::MatrixXd>& D) {
    return load_impl<TSolverStepwise>(filename, X, D);
}

// ============================================================================
} /* End of namespace trex::tsolvers::ad::linear_model::lars_based */
