// ==================================================================================
// tsolver_mp.cpp
// ==================================================================================
/**
* @file tsolver_mp.cpp
*
* @brief Implementation of the Terminating Matching Pursuit (T-MP) solver.
*/
// ==================================================================================

// std includes
#include <algorithm>
#include <fstream>
#include <stdexcept>

// tsolvers includes
#include <tsolvers/ad/linear_model/omp_based/tsolver_mp.hpp>
#include <tsolvers/ad/solver_utils/memory_bytes.hpp>

// ==================================================================================

// Embedded into trex::tsolvers::ad::linear_model::omp_based namespace
namespace trex::tsolvers::ad::linear_model::omp_based {

// ==================================================================================
// Constructors
// ==================================================================================

TSolverMP::TSolverMP(SolverTypeOMPBased solver_type)
    : TSolverOMP(solver_type) {}

// ==================================================================================
// Main Algorithm: execute_step()
// ==================================================================================

void TSolverMP::execute_step(std::size_t T_stop, bool early_stop) {
    validate_connected();
    EigenThreadBudgetGuard eigen_thread_budget_guard(n_threads_);

    while (currentStep_ < maxSteps_ &&
           actives_.size() < effective_n_ &&
           (!early_stop || T_stop == 0 || count_active_dummies_ < T_stop)) {

        // ==========================================================
        // STEP 1: Find max |c^{n}| among ALL variables
        // ==========================================================
        auto [Cmax, new_vars] = find_tied_max_correlations();
        if (new_vars.empty() || Cmax < 100 * eps_) {
            log_info("The largest correlation is about 0 or no variable is left to add, so the path ends here.");
            break;
        }

        prune_tied_dummies(new_vars, T_stop, early_stop);
        apply_exchangeable_tie_break(new_vars);

        // MP: single-atom update — take primary atom after tie-breaking
        const std::size_t col_idx = new_vars[0];

        // ==========================================================
        // STEP 2: Update active set (with inherited dummy tracking)
        // ==========================================================
        actions_.emplace_back(update_active_set({col_idx}));
        if (actives_.empty()) {
            log_warning("the active set is empty, so the path ends here.");
            break;
        }

        // ==========================================================
        // STEP 3: Step size
        // alpha^{n} = c^{n}_{i^{n}} = <r^{n-1}, x_{i^{n}}>
        // ==========================================================
        step_size_ = correlations_[static_cast<Eigen::Index>(col_idx)];
        if (std::abs(step_size_) < eps_) {
            log_info("The step size is about 0, so the path ends here.");
            break;
        }

        // ==========================================================
        // STEP 4: Increment coefficient: beta_A^{n}[i^{n}] += alpha^{n}
        // ==========================================================
        auto it = std::find(
            actives_.begin(), actives_.end(), col_idx);
        std::size_t atom_idx = static_cast<std::size_t>(
            std::distance(actives_.begin(), it));
        increment_coefficient(atom_idx);

        // ==========================================================
        // STEP 5: Subtract atom contribution from residual:
        // r^{n} = r^{n-1} - alpha^{n} * x_{i^{n}}
        // ==========================================================
        subtract_atom(col_idx);

        // ==========================================================
        // STEP 6: Path and diagnostics
        // ==========================================================
        currentStep_++;
        update_beta_path();

        double rss = r_.dot(r_);
        RSS_.emplace_back(rss);
        R2_.emplace_back(1.0 - rss / RSS_[0]);
        update_dummy_tracking();
        DoF_.emplace_back(actives_.size() + intercept_dof());

        // ==========================================================
        // STEP 7: Update correlations c^{n} = X^T r for ALL variables
        // ==========================================================
        update_correlations();
    }
}

// ==================================================================================
// MP-Specific Helper Methods
// ==================================================================================

void TSolverMP::increment_coefficient(std::size_t atom_idx) {
    // beta_A^{n}[i^{n}] = beta_A^{n-1}[i^{n}] + alpha^{n}
    active_coefficients_[static_cast<Eigen::Index>(atom_idx)] += step_size_;
}

void TSolverMP::subtract_atom(std::size_t col_idx) {
    // r^{n} = r^{n-1} - alpha^{n} * x_{i^{n}}
    r_.noalias() -= step_size_ * get_column(col_idx);
}

void TSolverMP::update_beta_path() {
    // active_coefficients_ is already the sparse coefficient vector over
    // actives_ — snapshot it directly.
    set_running_beta(actives_, active_coefficients_);
    record_beta_step();
}

// ==================================================================================
// Overrides
// ==================================================================================

std::pair<double, std::vector<std::size_t>>
TSolverMP::find_tied_max_correlations() const {
    // Scan ALL non-dropped variables (atom re-selection is allowed in MP)
    return find_tied_max_correlations_all_non_dropped();
}

std::vector<int>
TSolverMP::update_active_set(const std::vector<std::size_t>& new_vars) {

    std::vector<int> actions_this_step;

    for (auto j_new : new_vars) {
        bool already_active = (std::find(actives_.begin(),
                                         actives_.end(), j_new)
                                != actives_.end());

        actions_this_step.push_back(action_add(j_new));

        if (!already_active) {
            // New atom: append to active set, initialize coefficient to 0
            actives_.push_back(j_new);
            num_additions_++;

            // Keep the actives/inactives partition invariant intact for the
            // public getters (selection itself scans all non-dropped columns)
            std::erase(inactives_, j_new);

            active_coefficients_.conservativeResize(
                static_cast<Eigen::Index>(actives_.size()));
            active_coefficients_(
                static_cast<Eigen::Index>(actives_.size() - 1)) = 0.0;

            if (j_new >= dummy_start_idx_) {
                count_active_dummies_++;
            }
        }
        // Re-selected atom: action recorded, no structural change to actives_
        // Coefficient updated via beta_A^n[i^n] += alpha^n
    }

    return actions_this_step;
}

void TSolverMP::update_correlations() {
    // c^n = X^T r for ALL non-dropped variables (to allow re-selection)
    refresh_all_correlations();
}

// ==================================================================================
// Memory report
// ==================================================================================

std::size_t TSolverMP::get_memory_bytes() const noexcept {
    return TSolverOMP::get_memory_bytes() +
           solver_utils::memory_bytes::bytes_of(active_coefficients_);
}

// ==================================================================================
// De-/Serialization
// ==================================================================================

void TSolverMP::save(const std::string& filename) const { save_impl(*this, filename); }

TSolverMP TSolverMP::load(const std::string& filename,
                            Eigen::Map<Eigen::MatrixXd>& X,
                            Eigen::Map<Eigen::MatrixXd>& D) {
    return load_impl<TSolverMP>(filename, X, D);
}

// ==================================================================================
} /* End of namespace trex::tsolvers::ad::linear_model::omp_based */
