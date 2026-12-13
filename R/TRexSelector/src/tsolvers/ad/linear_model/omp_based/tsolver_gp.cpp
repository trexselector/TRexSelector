// ==================================================================================
// tsolver_gp.cpp
// ==================================================================================

// std includes
#include <algorithm>
#include <fstream>
#include <stdexcept>

// tsolvers includes
#include <tsolvers/ad/linear_model/omp_based/tsolver_gp.hpp>
#include <tsolvers/ad/solver_utils/memory_bytes.hpp>

// ==================================================================================

// Embedded into trex::tsolvers::ad::linear_model::omp_based namespace
namespace trex::tsolvers::ad::linear_model::omp_based {


// ==================================================================================
// Constructors
// ==================================================================================

TSolverGP::TSolverGP(SolverTypeOMPBased solver_type)
    : TSolverOMP(solver_type) {}

// ==================================================================================
// Main Algorithm: execute_step()
// ==================================================================================

void TSolverGP::execute_step(std::size_t T_stop, bool early_stop) {
    validate_connected();
    // Set openMP dominance for the entire algorithm
    EigenThreadBudgetGuard eigen_thread_budget_guard(n_threads_);

    while (currentStep_ < maxSteps_ &&
           actives_.size() < effective_n_ &&
           (!early_stop || T_stop == 0 || count_active_dummies_ < T_stop)) {

        // =============================================================
        // STEP 1: Find max abs correlation |c^{n}| among ALL variables
        // =============================================================

        auto [Cmax, new_vars] = find_tied_max_correlations();
        if (new_vars.empty() || Cmax < 100 * eps_) {
            log_info("The largest correlation is about 0 or no variable is left to add, so the path ends here.");
            break;
        }

        prune_tied_dummies(new_vars, T_stop, early_stop);
        apply_exchangeable_tie_break(new_vars);

        // =============================================================
        // STEP 2: Update active set (with inherited dummy tracking)
        // =============================================================

        actions_.emplace_back(update_active_set(new_vars));
        if (actives_.empty()) {
            log_warning("the active set is empty, so the path ends here.");
            break;
        }

        // ===========================================================
        // STEP 3: Compute gradient direction: d^{n} = c^{n}_A
        // ===========================================================

        compute_gradient_direction();

        // ===========================================================
        // STEP 4: Projected direction: p^{n} = X_A * d^{n}
        // ===========================================================
        project_direction();

        // ===========================================================
        // STEP 5: Compute step size
        // alpha^{n} = <r^{n-1}, p^{n}> / ||p^{n}||^2
        // ===========================================================

        step_size_ = compute_step_size();  // alpha_n = <r, c> / ||c||^2
        if (std::abs(step_size_) < eps_) {
            log_info("The step size is about 0, so the path ends here.");
            break;
        }

        // ==========================================================
        // STEP 6: Update active coefficients
        // beta^{n}_A = beta^{n-1}_A + alpha^{n} * d^{n}
        // ==========================================================

        update_active_coefficients();

        // ==========================================================
        // STEP 7: Update residuals:
        // r^{n} = r^{n-1} - alpha^{n} * p^{n}
        // ==========================================================

        update_residuals();

        // ==========================================================
        // STEP 8: Update path and diagnostics
        // ==========================================================

        currentStep_++;
        update_beta_path();

        double rss = r_.dot(r_);
        RSS_.emplace_back(rss);
        R2_.emplace_back(1.0 - rss / RSS_[0]);
        update_dummy_tracking();
        DoF_.emplace_back(actives_.size() + intercept_dof());

        // ==========================================================
        // STEP 9: Update correlations for ALL variables
        // c^{n} = X^{T} * r
        // ==========================================================

        update_correlations();
    }
}


// ==================================================================================
// GP-Specific Helper Methods
// ==================================================================================

void TSolverGP::compute_gradient_direction() {

    // Gradient for active variables: d^{n} = c^{n}_A = X^{T}_A r
    Eigen::Index k = static_cast<Eigen::Index>(actives_.size());
    direction_.resize(k);

    for (Eigen::Index i = 0; i < k; ++i) {
        direction_[i] = correlations_[static_cast<Eigen::Index>(actives_[i])];
    }
}


void TSolverGP::project_direction() {

    // Projected direction into data space: p^{n} = X_A * d^{n}
    Eigen::Index n = X_->rows();
    projected_direction_.resize(n);
    projected_direction_.setZero();

    // p^{n} = X_A * d^{n} (manual loop for memory efficiency in p >> n)
    for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(actives_.size()); ++i) {
        projected_direction_ += direction_[i] *
                                get_column(static_cast<Eigen::Index>(actives_[i]));
    }
}


double TSolverGP::compute_step_size() {
    // Step size: alpha^{n} = <r^{n-1}, p^{n}> / ||p^{n}||^2
    double numerator = r_.dot(projected_direction_);
    double denominator = projected_direction_.squaredNorm();

    if (denominator < eps_) { // implicit collinearity check
        log_warning("the squared norm of the direction is about 0, a numerical issue.");
        return 0.0; // no update
    }

    double step = numerator / denominator;

    // Sanity check: a huge step is amplified numerical garbage, not progress.
    // Returning 0 makes the caller terminate cleanly with the path intact.
    if (std::abs(step) > 1e10) {
        log_warning("the computed step size is huge, so the path ends here.");
        return 0.0;
    }

    return step;
}


void TSolverGP::update_active_coefficients() {
    std::size_t k = actives_.size();

    // Ensure active_coefficients_ has correct size
    if (static_cast<std::size_t>(active_coefficients_.size()) != k) {
        active_coefficients_.conservativeResize(static_cast<Eigen::Index>(k));
    }

    // beta_A^n = beta_A^{n-1} + alpha^n * d^n
    for (std::size_t i = 0; i < k; ++i) {
        active_coefficients_[static_cast<Eigen::Index>(i)] +=
            step_size_ * direction_[static_cast<Eigen::Index>(i)];
    }
}


void TSolverGP::update_residuals() {
    // GP residual update: r^{n} = r^{n-1} - alpha^{n} * p^{n}
    r_.noalias() -= step_size_ * projected_direction_;
}


void TSolverGP::update_beta_path() {
    // active_coefficients_ is already the sparse coefficient vector over
    // actives_ — snapshot it directly.
    set_running_beta(actives_, active_coefficients_);
    record_beta_step();
}


// ==================================================================================
// Overrides
// ==================================================================================

std::pair<double, std::vector<std::size_t>>
TSolverGP::find_tied_max_correlations() const {
    // Scan ALL non-dropped variables (atom re-selection is allowed in GP)
    return find_tied_max_correlations_all_non_dropped();
}


std::vector<int> TSolverGP::update_active_set(const std::vector<std::size_t>& new_vars) {

    std::vector<int> actions_this_step;

    for (auto j_new : new_vars) {
        // Check if variable is already active (GP re-selection)
        bool already_active = (std::find(actives_.begin(),
                               actives_.end(), j_new)
                               != actives_.end());

        actions_this_step.push_back(action_add(j_new));

        if (!already_active) {
            // New atom: add directly
            actives_.push_back(j_new);
            num_additions_++;

            // Keep the actives/inactives partition invariant intact for the
            // public getters (selection itself scans all non-dropped columns)
            std::erase(inactives_, j_new);

            // Initialize coefficient
            active_coefficients_.conservativeResize(
                static_cast<Eigen::Index>(actives_.size()));
            active_coefficients_(static_cast<Eigen::Index>(actives_.size() - 1)) = 0.0;

            // Track dummy entry
            if (j_new >= dummy_start_idx_) {
                count_active_dummies_++;
            }
        }
    }

    return actions_this_step;
}


void TSolverGP::update_correlations() {
    // c^n = X^T r for ALL non-dropped variables (to allow re-selection)
    refresh_all_correlations();
}


// ==================================================================================
// Memory report
// ==================================================================================

std::size_t TSolverGP::get_memory_bytes() const noexcept {
    using solver_utils::memory_bytes::bytes_of;
    return TSolverOMP::get_memory_bytes() + bytes_of(direction_) +
           bytes_of(projected_direction_) + bytes_of(active_coefficients_);
}


// ==================================================================================
// De-/Serialization
// ==================================================================================

void TSolverGP::save(const std::string& filename) const { save_impl(*this, filename); }


TSolverGP TSolverGP::load(const std::string& filename,
                            Eigen::Map<Eigen::MatrixXd>& X,
                            Eigen::Map<Eigen::MatrixXd>& D) {
    return load_impl<TSolverGP>(filename, X, D);
}

// ==================================================================================
} /* End of namespace trex::tsolvers::ad::linear_model::omp_based */
