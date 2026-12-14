// ===================================================================================
// tsolver_omp.cpp
// ===================================================================================

// std includes
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>

// tsolvers includes
#include <tsolvers/ad/linear_model/omp_based/tsolver_omp.hpp>
#include <tsolvers/ad/solver_utils/memory_bytes.hpp>

// utils includes
#include <utils/openmp/utils_openmp.hpp>

// ==================================================================================

// Embedded into trex::tsolvers::ad::linear_model::omp_based namespace
namespace trex::tsolvers::ad::linear_model::omp_based {

// ==================================================================================


// ==================================================================================
// Constructor Implementation
// ==================================================================================

TSolverOMP::TSolverOMP(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::MatrixXd>& D,
    Eigen::Map<Eigen::VectorXd>& y,
    const TSolverOptions& options)
    : TSolverOMP(X, D, y, options, SolverTypeOMPBased::TOMP) {}


TSolverOMP::TSolverOMP(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::MatrixXd>& D,
    Eigen::Map<Eigen::VectorXd>& y,
    const TSolverOptions& options,
    SolverTypeOMPBased algorithm_type)
    : TSolverBase(X, D, y, options),
      algo_type_(algorithm_type) {

    // 1. Inherited Preprocessing
    dropped_indices_.clear();
    if (normalize_ || intercept_) { preprocess(); }
    initialize_inactives();

    // 2. State Limits
    std::size_t p_tot = p_original_ + num_dummies_;
    max_actives_ = std::min(p_tot - dropped_indices_.size(), effective_n_);
    maxSteps_ = 8 * std::min(max_actives_, effective_n_);

    log_info(concat_msg(
            solver_type_to_string(), " sequence\n",
            "  Samples (n): ", X.rows(), "\n",
            "  Features (p): ", p_tot, " (", p_original_, " real + ", num_dummies_, " dummies)\n",
            "  Max steps: ", maxSteps_, "\n"
    ));

    // 3. Initialize State
    r_ = y_;
    init_beta_path_storage();

    double rss = y_.dot(y_);
    RSS_.emplace_back(rss);
    R2_.emplace_back(0.0);
    DoF_.emplace_back(intercept_dof());
    dummies_at_step_.reserve(maxSteps_ + 1);
    dummies_at_step_.push_back(0);

    // 4. Initial correlations
    initialize_correlations();
}

// Delegator constructor for protected use
TSolverOMP::TSolverOMP(SolverTypeOMPBased type) : TSolverBase(), algo_type_(type) {}
TSolverOMP::TSolverOMP() : TSolverBase(), algo_type_(SolverTypeOMPBased::TOMP) {}


// ============================================================================
// Core Algorithm Implementation
// ============================================================================

void TSolverOMP::execute_step(std::size_t T_stop, bool early_stop) {
    validate_connected();
    // Set openMP dominance for the entire algorithm
    EigenThreadBudgetGuard eigen_thread_budget_guard(n_threads_);

    while (currentStep_ < maxSteps_ && !inactives_.empty() &&
           actives_.size() < effective_n_ &&
           (!early_stop || T_stop == 0 || count_active_dummies_ < T_stop)) {

        // ========================================================
        // STEP 1: Max correlation
        // ========================================================
        auto [Cmax, new_vars] = find_tied_max_correlations();
        if (new_vars.empty() || Cmax < 100 * eps_) {
            log_info("The largest correlation is about 0 or no variable is left to add, so the path ends here.");
            break;
        }
        prune_tied_dummies(new_vars, T_stop, early_stop);
        apply_exchangeable_tie_break(new_vars);

        // ========================================================
        // STEP 2: Active set update
        // ========================================================
        actions_.emplace_back(update_active_set(new_vars));
        if (actives_.empty() || R_.size() == 0) {
            log_warning("the active set or its Cholesky factor is empty, so the path ends here.");
            break;
        }

        // ========================================================
        // STEP 3: Beta path and residuals
        // ========================================================
        currentStep_++;
        update_beta_path();
        update_residuals();

        double rss = r_.dot(r_);
        RSS_.push_back(rss);
        R2_.push_back(1.0 - rss / RSS_[0]);
        update_dummy_tracking();
        DoF_.push_back(actives_.size() + intercept_dof());

        // ========================================================
        // STEP 4: Inactives and Correlations update
        // ========================================================
        update_inactive_set();
        update_correlations();
    }
}

// ==================================================================================
// Math Helpers (Routed via get_column)
// ==================================================================================

void TSolverOMP::update_correlations() {
    refresh_inactive_correlations();
}


std::vector<int> TSolverOMP::update_active_set(const std::vector<std::size_t>& new_vars) {
    std::vector<int> actions_this_step;
    any_dropped_ = false;

    for (auto j_new : new_vars) {
        // update_R never mutates R_, so only the rank needs restoring on
        // rejection.
        int rankR_backup = last_updateR_rank_;
        std::size_t active_size_backup = actives_.size();

        Eigen::MatrixXd newR = update_R(get_column(j_new), eps_);

        if (last_updateR_rank_ == static_cast<int>(active_size_backup)) {
            last_updateR_rank_ = rankR_backup;
            dropped_indices_.push_back(j_new);
            actions_this_step.push_back(action_drop(j_new));
            any_dropped_ = true;
            log_warning(concat_msg("variable ", j_new, " (0-based) is collinear with the active set and was dropped."));
        } else {
            R_ = std::move(newR);
            actives_.push_back(j_new);
            actions_this_step.push_back(action_add(j_new));
            num_additions_++;
            std::erase(inactives_, j_new);
            if (j_new >= dummy_start_idx_) count_active_dummies_++;
        }
    }
    return actions_this_step;
}


void TSolverOMP::update_beta_path() {
    std::size_t k = actives_.size();

    // X_A^T y in active-set order. The active set of this family only grows
    // (additions are appended, rejected candidates never enter), so the
    // cached prefix stays valid and only the new entries are computed.
    if (xty_active_.size() > k) { xty_active_.clear(); }
    for (std::size_t i = xty_active_.size(); i < k; ++i) {
        xty_active_.push_back(get_column(actives_[i]).dot(y_));
    }
    Eigen::Map<const Eigen::VectorXd> b(xty_active_.data(), static_cast<Eigen::Index>(k));

    Eigen::VectorXd u = backsolve_T(R_, b);
    Eigen::VectorXd beta_A = backsolve(R_, u);

    // Full OLS refit: the step's support IS the active set.
    set_running_beta(actives_, beta_A);
    record_beta_step();
}


void TSolverOMP::update_residuals() {
    r_ = y_;
    std::size_t k = actives_.size();

    for (std::size_t i = 0; i < k; ++i) {
        std::size_t j = actives_[i];
        r_ -= get_column(j) * running_beta(j);
    }
}


// ==================================================================================
// Memory report
// ==================================================================================

std::size_t TSolverOMP::get_memory_bytes() const noexcept {
    return TSolverBase::get_memory_bytes() + solver_utils::memory_bytes::bytes_of(xty_active_);
}


// ==================================================================================
// Serialization
// ==================================================================================

void TSolverOMP::save(const std::string& filename) const { save_impl(*this, filename); }


TSolverOMP TSolverOMP::load(const std::string& filename,
                              Eigen::Map<Eigen::MatrixXd>& X,
                              Eigen::Map<Eigen::MatrixXd>& D) {
    return load_impl<TSolverOMP>(filename, X, D);
}

// ==================================================================================
} /* End of namespace namespace trex::tsolvers::ad::linear_model::omp_based */
