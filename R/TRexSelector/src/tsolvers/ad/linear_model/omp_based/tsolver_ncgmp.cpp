// ===================================================================================
// tsolver_ncgmp.cpp
// ===================================================================================

#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include <tsolvers/ad/linear_model/omp_based/tsolver_ncgmp.hpp>
#include <utils/openmp/utils_openmp.hpp>

// ==================================================================================

// Embedding into namespace trex::tsolvers::ad::linear_model::omp_based
namespace trex::tsolvers::ad::linear_model::omp_based {

// ==================================================================================
// Constructor Implementation
// ==================================================================================

TSolverNCGMP::TSolverNCGMP(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::MatrixXd>& D,
    Eigen::Map<Eigen::VectorXd>& y,
    const TSolverOptions& options)

    : TSolverBase(X, D, y, options),
      variant_(options.ncgmp_variant) {

    dropped_indices_.clear();
    if (normalize_ || intercept_) { preprocess(); }
    initialize_inactives();

    std::size_t p_tot = p_original_ + num_dummies_;
    max_actives_ = std::min(p_tot - dropped_indices_.size(), effective_n_);

    // Both variants stop by the rules of the solver they reduce to (T-MP and
    // T-OMP share them): at most effective_n_ distinct atoms and
    // 8 x min(max_actives_, effective_n_) steps.
    maxSteps_ = 8 * std::min(max_actives_, effective_n_);

    log_info(concat_msg(
            solver_type_to_string(), " sequence\n",
            "  Samples (n): ", X.rows(), "\n",
            "  Features (p): ", p_tot, "\n",
            "  Max steps: ", maxSteps_, "\n"
    ));

    // Path storage is sparse (per-step support only).
    r_ = y_;
    init_beta_path_storage();

    double rss = y_.dot(y_);
    RSS_.emplace_back(rss);
    R2_.emplace_back(0.0);
    DoF_.emplace_back(intercept_dof());
    dummies_at_step_.push_back(0);

    initialize_correlations();
}

TSolverNCGMP::TSolverNCGMP() : TSolverBase() {}

// ============================================================================
// Core Algorithm Implementation
// ============================================================================

void TSolverNCGMP::execute_step(std::size_t T_stop, bool early_stop) {
    validate_connected();
    EigenThreadBudgetGuard eigen_thread_budget_guard(n_threads_);

    // Fully Corrective: collinear rejections must not create standalone
    // actions_ entries (they would desync actions_ from the per-step
    // diagnostics arrays); they are prepended to the next successful step.
    std::vector<int> pending_drop_actions;

    // Line Search (MP) re-selects active atoms, so an empty inactive set does
    // not end it; like T-MP it stops once effective_n_ distinct atoms are
    // active, via maxSteps_, T_stop, or vanishing correlations.
    while (currentStep_ < maxSteps_ &&
           actives_.size() < effective_n_ &&
           (variant_ == NCGMPVariant::LINE_SEARCH || !inactives_.empty()) &&
           (!early_stop || T_stop == 0 || count_active_dummies_ < T_stop)) {

        // 1. Linear Minimization Oracle (LMO) - Max Correlation
        auto [Cmax, new_vars] = find_tied_max_correlations();
        if (new_vars.empty() || Cmax < 100 * eps_) {
            log_info("The largest correlation is about 0, so the path ends here.");
            break;
        }
        prune_tied_dummies(new_vars, T_stop, early_stop);
        apply_exchangeable_tie_break(new_vars);

        std::size_t j_new = new_vars[0]; // Take the top tied variable

        if (variant_ == NCGMPVariant::LINE_SEARCH) {
            // Variant 0: Line Search (Standard MP)
            // -------------------------------------------------------------------
            // x_{t+1} = x_t + gamma * z_t
            double gamma = correlations_(
                static_cast<Eigen::Index>(j_new)) / get_column(j_new).squaredNorm();

            currentStep_++;

            // Advance the single touched coefficient and record the step
            running_beta_ref(j_new) += gamma;
            record_beta_step();

            r_ -= gamma * get_column(j_new);

            if (std::find(actives_.begin(), actives_.end(), j_new) ==
                actives_.end()) {
                actives_.push_back(j_new);
                // Keep the actives/inactives partition invariant intact for
                // the public getters (re-selection scans all non-dropped
                // columns via the variant-aware overrides below)
                std::erase(inactives_, j_new);
                if (j_new >= dummy_start_idx_) { count_active_dummies_++; }
            }
            actions_.push_back({action_add(j_new)});

            update_inactive_set();

        } else {
            // Variant 1: Fully Corrective (Orthogonal Matching Pursuit)
            // -------------------------------------------------------------------
            Eigen::MatrixXd newR = update_R(get_column(j_new), eps_);

            if (last_updateR_rank_ == static_cast<int>(actives_.size())) {
                dropped_indices_.push_back(j_new);
                pending_drop_actions.push_back(action_drop(j_new));
                any_dropped_ = true;
                log_warning(concat_msg("variable ", j_new,
                                       " (0-based) is collinear with the active set and was dropped."));
                update_inactive_set();
                continue; // Skip residual update, try next iteration
            } else {
                R_ = std::move(newR);
                actives_.push_back(j_new);
                pending_drop_actions.push_back(action_add(j_new));
                actions_.push_back(std::move(pending_drop_actions));
                pending_drop_actions.clear();
                std::erase(inactives_, j_new);
                if (j_new >= dummy_start_idx_) { count_active_dummies_++; }
            }
            currentStep_++;
            update_beta_path_and_residuals();
            update_inactive_set();
        }

        // Diagnostics
        double rss = r_.dot(r_);
        RSS_.push_back(rss);
        R2_.push_back(1.0 - rss / RSS_[0]);
        update_dummy_tracking();
        DoF_.push_back(actives_.size() + intercept_dof());

        update_correlations();
    }
}

// ==================================================================================
// Math Helpers
// ==================================================================================

void TSolverNCGMP::update_correlations() {
    if (variant_ == NCGMPVariant::LINE_SEARCH) {
        // MP re-selection: refresh ALL non-dropped variables (actives included)
        refresh_all_correlations();
    } else {
        // Fully Corrective (OMP): inactive variables only
        refresh_inactive_correlations();
    }
}


std::pair<double, std::vector<std::size_t>>
TSolverNCGMP::find_tied_max_correlations() const {
    // Line Search (MP) allows re-selection: scan all non-dropped variables.
    // Fully Corrective (OMP) uses the base inactive-only scan.
    return (variant_ == NCGMPVariant::LINE_SEARCH)
               ? find_tied_max_correlations_all_non_dropped()
               : TSolverBase::find_tied_max_correlations();
}

void TSolverNCGMP::update_beta_path_and_residuals() {
    std::size_t k = actives_.size();
    Eigen::VectorXd b(k);
    for (std::size_t i = 0; i < k; ++i) {
        b(static_cast<Eigen::Index>(i)) = get_column(actives_[i]).dot(y_);
    }

    Eigen::VectorXd u = backsolve_T(R_, b);
    Eigen::VectorXd beta_A = backsolve(R_, u);

    // Full OLS refit: the step's support IS the active set.
    set_running_beta(actives_, beta_A);
    record_beta_step();

    r_ = y_;
    for (std::size_t i = 0; i < k; ++i) {
        r_ -= get_column(actives_[i]) * beta_A(static_cast<Eigen::Index>(i));
    }
}

// ==================================================================================
// Serialization
// ==================================================================================

void TSolverNCGMP::save(const std::string& filename) const { save_impl(*this, filename); }

TSolverNCGMP TSolverNCGMP::load(const std::string& filename,
                                  Eigen::Map<Eigen::MatrixXd>& X,
                                  Eigen::Map<Eigen::MatrixXd>& D) {
    return load_impl<TSolverNCGMP>(filename, X, D);
}

// ==================================================================================
} /* End of namespace trex::tsolvers::ad::linear_model::omp_based */
// ==================================================================================
