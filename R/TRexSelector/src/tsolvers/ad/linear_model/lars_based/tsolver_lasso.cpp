// ============================================================================
// tsolver_lasso.cpp
// ============================================================================
/**
 * @file tsolver_lasso.cpp
 *
 * @brief Implementation of the Terminating LASSO (T-LASSO) solver class,
 * extending T-LARS solver.
 *
 */
// ============================================================================

// std includes
#include <algorithm>
#include <fstream>
#include <stdexcept>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_lasso.hpp>


// ============================================================================

// Embedded into namespace trex::tsolvers::ad::linear_model::lars_based
namespace trex::tsolvers::ad::linear_model::lars_based {

// ============================================================================
// Core execute_step()
// ============================================================================

void TSolverLASSO::execute_step(std::size_t T_stop, bool early_stop) {
    validate_connected();

    // Set openMP dominance for the entire algorithm
    EigenThreadBudgetGuard eigen_thread_budget_guard(n_threads_);

    while (currentStep_ < maxSteps_ &&
           !inactives_.empty() &&
           actives_.size() < effective_n_ &&
           (!early_stop || T_stop == 0 || count_active_dummies_ < T_stop)) {

        // ========================================================
        // STEP 0: Drop-recovery step (R-lars drop-breakpoint
        // semantics). The previous step ended in a
        // LASSO drop, so NO variable joins here: the path moves along
        // the REDUCED active set until an inactive genuinely catches
        // up. Without this step the just-dropped variable — whose
        // correlation is still exactly at the equicorrelation level —
        // is re-added immediately and its coefficient rides a
        // non-lasso branch (sign(beta) != sign(c) for many steps; the
        // instant zero crossing z = 0 is filtered by z > eps). CRAN
        // tlars records the drop as its own step and moves without an
        // addition; this branch restores that path column-for-column
        // (the drop action itself stays attached to the truncating
        // step, so the FLATTENED action stream matches CRAN's).
        // ========================================================
        if (drop_recovery_pending_ && !actives_.empty()) {
            drop_recovery_pending_ = false;

            // Correlation level of the reduced active set (all members
            // share it up to fp noise; the max is the robust choice).
            double Cmax_active = 0.0;
            for (std::size_t a_idx : actives_) {
                Cmax_active = std::max(
                    Cmax_active, std::abs(get_column(a_idx).dot(r_)));
            }
            if (Cmax_active < 100 * eps_) {
                log_info("The correlation of the active set is about 0 after a drop, so the path ends here.");
                break;
            }

            currentStep_++;
            lambda_.push_back(Cmax_active);
            // The recovery step emits no ADD action; a cascading drop
            // below appends its negative action to this list.
            actions_.emplace_back();

            // Exclude the just-dropped variables from candidacy for THIS
            // step (see last_dropped_vars_); re-added with an exact
            // correlation refresh after the move.
            std::vector<std::size_t> excluded;
            for (std::size_t v : last_dropped_vars_) {
                auto it = std::find(inactives_.begin(), inactives_.end(), v);
                if (it != inactives_.end()) {
                    excluded.push_back(v);
                    inactives_.erase(it);
                }
            }

            Eigen::VectorXd sign_vec = sign_vector();
            Eigen::VectorXd w_A = equiangular_direction(sign_vec);
            Eigen::VectorXd u = equiangular_vector(w_A);

            auto [gamma_entry, a] = compute_step_size(Cmax_active, u);

            // The excluded variables cannot be ADDED this step, but they
            // still BOUND it (genuine mid-step catch-up on near-tie data)
            std::vector<std::pair<double, double>> excluded_ac;
            for (std::size_t v : excluded) {
                excluded_ac.emplace_back(
                    get_column(v).dot(u),
                    correlations_(static_cast<Eigen::Index>(v)));
            }
            gamma_entry = cap_gamma_by_excluded(gamma_entry, Cmax_active,
                                             excluded_ac);
            std::vector<bool> drops(actives_.size(), false);
            double gamma = compute_gamma_sign_change(gamma_entry, drops, w_A);

            update_beta_path(w_A, gamma);
            r_ -= gamma * u;
            update_correlations(gamma, a);

            // Re-admit the excluded variables with EXACT correlations
            for (std::size_t v : excluded) {
                inactives_.push_back(v);
                refresh_dropped_correlation(v);
            }

            const std::size_t removals_before = num_removals_;
            process_lasso_drops(drops);
            record_beta_step();
            drop_recovery_pending_ = (num_removals_ > removals_before);

            double rss_rec = r_.dot(r_);
            RSS_.push_back(rss_rec);
            R2_.push_back(1.0 - rss_rec / RSS_[0]);
            update_dummy_tracking();
            DoF_.push_back(actives_.size() + intercept_dof());
            update_inactive_set();
            continue;
        }
        drop_recovery_pending_ = false;  // actives emptied: fall through

        // ========================================================
        // STEP 1: Find maximum correlation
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
        // STEP 4: Equi-angular computation
        // ========================================================
        Eigen::VectorXd sign_vec = sign_vector();
        Eigen::VectorXd w_A = equiangular_direction(sign_vec);
        Eigen::VectorXd u = equiangular_vector(w_A);

        // ========================================================
        // STEP 5: Compute LARS step size and projection
        // ========================================================
        auto [gamma_entry, a] = compute_step_size(Cmax, u);

        // ========================================================
        // STEP 6: T-LASSO modification - check for sign changes
        // ========================================================
        std::vector<bool> drops(actives_.size(), false);
        double gamma = compute_gamma_sign_change(gamma_entry, drops, w_A);

        // ========================================================
        // STEP 7: Update beta coefficients and residuals
        // ========================================================
        update_beta_path(w_A, gamma);
        r_ -= gamma * u;

        // ========================================================
        // STEP 8: Update correlations
        // ========================================================
        update_correlations(gamma, a);

        // ========================================================
        // STEP 9: T-LASSO drops and update inactives internally
        // ========================================================
        const std::size_t removals_before = num_removals_;
        process_lasso_drops(drops);
        // Record after the drops so this step's snapshot has the dropped
        // coefficients at exactly zero (absent from the support).
        record_beta_step();
        // A drop ends the breakpoint: the NEXT iteration is a recovery
        // step along the reduced active set (no addition; see STEP 0).
        drop_recovery_pending_ = (num_removals_ > removals_before);

        // ========================================================
        // STEP 10: Update diagnostics and tracking
        // ========================================================
        double rss = r_.dot(r_);
        RSS_.push_back(rss);
        R2_.push_back(1.0 - rss / RSS_[0]);

        update_dummy_tracking();
        DoF_.push_back(actives_.size() + intercept_dof());

        // ========================================================
        // STEP 11: Update inactive set for next iteration (collinerity)
        // ========================================================
        update_inactive_set();
    }
}


// ============================================================================
// Helper Implementations
// ============================================================================






// ============================================================================
// Serialization
// ============================================================================

void TSolverLASSO::save(const std::string& filename) const { save_impl(*this, filename); }


TSolverLASSO TSolverLASSO::load(const std::string& filename,
                                Eigen::Map<Eigen::MatrixXd>& X,
                                Eigen::Map<Eigen::MatrixXd>& D) {
    return load_impl<TSolverLASSO>(filename, X, D);
}

// ============================================================================
}  // namespace trex::tsolvers::ad::linear_model::lars_based

// ============================================================================
// Cereal polymorphic registration
// ============================================================================
// Registered in this source and not in the header: every source that includes
// the header would otherwise compile the serialization code again. The
// bindings cover the archives included above, binary and portable binary.
// The base relation is registered automatically via cereal::base_class in
// serialize().
CEREAL_REGISTER_DYNAMIC_INIT(trex_tlasso_solver)
// The name is the key of this class in saved files and stays as it was written.
CEREAL_REGISTER_TYPE_WITH_NAME(trex::tsolvers::ad::linear_model::lars_based::TSolverLASSO,
                               "trex::tsolvers::ad::linear_model::lars_based::TLASSO_Solver")
