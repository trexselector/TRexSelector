// ============================================================================
// tsolver_ienet.cpp
// ============================================================================
/**
 * @file tsolver_ienet.cpp
 *
 * @brief Implementation of the Terminating Informed Elastic Net (T-IENET)
 * solver via the native pathwise LARS-IEN algorithm.
 */
// ============================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <stdexcept>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_ienet.hpp>
#include <tsolvers/ad/solver_utils/memory_bytes.hpp>

// utils includes
#include <utils/fp_classify/fp_classify.hpp>

// ============================================================================

// Embedded into namespace trex::tsolvers::ad::linear_model::lars_based
namespace trex::tsolvers::ad::linear_model::lars_based {

namespace fpc = trex::utils::fp_classify;

// ============================================================================
// Constructors
// ============================================================================

TSolverIENET::TSolverIENET(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::MatrixXd>& D,
    Eigen::Map<Eigen::VectorXd>& y,
    const Eigen::VectorXi& groups,
    const TSolverOptions& options
)
    : TSolverLARS(X, D, y, options, SolverTypeLarsBased::TIENET),
      lambda2_(options.lambda2),
      groups_(groups) {

    if (!(lambda2_ >= 0.0)) {
        throw std::invalid_argument(
            "TIENET: lambda2 must be >= 0. Got: " + ::trex::utils::text::number(lambda2_));
    }

    const std::size_t p = p_original_;
    const std::size_t L = num_dummies_;

    // ---- Validate the group structure (mirrors TSolverIENETAug) ----------
    if (static_cast<std::size_t>(groups_.size()) != p) {
        throw std::invalid_argument(
            "TIENET: groups must have one entry per predictor. Got: " +
            std::to_string(groups_.size()) + " entries and p = " + std::to_string(p));
    }
    Eigen::Index max_id = -1;
    for (Eigen::Index j = 0; j < groups_.size(); ++j) {
        if (groups_(j) < 0) {
            throw std::invalid_argument(
                "TIENET: the group ids must run from 0 to M - 1 without gaps. Got: id = " + std::to_string(groups_(j)));
        }
        if (groups_(j) > max_id) { max_id = groups_(j); }
    }
    M_ = static_cast<std::size_t>(max_id + 1);
    {
        std::vector<bool> seen(M_, false);
        for (Eigen::Index j = 0; j < groups_.size(); ++j) {
            seen[static_cast<std::size_t>(groups_(j))] = true;
        }
        for (std::size_t m = 0; m < M_; ++m) {
            if (!seen[m]) {
                throw std::invalid_argument(
                    "TIENET: the group ids must run from 0 to M - 1 without gaps. The id " +
                    std::to_string(m) + " is missing.");
            }
        }
    }
    if (lambda2_ > 0.0 && L > 0 && L % p != 0) {
        throw std::invalid_argument(
            "TIENET: the number of dummies must be a multiple of p, one group-aligned dummy layer "
            "per p columns. Got: L = " + std::to_string(L) + ", p = " + std::to_string(p));
    }

    // ---- Unified group mapping (dummy layers share their variable's group) -
    group_of_unified_.assign(p + L, -1);
    for (std::size_t j = 0; j < p; ++j) {
        group_of_unified_[j] = groups_(static_cast<Eigen::Index>(j));
    }
    for (std::size_t t = 0; t < L; ++t) {
        group_of_unified_[p + t] = groups_(static_cast<Eigen::Index>(t % p));
    }

    // ---- Group sizes p_m (REAL sizes) and derived constants ----------------
    group_size_ = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(M_));
    for (std::size_t j = 0; j < p; ++j) {
        group_size_(groups_(static_cast<Eigen::Index>(j))) += 1.0;
    }
    l2_over_pm_ = lambda2_ * group_size_.cwiseInverse();
    group_sums_ = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(M_));
    group_dir_sums_ = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(M_));

    // ---- State limits: rank(X^T X + lambda2 W) <= effective_n + M ----------
    std::size_t pcols_available = p + L - dropped_indices_.size();
    if (lambda2_ > 0.0) {
        max_actives_ = std::min(pcols_available, effective_n_ + M_);
    } else {
        max_actives_ = std::min(pcols_available, effective_n_);
    }
    maxSteps_ = 8 * max_actives_;

    // The TLARS base constructor already computed correlations_ = X^T y over
    // all inactive columns; at initialization sigma = 0, so the modified
    // correlations coincide with the plain ones — no rescaling needed.
}


// ============================================================================
// Core execute_step()
// ============================================================================

void TSolverIENET::execute_step(std::size_t T_stop, bool early_stop) {
    validate_connected();

    // Set openMP dominance for the entire algorithm
    EigenThreadBudgetGuard eigen_thread_budget_guard(n_threads_);

    while (currentStep_ < maxSteps_ &&
           !inactives_.empty() &&
           actives_.size() < max_actives_ &&
           (!early_stop || T_stop == 0 || count_active_dummies_ < T_stop)) {

        // ========================================================
        // STEP 0: Drop-recovery step (R-lars drop-breakpoint
        // semantics; see TSolverLASSO::execute_step).
        // The previous step ended in a drop, so NO variable joins:
        // the path moves along the REDUCED active set with the
        // IEN-modified correlation level until an inactive genuinely
        // catches up.
        // ========================================================
        if (drop_recovery_pending_ && !actives_.empty()) {
            drop_recovery_pending_ = false;

            // IEN-modified correlation level of the reduced active set
            double Cmax_active = 0.0;
            for (std::size_t a_idx : actives_) {
                const int g_a = group_of_unified_[a_idx];
                const double c_a = get_column(a_idx).dot(r_) -
                                   l2_over_pm_(g_a) * group_sums_(g_a);
                Cmax_active = std::max(Cmax_active, std::abs(c_a));
            }
            if (Cmax_active < 100 * eps_) {
                log_info("The correlation of the active set is about 0 after a drop, so the path ends here.");
                break;
            }

            currentStep_++;
            lambda_.push_back(Cmax_active);
            actions_.emplace_back();  // no ADD; cascading drops append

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
            compute_group_dir_sums(w_A);

            auto [gamma_entry, a] = compute_step_size_ienet(Cmax_active, u);

            // The excluded variables cannot be ADDED this step, but they
            // still BOUND it (genuine mid-step catch-up on near-tie data)
            std::vector<std::pair<double, double>> excluded_ac;
            for (std::size_t v : excluded) {
                const int g_v = group_of_unified_[v];
                excluded_ac.emplace_back(
                    get_column(v).dot(u) +
                        l2_over_pm_(g_v) * group_dir_sums_(g_v),
                    correlations_(static_cast<Eigen::Index>(v)));
            }
            gamma_entry = cap_gamma_by_excluded(gamma_entry, Cmax_active,
                                             excluded_ac);

            std::vector<bool> drops(actives_.size(), false);
            double gamma = compute_gamma_sign_change(gamma_entry, drops, w_A);

            update_beta_path(w_A, gamma);
            r_ -= gamma * u;
            group_sums_ += gamma * group_dir_sums_;

            update_correlations_ienet(gamma, a);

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
        // STEP 1: Find maximum modified correlation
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
        // STEP 3: Active set update (IEN Cholesky with group coupling)
        // ========================================================
        actions_.emplace_back(update_active_set_ienet(new_vars));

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
        // STEP 4: Equi-angular computation (observation space) and
        //         group direction sums tau
        // ========================================================
        Eigen::VectorXd sign_vec = sign_vector();
        Eigen::VectorXd w_A = equiangular_direction(sign_vec);
        Eigen::VectorXd u = equiangular_vector(w_A);
        compute_group_dir_sums(w_A);

        // ========================================================
        // STEP 5: Compute IEN step size and projection
        // ========================================================
        auto [gamma_entry, a] = compute_step_size_ienet(Cmax, u);

        // ========================================================
        // STEP 6: T-LASSO modification - check for sign changes
        // ========================================================
        std::vector<bool> drops(actives_.size(), false);
        double gamma = compute_gamma_sign_change(gamma_entry, drops, w_A);

        // ========================================================
        // STEP 7: Update beta coefficients, residuals, group sums
        // ========================================================
        update_beta_path(w_A, gamma);
        r_ -= gamma * u;
        group_sums_ += gamma * group_dir_sums_;   // sigma_m drift along step

        // ========================================================
        // STEP 8: Update modified correlations
        // ========================================================
        update_correlations_ienet(gamma, a);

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
        // STEP 11: Update inactive set for next iteration (collinearity)
        // ========================================================
        update_inactive_set();
    }
}


// ============================================================================
// IEN-specific path machinery
// ============================================================================

std::vector<int> TSolverIENET::update_active_set_ienet(
    const std::vector<std::size_t>& new_vars) {

    std::vector<int> actions_this_step;
    any_dropped_ = false;

    for (auto j_new : new_vars) {
        // update_R_ienet never mutates R_, so only the rank needs restoring on
        // rejection (mirror of TSolverLARS::update_active_set).
        int rankR_backup = last_updateR_rank_;
        std::size_t active_size_backup = actives_.size();

        Eigen::MatrixXd newR = update_R_ienet(j_new, eps_);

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
            Sign_.push_back((correlations_(static_cast<Eigen::Index>(j_new)) >= 0) ?
                                1 : -1);
            num_additions_++;
            std::erase(inactives_, j_new);

            // Counted while active or frozen nonzero (see TSolverLARS::update_active_set)
            if (j_new >= dummy_start_idx_ && running_beta(j_new) == 0.0) count_active_dummies_++;
        }
    }
    return actions_this_step;
}


Eigen::MatrixXd TSolverIENET::update_R_ienet(std::size_t j_new, double eps) {
    std::size_t m = actives_.size();
    const int g_new = group_of_unified_[j_new];
    const double coupling = l2_over_pm_(g_new);

    Eigen::Ref<const Eigen::VectorXd> xnew = get_column(j_new);
    // IEN diagonal entry: x_j^T x_j + lambda2 / p_m.
    double xtx = xnew.dot(xnew) + coupling;

    if (R_.size() == 0 || m == 0) {
        Eigen::MatrixXd newR(1, 1);
        newR(0, 0) = std::sqrt(xtx);
        last_updateR_rank_ = 1;
        return newR;
    }

    // Cross-products with the within-group coupling on same-group actives.
    Eigen::VectorXd cross_prod(m);
    for (std::size_t k = 0; k < m; ++k) {
        double v = xnew.dot(get_column(actives_[k]));
        if (group_of_unified_[actives_[k]] == g_new) { v += coupling; }
        cross_prod(static_cast<Eigen::Index>(k)) = v;
    }

    Eigen::VectorXd r = backsolve_T(R_, cross_prod);
    double rpp_sq = xtx - r.dot(r);
    double rpp{};
    int new_rank = static_cast<int>(R_.rows());

    if (rpp_sq < eps * xtx) {
        rpp = eps;
    } else {
        rpp = std::sqrt(rpp_sq);
        ++new_rank;
    }

    Eigen::MatrixXd newR = Eigen::MatrixXd::Zero(R_.rows() + 1, R_.cols() + 1);
    if (R_.rows() > 0 && R_.cols() > 0) {
        newR.topLeftCorner(R_.rows(), R_.cols()) = R_;
    }
    if (r.size() > 0) {
        newR.block(0, R_.cols(), R_.rows(), 1) = r;
    }
    newR(R_.rows(), R_.cols()) = rpp;

    last_updateR_rank_ = new_rank;
    return newR;
}


void TSolverIENET::compute_group_dir_sums(
    const Eigen::Ref<const Eigen::VectorXd>& w_A) {

    group_dir_sums_.setZero();
    for (std::size_t k = 0; k < actives_.size(); ++k) {
        group_dir_sums_(group_of_unified_[actives_[k]]) +=
            w_A(static_cast<Eigen::Index>(k));
    }
}


std::pair<double, Eigen::VectorXd> TSolverIENET::compute_step_size_ienet(
    double Cmax,
    const Eigen::Ref<const Eigen::VectorXd>& u) const {

    std::size_t num_inactives = inactives_.size();
    Eigen::VectorXd a(num_inactives);
    double gamma = std::numeric_limits<double>::max();

    // Active set saturated at the rank bound: joining is disabled, but the
    // path still owes the terminal LS segment -- a zero crossing can
    // truncate it and re-open the bound (R lars: gamhat <- Cmax / A at
    // saturation). The joining rates are still needed for the incremental
    // correlation update, so only the entry roots are skipped.
    const bool saturated = actives_.size() >= max_actives_;

    [[maybe_unused]] const int nt = threads_for(static_cast<double>(X_->rows()) *
                              static_cast<double>(num_inactives));
    #pragma omp parallel num_threads(nt) if (nt > 1)
    {
        double local_gamma = std::numeric_limits<double>::max();

        #pragma omp for schedule(static) nowait
        for (std::size_t i = 0; i < num_inactives; ++i) {
            std::size_t j = inactives_[i];
            const int g_j = group_of_unified_[j];

            // IEN joining rate: a_j = x_j^T u + (lambda2/p_m) tau_m.
            // The group-coupling term is the drift of sigma_m along the step
            // (the penalty-row component of the augmented-system inner
            // product); it vanishes when G_m has no active members
            // (tau_m = 0).
            double a_j = get_column(j).dot(u) +
                         l2_over_pm_(g_j) * group_dir_sums_(g_j);
            a(static_cast<Eigen::Index>(i)) = a_j;
            if (saturated) { continue; }
            double c_j = correlations_(static_cast<Eigen::Index>(j));

            double g1 = (Cmax - c_j) / (A_A_ - a_j);
            double g2 = (Cmax + c_j) / (A_A_ + a_j);

            if (g1 > eps_ && fpc::isfinite(g1) && g1 < local_gamma) {
                local_gamma = g1;
            }
            if (g2 > eps_ && fpc::isfinite(g2) && g2 < local_gamma) {
                local_gamma = g2;
            }
        }

        #pragma omp critical
        {
            if (local_gamma < gamma) { gamma = local_gamma; }
        }
    }

    if (saturated) {
        log_info("Active set at rank bound; joining disabled, "
                "terminal LS step.");
        return {Cmax / A_A_, a};
    }

    if (gamma == std::numeric_limits<double>::max()) {
        if (num_inactives == 0) {
            log_info("Inactive set empty; taking terminal LS step.");
        } else {
            log_warning("no valid step length among " + std::to_string(num_inactives)
                       + " inactive candidates, so the fallback step is used.");
        }
        return {Cmax / A_A_, a};
    }

    // No step goes beyond the full least-squares step: at Cmax / A_A every correlation reaches
    // zero and the path ends (the cap of R lars).
    return {std::min(gamma, Cmax / A_A_), a};
}


void TSolverIENET::update_correlations_ienet(
    double gamma,
    const Eigen::Ref<const Eigen::VectorXd>& a) {

    std::size_t num_inactives = inactives_.size();

    if ((currentStep_ % kahan_refresh_interval_) == 0) {
        // Full refresh: recompute the group sums from the running sparse
        // coefficients first (removes incremental fp drift in sigma), then
        // the modified correlations c_j = x_j^T r - (lambda2/p_m) sigma_m.
        group_sums_.setZero();
        for (std::size_t s = 0; s < beta_idx_.size(); ++s) {
            group_sums_(group_of_unified_[beta_idx_[s]]) += beta_val_[s];
        }

        [[maybe_unused]] const int nt = threads_for(static_cast<double>(X_->rows()) *
                                  static_cast<double>(num_inactives));
        #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
        for (std::size_t i = 0; i < num_inactives; ++i) {
            std::size_t j = inactives_[i];
            const int g_j = group_of_unified_[j];
            Eigen::Index ji = static_cast<Eigen::Index>(j);
            correlations_(ji) = get_column(j).dot(r_) -
                                l2_over_pm_(g_j) * group_sums_(g_j);
            correlation_compensation_(ji) = 0.0;
        }
    } else {
        // O(m) update: serial, a fork-join costs more than the loop
        for (std::size_t i = 0; i < num_inactives; ++i) {
            Eigen::Index j = static_cast<Eigen::Index>(inactives_[i]);
            double update = -gamma * a(static_cast<Eigen::Index>(i)) -
                             correlation_compensation_(j);
            double temp = correlations_(j) + update;
            correlation_compensation_(j) = (temp - correlations_(j)) - update;
            correlations_(j) = temp;
        }
    }
}


void TSolverIENET::refresh_dropped_correlation(std::size_t dropped_var) {
    const int g_j = group_of_unified_[dropped_var];
    Eigen::Index j = static_cast<Eigen::Index>(dropped_var);
    correlations_(j) = get_column(dropped_var).dot(r_) -
                       l2_over_pm_(g_j) * group_sums_(g_j);
    correlation_compensation_(j) = 0.0;
}


// ============================================================================
// Memory report
// ============================================================================

std::size_t TSolverIENET::get_memory_bytes() const noexcept {
    using solver_utils::memory_bytes::bytes_of;
    return TSolverLARS::get_memory_bytes() + bytes_of(groups_) + bytes_of(group_of_unified_) +
           bytes_of(group_size_) + bytes_of(l2_over_pm_) + bytes_of(group_sums_) +
           bytes_of(group_dir_sums_);
}


// ============================================================================
// Serialization
// ============================================================================

void TSolverIENET::save(const std::string& filename) const { save_impl(*this, filename); }


TSolverIENET TSolverIENET::load(const std::string& filename,
                                  Eigen::Map<Eigen::MatrixXd>& X,
                                  Eigen::Map<Eigen::MatrixXd>& D) {
    return load_impl<TSolverIENET>(filename, X, D);
}

// ============================================================================
} // End of namespace trex::tsolvers::ad::linear_model::lars_based

// ============================================================================
// Cereal polymorphic registration
// ============================================================================
// Registered in this source and not in the header: every source that includes
// the header would otherwise compile the serialization code again. The
// bindings cover the archives included above, binary and portable binary.
CEREAL_REGISTER_DYNAMIC_INIT(trex_tienet_solver)
// The name is the key of this class in saved files and stays as it was written.
CEREAL_REGISTER_TYPE_WITH_NAME(trex::tsolvers::ad::linear_model::lars_based::TSolverIENET,
                               "trex::tsolvers::ad::linear_model::lars_based::TIENET_Solver")
