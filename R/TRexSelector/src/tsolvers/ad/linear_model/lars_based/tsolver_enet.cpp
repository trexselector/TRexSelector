// ============================================================================
// tsolver_enet.cpp
// ============================================================================
/**
 * @file tsolver_enet.cpp
 * @brief Implementation of T-ElasticNet solver via T-LARS-EN algorithm with
 * L2-modified Cholesky updates and dummy variables.
 */
 // ============================================================================

// std includes
#include <algorithm>
#include <fstream>
#include <stdexcept>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet.hpp>

// utils includes
#include <utils/fp_classify/fp_classify.hpp>

// ============================================================================

// Embedded into namespace trex::tsolvers::ad::linear_model::lars_based
namespace trex::tsolvers::ad::linear_model::lars_based {

namespace fpc = trex::utils::fp_classify;

// ============================================================================
// Constructors
// ============================================================================

TSolverENET::TSolverENET(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::MatrixXd>& D,
    Eigen::Map<Eigen::VectorXd>& y,
    const TSolverOptions& options
)
    : TSolverLARS(X, D, y, options, SolverTypeLarsBased::TENET),
      lambda2_(validate_lambda2(options.lambda2)),
      d1_(std::sqrt(options.lambda2)),
      d2_(1.0 / std::sqrt(1.0 + options.lambda2)),
      l1norm_(0.0) {

    std::size_t p_total = p_original_ + num_dummies_;

    // EN-specific: Ridge allows full-rank active set (Zou & Hastie 2005)
    // if (lambda2 > 0) maxvars = p
    // if (lambda2 == 0) maxvars = min(p, n-1)
    std::size_t pcols_available = p_total - dropped_indices_.size();
    if (lambda2_ > 0.0) {
        max_actives_ = pcols_available;
    } else {
        max_actives_ = std::min(pcols_available, effective_n_);
    }

    // Max steps setup (8 times is the Hastie rule to support variable cycling in Lasso variants)
    maxSteps_ = 8 * max_actives_;

    // EN-specific: Initialize augmented residuals r = [y; 0_p]
    r_.resize(static_cast<Eigen::Index>(y_.size() + p_total));
    r_.head(y_.size()) = y_;
    r_.tail(p_total).setZero();

    // The TLARS base constructor already computed correlations_ = X^T y over
    // all inactive columns; at initialization the EN formula only rescales
    // them by d2 (r_obs = y, penalty residual = 0), so no second O(np) pass
    // is needed.
    correlations_ *= d2_;
}

double TSolverENET::validate_lambda2(double x) {
    if (x < 0.0) {
        throw std::invalid_argument("Ridge penalty lambda2 must be non-negative");
    }
    return x;
}


// ============================================================================
// Core execute_step()
// ============================================================================

void TSolverENET::execute_step(std::size_t T_stop, bool early_stop) {
    validate_connected();
    EigenThreadBudgetGuard eigen_thread_budget_guard(n_threads_);

    while (
        currentStep_ < maxSteps_ &&
        !inactives_.empty() &&
        actives_.size() < max_actives_ &&
        (!early_stop || T_stop == 0 || count_active_dummies_ < T_stop)
    ) {

        // ========================================================
        // STEP 0: Drop-recovery step (R-lars drop-breakpoint
        // semantics; see TSolverLASSO::execute_step).
        // The previous step ended in a drop, so NO variable joins:
        // the path moves along the REDUCED active set with the
        // EN-modified correlation level until an inactive genuinely
        // catches up.
        // ========================================================
        if (drop_recovery_pending_ && !actives_.empty()) {
            drop_recovery_pending_ = false;

            // EN-modified correlation level of the reduced active set
            const Eigen::Index n_obs = static_cast<Eigen::Index>(y_.size());
            double Cmax_active = 0.0;
            for (std::size_t a_idx : actives_) {
                const double corr_obs =
                    get_column(a_idx).dot(r_.head(n_obs));
                const double corr_pen =
                    d1_ * r_(n_obs + static_cast<Eigen::Index>(a_idx));
                Cmax_active = std::max(
                    Cmax_active, std::abs((corr_obs + corr_pen) * d2_));
            }
            if (Cmax_active < 100 * eps_) {
                log_info("Active |corr| approx 0 after drop; exiting.");
                break;
            }

            currentStep_++;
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
            Eigen::VectorXd u1 = equiangular_vector_u1(w_A);
            Eigen::VectorXd u2 = equiangular_vector_u2(w_A);

            double gamma_entry = compute_step_size_enet(Cmax_active, u1, u2);

            // The excluded variables cannot be ADDED this step, but they
            // still BOUND it (genuine mid-step catch-up on near-tie data)
            std::vector<std::pair<double, double>> excluded_ac;
            for (std::size_t v : excluded) {
                const Eigen::Index vi = static_cast<Eigen::Index>(v);
                excluded_ac.emplace_back(
                    d2_ * (get_column(v).dot(u1) + d1_ * u2(vi)),
                    correlations_(vi));
            }
            gamma_entry = cap_gamma_by_excluded(gamma_entry, Cmax_active,
                                             excluded_ac);

            std::vector<bool> drops(actives_.size(), false);
            double gamma = compute_gamma_sign_change(gamma_entry, drops, w_A);

            update_beta_path(w_A, gamma);
            r_.head(u1.size()) -= gamma * u1;
            r_.tail(u2.size()) -= gamma * u2;

            double next_lambda = lambda_.back() - std::abs(gamma * A_A_);
            lambda_.push_back(std::max(0.0, next_lambda));

            double rss_rec = r_.head(y_.size()).dot(r_.head(y_.size()));
            RSS_.push_back(rss_rec);
            R2_.push_back(1.0 - rss_rec / RSS_[0]);

            l1norm_ = 0.0;
            for (std::size_t j : actives_) {
                l1norm_ += std::abs(running_beta(j));
            }
            l1norm_ /= d2_;

            // Re-admit the excluded variables; the full EN recompute
            // below refreshes their correlations exactly.
            for (std::size_t v : excluded) { inactives_.push_back(v); }

            update_correlations_enet();
            const std::size_t removals_before = num_removals_;
            process_lasso_drops(drops);
            record_beta_step();
            drop_recovery_pending_ = (num_removals_ > removals_before);

            update_dummy_tracking();
            DoF_.push_back(actives_.size() + intercept_dof());
            update_inactive_set();
            continue;
        }
        drop_recovery_pending_ = false;  // actives emptied: fall through

        // ========================================================
        // STEP 1: Extract correlations for inactives
        // ========================================================

        auto [Cmax, new_vars] = find_tied_max_correlations();
        if (new_vars.empty() || Cmax < 100 * eps_) {
            log_info("No variables to add or max correlation approx 0; exiting.");
            break;
        }
        prune_tied_dummies(new_vars, T_stop, early_stop);

        // ========================================================
        // STEP 2: Active set update
        // ========================================================

        // EXACT L1 Tracking: Initialize at Step 0 (Matches R: penalty <- max(abs(Cvec)))
        if (currentStep_ == 0 && lambda_.empty()) {
            lambda_.push_back(Cmax);
        }

        currentStep_++;
        actions_.emplace_back(update_active_set(new_vars));

        if (actives_.empty() || R_.size() == 0) {
            log_warning("Active set or Cholesky is empty; aborting.");
            // Roll back the aborted step (the initial lambda_ entry is kept;
            // rejections remain recorded in dropped_indices_) and rebuild
            // inactives_ so dropped columns cannot be re-selected.
            actions_.pop_back();
            currentStep_--;
            update_inactive_set();
            break;
        }

        // ========================================================
        // STEP 3: Equi-angular computation
        // ========================================================

        Eigen::VectorXd sign_vec = sign_vector();
        Eigen::VectorXd w_A = equiangular_direction(sign_vec);

        // ========================================================
        // STEP 4: Compute equiangular vector u
        // ========================================================

        Eigen::VectorXd u1 = equiangular_vector_u1(w_A);
        Eigen::VectorXd u2 = equiangular_vector_u2(w_A);
        Eigen::VectorXd u(u1.size() + u2.size());
        u << u1, u2;

        // ========================================================
        // STEP 5: update maxvars if collinear variables are
        // discovered. For EN (lambda2 > 0) all non-collinear
        // variables can be active.
        // ========================================================

        if (any_dropped_) {
            std::size_t p_total = p_original_ + num_dummies_;
            max_actives_= (lambda2_ > 0) ?
                            p_total - dropped_indices_.size() :
                            std::min(p_total - dropped_indices_.size(), effective_n_);
        }


        // ========================================================
        // STEP 6: Compute step size gamma for joining times
        // ========================================================

        std::vector<bool> drops(actives_.size(), false);
        double gamma_entry = compute_step_size_enet(Cmax, u1, u2);
        double gamma = compute_gamma_sign_change(gamma_entry, drops, w_A);

        // ========================================================
        // STEP 7: State Updates
        // ========================================================

        // Update beta path
        update_beta_path(w_A, gamma);

        // Update augmented residuals
        r_ -= gamma * u;

        // Update penalty/lambda: penalty[k] = penalty[k-1] - |gamma * A|
        // -> tracks the decreasing L1 constraint as we move along the path
        double next_lambda = lambda_.back() - std::abs(gamma * A_A_);
        lambda_.push_back(std::max(0.0, next_lambda));

        // Update diagnostics
        double rss = r_.head(y_.size()).dot(r_.head(y_.size()));
        RSS_.push_back(rss);
        R2_.push_back(1.0 - rss / RSS_[0]);

        // Compute L1 norm for active coefficients (running sparse state holds
        // this step's values; drops below zero their entries afterwards)
        l1norm_ = 0.0;
        for (std::size_t j : actives_) {
            l1norm_ += std::abs(running_beta(j));
        }
        l1norm_ /= d2_;

        // ========================================================
        // STEP 9: Handle LASSO drops
        // ========================================================
        update_correlations_enet();
        const std::size_t removals_before = num_removals_;
        process_lasso_drops(drops);
        // Record after the drops so this step's snapshot has the dropped
        // coefficients at exactly zero (absent from the support).
        record_beta_step();
        // A drop ends the breakpoint: the NEXT iteration is a recovery
        // step along the reduced active set (no addition; see STEP 0).
        drop_recovery_pending_ = (num_removals_ > removals_before);

        // T-ENET: Record dummy count and DoF after all adds/removes
        update_dummy_tracking();
        DoF_.push_back(actives_.size() + intercept_dof());

        // ========================================================
        // STEP 10: Update inactive set
        // ========================================================
        update_inactive_set();
    }
}


// ============================================================================
// Internal Helper
// ============================================================================



void TSolverENET::update_correlations_enet() {
    // EN-specific correlation formula (Zou & Hastie 2005)
    // Cvec <- (drop(t(residuals[1:n]) %*% x) + d1 * residuals[-(1:n)]) * d2
    // where residuals is augmented (n + p) vector: [y_residuals; coefficient_penalties]

    std::size_t n = X_->rows();
    // First n elements (observation residuals)
    Eigen::VectorXd r_obs = r_.head(n);
    // Last p elements (coefficient penalties)
    Eigen::VectorXd r_coef = r_.tail(r_.size() - n);

    [[maybe_unused]] const int nt = threads_for(static_cast<double>(n) * static_cast<double>(inactives_.size()));
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (std::size_t i = 0; i < inactives_.size(); ++i) {
        std::size_t j = inactives_[i];
        // C_j = (X_j^T * r_obs + d1 * r_coef[j]) * d2
        double corr_obs = get_column(j).dot(r_obs);
        double corr_pen = d1_ * r_coef[static_cast<Eigen::Index>(j)];
        correlations_[static_cast<Eigen::Index>(j)] = (corr_obs + corr_pen) * d2_;
    }
}


Eigen::MatrixXd TSolverENET::update_R(const Eigen::Ref<const Eigen::VectorXd>& xnew, double eps) {

    std::size_t m = actives_.size();

    // Elastic Net Gram matrix with (1 + lambda2) scaling
    double d3 = 1 + lambda2_;
    double xtx = (xnew.dot(xnew) + lambda2_) / d3;
    double norm_xnew = std::sqrt(xtx);

    // First variable case: create a (1,1) matrix (scalar)
    if (R_.size() == 0 || m == 0) {
        Eigen::MatrixXd newR(1, 1);
        newR(0, 0) = norm_xnew;
        last_updateR_rank_ = 1;  // First pivot: rank is 1
        return newR;
    }

    // Compute cross-products: Xtx = Xold^T * xnew with (1 + lambda2) scaling
    Eigen::VectorXd cross_prod(m);
    for (std::size_t k = 0; k < m; ++k) {
        cross_prod[static_cast<Eigen::Index>(k)] = xnew.dot(get_column(actives_[k])) / d3;
    }

    // Solve R^T * r = Xtx for r (r is length m)
    Eigen::VectorXd r = backsolve_T(R_, cross_prod);

    // Compute new diagonal entry
    double rpp_sq = xtx - r.dot(r);
    double rpp{};
    int new_rank = static_cast<int>(R_.rows());  // Current rank backup

    if (rpp_sq < eps * xtx) {
        // xnew is numerically in span(X_A)
        rpp = eps;  // Defensive: eps to avoid nan, no rank increment!
        // new_rank remains unchanged
    } else {
        rpp = std::sqrt(rpp_sq);
        ++new_rank;               // True rank increases
    }

    // Build new augmented Cholesky matrix (m+1 by m+1)
    Eigen::MatrixXd newR(m + 1, m + 1);
    newR.setZero();
    if (m > 0) {
        newR.topLeftCorner(m, m) = R_;
        newR.block(0, static_cast<Eigen::Index>(m),
                   m, 1) = r;
    }
    newR(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(m)) = rpp;

    // Update global state variable for rank
    last_updateR_rank_ = new_rank;

    return newR;
}


Eigen::VectorXd TSolverENET::equiangular_vector_u1(
    const Eigen::Ref<const Eigen::VectorXd>& w_A
) const {

    Eigen::VectorXd u1 = Eigen::VectorXd::Zero(X_->rows());
    for (std::size_t k = 0; k < actives_.size(); ++k) {
        u1 += w_A[static_cast<Eigen::Index>(k)] * get_column(actives_[k]) * d2_;
    }
    return u1;
}


Eigen::VectorXd TSolverENET::equiangular_vector_u2(
    const Eigen::Ref<const Eigen::VectorXd>& w_A
) const {

    double factor = d1_ * d2_;
    std::size_t p_total = p_original_ + num_dummies_;
    Eigen::VectorXd u2 = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(p_total));
    for (std::size_t k = 0; k < actives_.size(); ++k) {
        u2[static_cast<Eigen::Index>(actives_[k])] += w_A[static_cast<Eigen::Index>(k)] * factor;
    }
    return u2;
}


double TSolverENET::compute_step_size_enet(double Cmax,
                                       const Eigen::Ref<const Eigen::VectorXd>& u1,
                                       const Eigen::Ref<const Eigen::VectorXd>& u2) const {

    // Case 1: Active set saturated: take full step
    if (actives_.size() >= max_actives_) { return Cmax / A_A_; }

    // Case 2: Compute joining times for inactives
    double gamma_min = Cmax / A_A_;

    for (std::size_t j :inactives_) {

        // Compute rate of correlation change for variable j
        // a_j = d2 * (u1^T X_j + d1 * u2_j)
        double a_j = d2_ * (get_column(j).dot(u1) + d1_ * u2[static_cast<Eigen::Index>(j)]);
        double C_j = correlations_[static_cast<Eigen::Index>(j)];

        // Two cases when |C_j| meets Cmax
        // Case (+): (Cmax - C_j) / (A_A_ - a_j) -> positive step
        // Case (-): (Cmax + C_j) / (A_A_ + a_j) -> negative step
        double denom1 = A_A_ - a_j;
        double denom2 = A_A_ + a_j;

        if (std::abs(denom1) > eps_) {
            double gamma1 = (Cmax - C_j) / denom1;
            if (gamma1 > eps_ && gamma1 < gamma_min) {
                gamma_min = gamma1;
            }
        }

        if (std::abs(denom2) > eps_) {
            double gamma2 = (Cmax + C_j) / denom2;
            if (gamma2 > eps_ && gamma2 < gamma_min) {
                gamma_min = gamma2;
            }
        }
    }

    return gamma_min;
}




void TSolverENET::refresh_dropped_correlation(std::size_t dropped_var) {
    // EN-specific correlation for potential re-entry (Zou & Hastie 2005):
    // C_j = (x_j^T r_obs + d1 * r_coef[j]) * d2 over the augmented residual
    Eigen::Index n = X_->rows();
    Eigen::Index j = static_cast<Eigen::Index>(dropped_var);
    double corr_obs = get_column(dropped_var).dot(r_.head(n));
    double corr_pen = d1_ * r_(n + j);
    correlations_(j) = (corr_obs + corr_pen) * d2_;
    correlation_compensation_(j) = 0.0;
}



std::vector<double> TSolverENET::get_cp() const {
    std::vector<double> cp_out;

    // If no RSS or DoF information, return empty
    if (RSS_.empty() || DoF_.empty()) { return cp_out; }

    // Derive n from serialized state so Cp is available on disconnected solvers
    std::size_t n = effective_n_ + intercept_dof();
    double rss_final = RSS_.back();
    double p_total = static_cast<double>(p_original_ + num_dummies_);

    if (!fpc::isfinite(rss_final) || rss_final <= 0) {
        cp_out.assign(RSS_.size(), fpc::quiet_nan());
        return cp_out;
    }

    // The residual-variance estimate rss_final / (n - p_total - 1) requires
    // n > p_total + 1; in the high-dimensional regime (typical for T-Rex,
    // where p_total = p + num_dummies) Cp is undefined — return NaN instead
    // of garbage from a negative variance estimate.
    if (static_cast<double>(n) - p_total - 1.0 <= 0.0) {
        cp_out.assign(RSS_.size(), fpc::quiet_nan());
        return cp_out;
    }

    cp_out.reserve(RSS_.size());
    for (std::size_t k = 0; k < RSS_.size(); ++k) {
        double dof = static_cast<double>(DoF_[k]);

        if (DoF_[k] < n && RSS_[k] > 0 && fpc::isfinite(RSS_[k])) {
            // MATCHES R CODE: ((n - m - 1) * RSS) / RSS_final - n + 2 * df
            // Note: first term uses p_total (m), second term uses dof (df)
            double cp_val = ((static_cast<double>(n) - p_total - 1.0) * RSS_[k]) / rss_final
                          - static_cast<double>(n) + 2.0 * dof;
            cp_out.push_back(cp_val);
        } else {
            cp_out.push_back(fpc::quiet_nan());
        }
    }

    return cp_out;
}

// ============================================================================
// Coefficient Accessors with EN Scaling
// ============================================================================

Eigen::VectorXd TSolverENET::get_beta(int step) const {
    if (betaPathSparse_.empty()) throw std::runtime_error("No path available.");
    std::size_t use_step = (step < 0) ? betaPathSparse_.size() - 1
                                      : static_cast<std::size_t>(step);
    if (use_step >= betaPathSparse_.size()) {
        throw std::invalid_argument(
            concat_msg(solver_type_to_string(), ": get_beta(): step ", step,
                      " out of range [0, ", betaPathSparse_.size() - 1, "].")
        );
    }

    // Recover naive elastic net coefficients (beta_pure = beta_aug / d2)
    Eigen::VectorXd coef = Eigen::VectorXd::Zero(
        static_cast<Eigen::Index>(p_original_ + num_dummies_));
    const SparseBetaStep& s = betaPathSparse_[use_step];
    for (std::size_t k = 0; k < s.idx.size(); ++k) {
        coef(static_cast<Eigen::Index>(s.idx[k])) = s.val[k];
    }
    coef /= d2_;

    // De-normalize real predictors and dummies with their respective norms
    if (normalize_) {
        if (normsx_.size() > 0) coef.head(p_original_).array() /= normsx_.array();
        if (normsd_.size() > 0) coef.tail(num_dummies_).array() /= normsd_.array();
    }
    return coef;
}


SparseBetaPath TSolverENET::get_beta_path() const {
    // EN-specific: Divide by d₂ = 1/√(1+λ₂), i.e., multiply by √(1+λ₂),
    // then de-normalize by the column norms. This matches R enet
    // post-processing: beta.pure <- beta.pure / d2
    return make_scaled_sparse_path(d2_);
}


double TSolverENET::get_alpha() const {
    // Compute mixing parameter α = λ₁/(λ₁ + λ₂)
    if (lambda_.empty()) { return 1.0; }

    // lambda_ holds the initial penalty plus one entry per step; the current
    // value lives at index currentStep_.
    std::size_t idx = std::min(currentStep_, lambda_.size() - 1);

    double lambda1 = lambda_[idx];
    double total = lambda1 + lambda2_;
    // Guard against division by zero (both penalties zero = no regularization)
    if (total < eps_) return 1.0;
    return lambda1 / total;
}


// ============================================================================
// Serialization
// ============================================================================

void TSolverENET::save(const std::string& filename) const { save_impl(*this, filename); }


TSolverENET TSolverENET::load(const std::string& filename,
                                Eigen::Map<Eigen::MatrixXd>& X,
                                Eigen::Map<Eigen::MatrixXd>& D) {
    return load_impl<TSolverENET>(filename, X, D);
}


void TSolverENET::reconnect(Eigen::Map<Eigen::MatrixXd>& X, Eigen::Map<Eigen::MatrixXd>& D) {
    TSolverBase::reconnect(X, D);

    std::size_t p_total = p_original_ + num_dummies_;
    std::size_t expected_r_size = X.rows() + p_total;
    if (r_.size() > 0 && static_cast<std::size_t>(r_.size()) != expected_r_size) {
        throw std::runtime_error("Augmented residual dimension mismatch.");
    }
}

// ============================================================================
} // namespace trex::tsolvers::ad::linear_model::lars_based
