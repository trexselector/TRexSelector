// ============================================================================
// tsolver_tiknet.cpp
// ============================================================================
/**
 * @file tsolver_tiknet.cpp
 *
 * @brief Implementation of the Terminating Tikhonov Net (T-TIKNET) solver
 * via the native pathwise LARS-TIK algorithm with FOLDED dummy coupling.
 */
// ============================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <stdexcept>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_tiknet.hpp>
#include <tsolvers/ad/solver_utils/memory_bytes.hpp>
#include <tsolvers/ad/solver_utils/tikhonov_validation.hpp>

// utils includes
#include <utils/fp_classify/fp_classify.hpp>

// ============================================================================

// Embedded into namespace trex::tsolvers::ad::linear_model::lars_based
namespace trex::tsolvers::ad::linear_model::lars_based {

namespace fpc = trex::utils::fp_classify;

// ============================================================================
// Constructors
// ============================================================================

TSolverTIKNET::TSolverTIKNET(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::MatrixXd>& D,
    Eigen::Map<Eigen::VectorXd>& y,
    const Eigen::SparseMatrix<double>& tikhonov_K,
    const TSolverOptions& options
)
    : TSolverLARS(X, D, y, options, SolverTypeLarsBased::TIKNET),
      lambda2_(options.lambda2) {

    if (!(lambda2_ >= 0.0)) {
        throw std::invalid_argument(
            "TIKNET: lambda2 must be >= 0. Got: " + ::trex::utils::text::number(lambda2_));
    }

    const std::size_t p = p_original_;
    const std::size_t L = num_dummies_;
    const auto p_idx = static_cast<Eigen::Index>(p);

    // ---- Validate the penalty matrix --------------------------------------
    if (tikhonov_K.rows() != p_idx || tikhonov_K.cols() != p_idx) {
        throw std::invalid_argument(concat_msg(
            "TIKNET: tikhonov_K must be p x p. Got: ", tikhonov_K.rows(),
            " x ", tikhonov_K.cols(), ", p = ", p));
    }
    if (lambda2_ > 0.0 && L > 0 && L % p != 0) {
        throw std::invalid_argument(
            "TIKNET: the number of dummies must be a multiple of p, one dummy layer per p columns. "
            "Got: L = " + std::to_string(L) + ", p = " + std::to_string(p));
    }
    // Finiteness, symmetry, PSD within tolerance (shared trio helper),
    // unless the caller has checked the matrix.
    if (!options.tikhonov_validated) {
        solver_utils::tikhonov::validate_tikhonov_K(tikhonov_K,
                                                  "TIKNET");
    }
    tikhonov_K_ = tikhonov_K;
    tikhonov_K_.makeCompressed();

    // ---- Coupling state ----------------------------------------------------
    folded_s_ = Eigen::VectorXd::Zero(p_idx);
    ks_       = Eigen::VectorXd::Zero(p_idx);
    tau_      = Eigen::VectorXd::Zero(p_idx);
    ktau_     = Eigen::VectorXd::Zero(p_idx);

    // ---- State limits: rank(X^T X + lambda2 K-tilde) <= effective_n +
    //      rank(K) (the folded K-tilde = P^T K P shares K's rank; the count
    //      of structurally nonzero K columns is a cheap upper bound — the
    //      Cholesky pivot guard handles the exact boundary). ----------------
    std::size_t pcols_available = p + L - dropped_indices_.size();
    if (lambda2_ > 0.0) {
        std::size_t k_col_bound = 0;
        for (int j = 0; j < tikhonov_K_.outerSize(); ++j) {
            if (Eigen::SparseMatrix<double>::InnerIterator(tikhonov_K_, j)) {
                ++k_col_bound;
            }
        }
        max_actives_ = std::min(pcols_available, effective_n_ + k_col_bound);
    } else {
        max_actives_ = std::min(pcols_available, effective_n_);
    }
    maxSteps_ = 8 * max_actives_;

    // The TLARS base constructor already computed correlations_ = X^T y over
    // all inactive columns; at initialization s = 0, so the modified
    // correlations coincide with the plain ones — no rescaling needed.
}


// ============================================================================
// Core execute_step()
// ============================================================================

void TSolverTIKNET::execute_step(std::size_t T_stop, bool early_stop) {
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
        // TIK-modified correlation level until an inactive genuinely
        // catches up.
        // ========================================================
        if (drop_recovery_pending_ && !actives_.empty()) {
            drop_recovery_pending_ = false;

            // TIK-modified correlation level of the reduced active set
            double Cmax_active = 0.0;
            for (std::size_t a_idx : actives_) {
                const double c_a = get_column(a_idx).dot(r_) -
                                   lambda2_ * ks_(static_cast<Eigen::Index>(
                                       folded_base(a_idx)));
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
            compute_folded_dir_sums(w_A);

            auto [gamma_entry, a] = compute_step_size_tiknet(Cmax_active, u);

            // The excluded variables cannot be ADDED this step, but they
            // still BOUND it (genuine mid-step catch-up on near-tie data)
            std::vector<std::pair<double, double>> excluded_ac;
            for (std::size_t v : excluded) {
                excluded_ac.emplace_back(
                    get_column(v).dot(u) +
                        lambda2_ * ktau_(static_cast<Eigen::Index>(
                            folded_base(v))),
                    correlations_(static_cast<Eigen::Index>(v)));
            }
            gamma_entry = cap_gamma_by_excluded(gamma_entry, Cmax_active,
                                             excluded_ac);

            std::vector<bool> drops(actives_.size(), false);
            double gamma = compute_gamma_sign_change(gamma_entry, drops, w_A);

            update_beta_path(w_A, gamma);
            r_ -= gamma * u;
            folded_s_ += gamma * tau_;    // s drift along step
            ks_       += gamma * ktau_;   // v = K s drift along step

            update_correlations_tiknet(gamma, a);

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
        // STEP 3: Active set update (TIK Cholesky with K coupling)
        // ========================================================
        actions_.emplace_back(update_active_set_tiknet(new_vars));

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
        //         folded direction sums tau, K tau
        // ========================================================
        Eigen::VectorXd sign_vec = sign_vector();
        Eigen::VectorXd w_A = equiangular_direction(sign_vec);
        Eigen::VectorXd u = equiangular_vector(w_A);
        compute_folded_dir_sums(w_A);

        // ========================================================
        // STEP 5: Compute TIK step size and projection
        // ========================================================
        auto [gamma_entry, a] = compute_step_size_tiknet(Cmax, u);

        // ========================================================
        // STEP 6: T-LASSO modification - check for sign changes
        // ========================================================
        std::vector<bool> drops(actives_.size(), false);
        double gamma = compute_gamma_sign_change(gamma_entry, drops, w_A);

        // ========================================================
        // STEP 7: Update beta coefficients, residuals, coupling state
        // ========================================================
        update_beta_path(w_A, gamma);
        r_ -= gamma * u;
        folded_s_ += gamma * tau_;    // s drift along step
        ks_       += gamma * ktau_;   // v = K s drift along step

        // ========================================================
        // STEP 8: Update modified correlations
        // ========================================================
        update_correlations_tiknet(gamma, a);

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
// TIK-specific path machinery
// ============================================================================

std::vector<int> TSolverTIKNET::update_active_set_tiknet(
    const std::vector<std::size_t>& new_vars) {

    std::vector<int> actions_this_step;
    any_dropped_ = false;

    for (auto j_new : new_vars) {
        // update_R_tiknet never mutates R_, so only the rank needs restoring on
        // rejection (mirror of TSolverLARS::update_active_set).
        int rankR_backup = last_updateR_rank_;
        std::size_t active_size_backup = actives_.size();

        Eigen::MatrixXd newR = update_R_tiknet(j_new, eps_);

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


Eigen::MatrixXd TSolverTIKNET::update_R_tiknet(std::size_t j_new, double eps) {
    std::size_t m = actives_.size();
    const auto b_new = static_cast<Eigen::Index>(folded_base(j_new));

    // Gather K column b_new into the dense workspace (K is symmetric, so
    // the column entries indexed by row b(u) are exactly K_{b(t), b(u)}).
    if (kcol_gather_.size() != static_cast<Eigen::Index>(p_original_)) {
        kcol_gather_ = Eigen::VectorXd::Zero(
            static_cast<Eigen::Index>(p_original_));
    }
    for (Eigen::SparseMatrix<double>::InnerIterator it(tikhonov_K_, b_new);
         it; ++it) {
        kcol_gather_(it.row()) = it.value();
    }

    Eigen::Ref<const Eigen::VectorXd> xnew = get_column(j_new);
    // TIK diagonal entry: x_j^T x_j + lambda2 * K_bb.
    double xtx = xnew.dot(xnew) + lambda2_ * kcol_gather_(b_new);

    Eigen::MatrixXd newR;
    if (R_.size() == 0 || m == 0) {
        newR.resize(1, 1);
        newR(0, 0) = std::sqrt(xtx);
        last_updateR_rank_ = 1;
    } else {
        // Cross-products with the K coupling on the active bases.
        Eigen::VectorXd cross_prod(m);
        for (std::size_t k = 0; k < m; ++k) {
            double v = xnew.dot(get_column(actives_[k])) +
                       lambda2_ * kcol_gather_(static_cast<Eigen::Index>(
                           folded_base(actives_[k])));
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

        newR = Eigen::MatrixXd::Zero(R_.rows() + 1, R_.cols() + 1);
        newR.topLeftCorner(R_.rows(), R_.cols()) = R_;
        newR.block(0, R_.cols(), R_.rows(), 1) = r;
        newR(R_.rows(), R_.cols()) = rpp;

        last_updateR_rank_ = new_rank;
    }

    // Reset the gathered column (keep the workspace all-zero between calls).
    for (Eigen::SparseMatrix<double>::InnerIterator it(tikhonov_K_, b_new);
         it; ++it) {
        kcol_gather_(it.row()) = 0.0;
    }
    return newR;
}


void TSolverTIKNET::compute_folded_dir_sums(
    const Eigen::Ref<const Eigen::VectorXd>& w_A) {

    // setZero(size) also (re)sizes: keeps the per-step buffers valid after
    // deserialization (they are transient, not part of the archive).
    const auto p_idx = static_cast<Eigen::Index>(p_original_);
    tau_.setZero(p_idx);
    ktau_.setZero(p_idx);

    for (std::size_t k = 0; k < actives_.size(); ++k) {
        tau_(static_cast<Eigen::Index>(folded_base(actives_[k]))) +=
            w_A(static_cast<Eigen::Index>(k));
    }

    // ktau = K tau accumulated column-wise over the bases with nonzero tau
    // (a base whose active directions cancel exactly contributes nothing).
    for (Eigen::Index b = 0; b < p_idx; ++b) {
        const double t_b = tau_(b);
        if (t_b == 0.0) { continue; }
        for (Eigen::SparseMatrix<double>::InnerIterator it(tikhonov_K_, b);
             it; ++it) {
            ktau_(it.row()) += t_b * it.value();
        }
    }
}


std::pair<double, Eigen::VectorXd> TSolverTIKNET::compute_step_size_tiknet(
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

            // TIK joining rate: a_j = x_j^T u + lambda2 * (K tau)_{b(j)}.
            // The coupling term is the drift of v = K s along the step
            // (the penalty-row component of the augmented-system inner
            // product); it vanishes when no active base couples to b(j).
            double a_j = get_column(j).dot(u) +
                         lambda2_ * ktau_(static_cast<Eigen::Index>(
                             folded_base(j)));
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

    return {gamma, a};
}


void TSolverTIKNET::update_correlations_tiknet(
    double gamma,
    const Eigen::Ref<const Eigen::VectorXd>& a) {

    std::size_t num_inactives = inactives_.size();

    if ((currentStep_ % kahan_refresh_interval_) == 0) {
        // Full refresh: recompute the folded sums from the running sparse
        // coefficients first (removes incremental fp drift in s and v),
        // then the modified correlations c_j = x_j^T r - lambda2 (K s)_b.
        folded_s_.setZero();
        for (std::size_t s = 0; s < beta_idx_.size(); ++s) {
            folded_s_(static_cast<Eigen::Index>(folded_base(beta_idx_[s]))) +=
                beta_val_[s];
        }
        ks_ = tikhonov_K_ * folded_s_;

        [[maybe_unused]] const int nt = threads_for(static_cast<double>(X_->rows()) *
                                  static_cast<double>(num_inactives));
        #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
        for (std::size_t i = 0; i < num_inactives; ++i) {
            std::size_t j = inactives_[i];
            Eigen::Index ji = static_cast<Eigen::Index>(j);
            correlations_(ji) = get_column(j).dot(r_) -
                                lambda2_ * ks_(static_cast<Eigen::Index>(
                                    folded_base(j)));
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


void TSolverTIKNET::refresh_dropped_correlation(std::size_t dropped_var) {
    Eigen::Index j = static_cast<Eigen::Index>(dropped_var);
    correlations_(j) = get_column(dropped_var).dot(r_) -
                       lambda2_ * ks_(static_cast<Eigen::Index>(
                           folded_base(dropped_var)));
    correlation_compensation_(j) = 0.0;
}


// ============================================================================
// Memory report
// ============================================================================

std::size_t TSolverTIKNET::get_memory_bytes() const noexcept {
    using solver_utils::memory_bytes::bytes_of;
    return TSolverLARS::get_memory_bytes() + bytes_of(tikhonov_K_) + bytes_of(folded_s_) +
           bytes_of(ks_) + bytes_of(tau_) + bytes_of(ktau_) + bytes_of(kcol_gather_);
}


// ============================================================================
// Serialization
// ============================================================================

void TSolverTIKNET::save(const std::string& filename) const { save_impl(*this, filename); }


TSolverTIKNET TSolverTIKNET::load(const std::string& filename,
                                  Eigen::Map<Eigen::MatrixXd>& X,
                                  Eigen::Map<Eigen::MatrixXd>& D) {
    return load_impl<TSolverTIKNET>(filename, X, D);
}

// ============================================================================
} // End of namespace trex::tsolvers::ad::linear_model::lars_based

// ============================================================================
// Cereal polymorphic registration
// ============================================================================
// Registered in this source and not in the header: every source that includes
// the header would otherwise compile the serialization code again. The
// bindings cover the archives included above, binary and portable binary.
CEREAL_REGISTER_DYNAMIC_INIT(trex_tiknet_solver)
// The name is the key of this class in saved files and stays as it was written.
CEREAL_REGISTER_TYPE_WITH_NAME(trex::tsolvers::ad::linear_model::lars_based::TSolverTIKNET,
                               "trex::tsolvers::ad::linear_model::lars_based::TIKNET_Solver")
