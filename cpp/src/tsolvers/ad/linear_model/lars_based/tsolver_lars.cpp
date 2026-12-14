// ============================================================================
// tsolver_lars.cpp
// ============================================================================
/**
 * @file tsolver_lars.cpp
 *
 * @brief Implementation (.cpp) file for the Terminating Least Angle Regression
 * (T-LARS) solver.
 */
// ============================================================================

// std includes
#include <algorithm>
#include <iostream>
#include <fstream>
#include <stdexcept>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>
#include <tsolvers/ad/solver_utils/memory_bytes.hpp>
#include <tsolvers/ad/solver_utils/solver_preprocessing.hpp>

// utils includes
#include <utils/serialization//utils_cereal_eigen.hpp>
#include <utils/openmp/utils_openmp.hpp>
#include <utils/fp_classify/fp_classify.hpp>

// ============================================================================

// Embedded into trex::tsolvers::ad::linear_model::lars_based namespace
namespace trex::tsolvers::ad::linear_model::lars_based {

// ============================================================================

// Use namespace alias for solver_utils::preprocessing
namespace solv_preproc = trex::tsolvers::ad::solver_utils::preprocessing;
namespace fpc = trex::utils::fp_classify;


// ============================================================================
// Constructors
// ============================================================================

TSolverLARS::TSolverLARS(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::MatrixXd>& D,
    Eigen::Map<Eigen::VectorXd>& y,
    const TSolverOptions& options
    )
    : TSolverLARS(X, D, y, options, SolverTypeLarsBased::TLARS) {}


TSolverLARS::TSolverLARS(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::MatrixXd>& D,
    Eigen::Map<Eigen::VectorXd>& y,
    const TSolverOptions& options,
    SolverTypeLarsBased algorithm_type
    )
    : TSolverLARS(X, D, y, options, algorithm_type, std::vector<std::size_t>{}) {}


TSolverLARS::TSolverLARS(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::MatrixXd>& D,
    Eigen::Map<Eigen::VectorXd>& y,
    const TSolverOptions& options,
    SolverTypeLarsBased algorithm_type,
    std::vector<std::size_t> preset_dropped
    )
    : TSolverBase(X, D, y, options),
      algo_type_(algorithm_type) {

    // A preset drop set belongs to a reader: a writer derives its own in preprocess()
    if (!preset_dropped.empty()) {
        if (normalize_ || intercept_) {
            throw std::invalid_argument(
                concat_msg(message_tag(), ": a preset drop set needs normalize = false and intercept = false."));
        }
        for (std::size_t j : preset_dropped) {
            if (j >= p_original_ + num_dummies_) {
                throw std::out_of_range(
                    concat_msg(message_tag(), ": a preset dropped column must be in [0, ",
                               p_original_ + num_dummies_, "). Got: ", j));
            }
        }
    }

    // 1. Inherited proprocessing handles X, D, y centering and normalization
    dropped_indices_.clear();
    if (normalize_ || intercept_) { preprocess(); }
    if (!preset_dropped.empty()) { dropped_indices_ = std::move(preset_dropped); }
    initialize_inactives();

    // 2. State Limit
    std::size_t p_total = p_original_ + num_dummies_;
    max_actives_ = std::min(p_total - dropped_indices_.size(), effective_n_);
    maxSteps_ = 8 * std::min(max_actives_, effective_n_);

    log_info(concat_msg(
            solver_type_to_string(), " sequence\n",
            "  Samples (n): ", X.rows(), "\n",
            "  Features (p): ", p_total, " (",
            p_original_, " real + ",
            num_dummies_, " dummies)\n",
            "  Max steps: ", maxSteps_, "\n"
    ));

    // 3. Initialize shared path state variables
    r_ = y_;
    init_beta_path_storage();

    double rss = y_.dot(y_);
    RSS_.emplace_back(rss);
    R2_.emplace_back(0.0);
    DoF_.emplace_back(intercept_dof());
    dummies_at_step_.reserve(maxSteps_ + 1);
    dummies_at_step_.push_back(0);

    // 4. Initialize LARS specific states
    lambda_.reserve(maxSteps_ + 1);
    correlation_compensation_ = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(p_total));
    initialize_correlations();
}


TSolverLARS::TSolverLARS(SolverTypeLarsBased type) : TSolverBase(), algo_type_(type) {}
TSolverLARS::TSolverLARS() : TSolverBase(), algo_type_(SolverTypeLarsBased::TLARS) {}


// ============================================================================
// Archive migration hooks of the solvers by row augmentation
// ============================================================================

void TSolverLARS::hand_over_statistics(Eigen::VectorXd& meansx, Eigen::VectorXd& normsx, Eigen::VectorXd& meansd,
                                       Eigen::VectorXd& normsd, double& mu_y, Eigen::VectorXd& y) {
    // The row bound stays: intercept_dof() counts intercept_ or precentered_
    const bool centered = intercept_dof() == 1;
    meansx = std::move(meansx_);
    normsx = std::move(normsx_);
    meansd = std::move(meansd_);
    normsd = std::move(normsd_);
    mu_y = mu_y_;
    y = y_;
    meansx_.resize(0);
    normsx_.resize(0);
    meansd_.resize(0);
    normsd_.resize(0);
    mu_y_ = 0.0;
    normalize_ = false;
    intercept_ = false;
    precentered_ = centered;
}


void TSolverLARS::count_intercept_dof() {
    if (intercept_dof() == 1) { return; }
    precentered_ = true;
    for (std::size_t& dof : DoF_) { ++dof; }
    if (effective_n_ > 0) { --effective_n_; }
    max_actives_ = std::min(max_actives_, effective_n_);
    maxSteps_ = 8 * std::min(max_actives_, effective_n_);
}


// ============================================================================
// Core Algorithm Implementation
// ============================================================================

void TSolverLARS::execute_step(std::size_t T_stop, bool early_stop) {
    validate_connected();

    // Set openMP dominance for the entire algorithm
    EigenThreadBudgetGuard eigen_thread_budget_guard(n_threads_);

    // Main T-LARS loop with early stopping based on dummy variable count
    while (
        currentStep_ < maxSteps_ && !inactives_.empty() &&
        actives_.size() < effective_n_ &&
        (!early_stop || T_stop == 0 || count_active_dummies_ < T_stop)
    ) {

        // ========================================================
        // STEP 1: Max correlation among inactives
        // ========================================================
        auto [Cmax, new_vars] = find_tied_max_correlations();
        if (new_vars.empty() || Cmax < 100 * eps_) {
            log_info("The largest correlation is about 0 or no variable is left to add, so the path ends here.");
            break;
        }
        prune_tied_dummies(new_vars, T_stop, early_stop);

        // Increment step counter and record lambdas
        currentStep_++;
        lambda_.push_back(Cmax);

        // ========================================================
        // STEP 2: Active set update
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
        // STEP 3: Equi-angular computations
        // ========================================================
        Eigen::VectorXd sign_vec = sign_vector();
        Eigen::VectorXd w_A = equiangular_direction(sign_vec);
        Eigen::VectorXd u = equiangular_vector(w_A);
        auto [gamma, a] = compute_step_size(Cmax, u);

        // ========================================================
        // STEP 4: Updates paths and residuals
        // ========================================================
        update_beta_path(w_A, gamma);
        record_beta_step();
        r_ -= gamma * u;

        // ========================================================
        // STEP 5: Update diagnostics
        // ========================================================
        double rss = r_.dot(r_);
        RSS_.push_back(rss);
        R2_.push_back(1.0 - rss / RSS_[0]);
        update_dummy_tracking();
        DoF_.push_back(actives_.size() + intercept_dof());

        // ========================================================
        // STEP 6: Update inactives and correlations
        // ========================================================
        update_correlations(gamma, a);
        update_inactive_set();
    }
}

// ============================================================================
// Helper Implementations
// ============================================================================

void TSolverLARS::update_correlations(
    double gamma,
    const Eigen::Ref<const Eigen::VectorXd>& a
) {
    std::size_t num_inactives = inactives_.size();

    if ((currentStep_ % kahan_refresh_interval_) == 0) {
        [[maybe_unused]] const int nt = threads_for(static_cast<double>(X_->rows()) *
                                  static_cast<double>(num_inactives));
        #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
        for (std::size_t i = 0; i < num_inactives; ++i) {
            Eigen::Index j = static_cast<Eigen::Index>(inactives_[i]);
            correlations_(j) = get_column(j).dot(r_);
            correlation_compensation_(j) = 0.0;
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


std::vector<int> TSolverLARS::update_active_set (const std::vector<std::size_t>& new_vars) {
    std::vector<int> actions_this_step;
    any_dropped_ = false;

    for (auto j_new : new_vars) {
        // update_R never mutates R_, so only the rank needs restoring on rejection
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
            Sign_.push_back((correlations_(static_cast<Eigen::Index>(j_new)) >= 0) ?
                                1 : -1);
            num_additions_++;
            std::erase(inactives_, j_new);

            // A dummy counts toward T while it is active or carries a frozen
            // nonzero coefficient; one that re-enters frozen is counted already
            if (j_new >= dummy_start_idx_ && running_beta(j_new) == 0.0) count_active_dummies_++;
        }
    }
    return actions_this_step;
}


void TSolverLARS::update_beta_path(const Eigen::Ref<const Eigen::VectorXd>& w_A, double gamma) {
    // Advance the running sparse coefficients in place; the caller records
    // the step snapshot (after any same-step LASSO drops) via record_beta_step().
    for (std::size_t k = 0; k < actives_.size(); ++k) {
        running_beta_ref(actives_[k]) += gamma * w_A(static_cast<Eigen::Index>(k));
    }
}


Eigen::VectorXd TSolverLARS::sign_vector() const {
    Eigen::VectorXd sign_vec(static_cast<Eigen::Index>(Sign_.size()));
    for (std::size_t i = 0; i < Sign_.size(); ++i) {
        sign_vec(static_cast<Eigen::Index>(i)) = static_cast<double>(Sign_[i]);
    }
    return sign_vec;
}


Eigen::VectorXd TSolverLARS::equiangular_direction(const Eigen::Ref<const Eigen::VectorXd>& sign) {

    std::size_t m = R_.rows();
    if (m == 1) {
        Eigen::VectorXd GAi_s(1);
        double diag = R_(0, 0);
        GAi_s(0) = sign(0) / (diag * diag);
        A_A_ = 1.0 / std::sqrt(sign(0) * GAi_s(0));
        return A_A_ * GAi_s;
    } else {
        Eigen::VectorXd GAi_s = backsolve(R_, backsolve_T(R_, sign));
        A_A_ = 1.0 / std::sqrt(sign.dot(GAi_s));
        return A_A_ * GAi_s;
    }
}


Eigen::VectorXd TSolverLARS::equiangular_vector(const Eigen::Ref<const Eigen::VectorXd>& w_A) const {
    Eigen::VectorXd u = Eigen::VectorXd::Zero(X_->rows());

    for (std::size_t k = 0; k < static_cast<std::size_t>(actives_.size()); ++k) {
        u += w_A(static_cast<Eigen::Index>(k)) *
             get_column(actives_[k]);
    }
    return u;
}


std::pair<double, Eigen::VectorXd> TSolverLARS::compute_step_size(
    double Cmax,
    const Eigen::Ref<const Eigen::VectorXd>& u) const
{

    std::size_t num_inactives = inactives_.size();
    Eigen::VectorXd a(num_inactives);
    double gamma = std::numeric_limits<double>::max();

    // Active set at its bound: no variable can join, the step is the full least-squares step
    // Cmax / A_A, and a LASSO drop can still end it (as R lars and tlars, and TSolverENET and
    // TSolverIENET). The joining rates are still needed for the correlation update.
    const bool saturated = actives_.size() >= max_actives_;

    [[maybe_unused]] const int nt = threads_for(static_cast<double>(X_->rows()) *
                              static_cast<double>(num_inactives));
    #pragma omp parallel num_threads(nt) if (nt > 1)
    {
        double local_gamma = std::numeric_limits<double>::max();

        #pragma omp for schedule(static) nowait
        for (std::size_t i = 0; i < num_inactives; ++i) {
            std::size_t j = inactives_[i];
            double a_j = get_column(j).dot(u);
            a(static_cast<Eigen::Index>(i)) = a_j;
            if (saturated) { continue; }
            double c_j = correlations_(static_cast<Eigen::Index>(j));

            double g1 = (Cmax - c_j) / (A_A_ - a_j);
            double g2 = (Cmax + c_j) / (A_A_ + a_j);

            // local gamma update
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
        log_info("Active set at its bound; joining disabled, terminal LS step.");
        return {Cmax / A_A_, a};
    }

    if (gamma == std::numeric_limits<double>::max()) {
        if (num_inactives == 0) {
            // Path exhausted: every variable (reals + dummies) is active, so
            // there is no next competitor and the equiangular step
            // degenerates to the terminal least-squares projection step
            // gamma = Cmax / A_A. Expected on small designs
            // (p + num_dummies <= n - 1) driven to deep T_stop — not an
            // anomaly, hence verbose-only.
            log_info("Inactive set empty; taking terminal LS step.");
        } else {
            // Candidates existed but every step-size root was filtered
            // (<= eps or non-finite): genuine numerical degeneracy.
            log_warning("no valid step length among " + std::to_string(num_inactives)
                       + " inactive candidates, so the fallback step is used.");
        }
        return {Cmax / A_A_, a};
    }

    // No step goes beyond the full least-squares step: at Cmax / A_A every correlation reaches
    // zero and the path ends (the cap of R lars).
    return {std::min(gamma, Cmax / A_A_), a};
}


// ============================================================================
// Shared LASSO-style drop machinery
// ============================================================================

double TSolverLARS::compute_gamma_sign_change(
    double gamhat,
    std::vector<bool>& drops,
    const Eigen::Ref<const Eigen::VectorXd>& w_A) const
{
    // Extract current beta values for active variables (the running sparse
    // coefficients still hold the previous step here — update_beta_path() has
    // not run yet for this step).
    Eigen::VectorXd beta_curr(static_cast<Eigen::Index>(actives_.size()));
    for (std::size_t i = 0; i < actives_.size(); ++i) {
        beta_curr(static_cast<Eigen::Index>(i)) = running_beta(actives_[i]);
    }

    // Zero crossing: z = -beta / w (step size where beta + gamma * w = 0)
    Eigen::VectorXd z = -beta_curr.array() / w_A.array();

    // Find the smallest positive crossing before the next variable entry
    double zmin = gamhat;
    bool any_crossing = false;
    for (Eigen::Index i = 0; i < z.size(); ++i) {
        if (z(i) > eps_ && z(i) < zmin) {
            zmin = z(i);
            any_crossing = true;
        }
    }

    if (any_crossing) {
        gamhat = zmin;
        for (Eigen::Index i = 0; i < z.size(); ++i) {
            drops[static_cast<std::size_t>(i)] = (std::abs(z(i) - zmin) <= eps_);
        }
    }
    return gamhat;
}


void TSolverLARS::process_lasso_drops(std::vector<bool>& drops) {
    // Track this call's drops for the recovery-step candidate exclusion
    last_dropped_vars_.clear();

    // Process drops in reverse order to maintain index stability
    for (std::size_t i = actives_.size(); i-- > 0;) {
        if (!drops[i]) { continue; }
        std::size_t dropped_var = actives_[i];
        last_dropped_vars_.push_back(dropped_var);

        // Track if dropping a dummy
        if (dropped_var >= dummy_start_idx_ && count_active_dummies_ > 0) {
            count_active_dummies_--;
            log_info(concat_msg("Dummy variable ", dropped_var,
                              " removed from active set (count: ",
                              count_active_dummies_, ")"));
        }

        // Downdate Cholesky factor and zero the coefficient at this step
        // (the drop happens before the caller's record_beta_step(), so the
        // recorded snapshot omits the dropped variable).
        R_ = downdate_R(R_, i, eps_);
        remove_running_beta(dropped_var);

        // Record negative action (removal) and re-add to inactives_ (cycling)
        actions_.back().push_back(action_drop(dropped_var));
        inactives_.push_back(dropped_var);

        // Refresh correlation for potential re-entry
        refresh_dropped_correlation(dropped_var);

        actives_.erase(actives_.begin() + static_cast<Eigen::Index>(i));
        Sign_.erase(Sign_.begin() + static_cast<Eigen::Index>(i));
        num_removals_++;
    }
}


double TSolverLARS::cap_gamma_by_excluded(
    double gamma, double Cmax,
    const std::vector<std::pair<double, double>>& ac,
    double floor_rel) const {

    const double floor = floor_rel * (Cmax / A_A_);
    for (const auto& [a_v, c_v] : ac) {
        // Same linear roots as compute_step_size; keep the smallest root
        // above the relative floor -- the gamma ~ 0 root is the excluded
        // variable's own fp-noise crossing at the breakpoint it just left.
        const double denom1 = A_A_ - a_v;
        const double denom2 = A_A_ + a_v;
        if (std::abs(denom1) > eps_) {
            const double g1 = (Cmax - c_v) / denom1;
            if (g1 > floor && fpc::isfinite(g1) && g1 < gamma) { gamma = g1; }
        }
        if (std::abs(denom2) > eps_) {
            const double g2 = (Cmax + c_v) / denom2;
            if (g2 > floor && fpc::isfinite(g2) && g2 < gamma) { gamma = g2; }
        }
    }
    return gamma;
}


void TSolverLARS::refresh_dropped_correlation(std::size_t dropped_var) {
    Eigen::Index j = static_cast<Eigen::Index>(dropped_var);
    correlations_(j) = get_column(dropped_var).dot(r_);
    correlation_compensation_(j) = 0.0;
}


// ============================================================================
// Setter
// ============================================================================

void TSolverLARS::set_kahan_refresh_interval(std::size_t interval) {
    if (interval < 1) {
        throw std::invalid_argument(
            concat_msg(message_tag(), ": the Kahan refresh interval must be >= 1. Got: ", interval));
    }

    if (interval > 100) {
        log_warning(concat_msg(
            "the Kahan refresh interval ", interval,
            " is large, and numerical drift may accumulate. The recommended range is 10 to 50."
        ));
    }

    kahan_refresh_interval_ = interval;
}


// ============================================================================
// Memory report
// ============================================================================

std::size_t TSolverLARS::get_memory_bytes() const noexcept {
    using solver_utils::memory_bytes::bytes_of;
    return TSolverBase::get_memory_bytes() + bytes_of(lambda_) +
           bytes_of(correlation_compensation_) + bytes_of(Sign_) +
           bytes_of(last_dropped_vars_);
}


// ============================================================================
// Serialization Implementation
// ============================================================================

void TSolverLARS::save(const std::string& filename) const { save_impl(*this, filename); }


TSolverLARS TSolverLARS::load(const std::string& filename,
                              Eigen::Map<Eigen::MatrixXd>& X,
                              Eigen::Map<Eigen::MatrixXd>& D) {
    return load_impl<TSolverLARS>(filename, X, D);
}

// ==========================================================================
} /* End of namespace tsolvers::ad::linear_model::lars_based */
