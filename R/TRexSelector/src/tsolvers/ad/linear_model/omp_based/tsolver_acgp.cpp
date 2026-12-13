// ==================================================================================
// tsolver_acgp.cpp
// ==================================================================================
/**
 * @file tsolver_acgp.cpp
 *
 * @brief Implementation of the Terminating Approximate Conjugate Gradient Pursuit
 * (T-ACGP) solver.
 */
 // ==================================================================================

// std includes
#include <algorithm>
#include <fstream>
#include <stdexcept>

// tsolvers includes
#include <tsolvers/ad/linear_model/omp_based/tsolver_acgp.hpp>
#include <tsolvers/ad/solver_utils/memory_bytes.hpp>

// ==================================================================================

// Embedded into trex::tsolvers::ad::linear_model::omp_based namespace
namespace trex::tsolvers::ad::linear_model::omp_based {

// ==================================================================================
// Constructors
// ==================================================================================

TSolverACGP::TSolverACGP(SolverTypeOMPBased solver_type)
    : TSolverGP(solver_type) {}


// ==================================================================================
// Main execute_step method override
// ==================================================================================

void TSolverACGP::execute_step(std::size_t T_stop, bool early_stop) {
    validate_connected();
    EigenThreadBudgetGuard eigen_thread_budget_guard(n_threads_);

    while (currentStep_ < maxSteps_ &&
           actives_.size() < effective_n_ &&
           (!early_stop || T_stop == 0 || count_active_dummies_ < T_stop)) {

        // =================================================================
        // STEP 1: Find max correlation |c^{n}| among ALL variables
        // =================================================================

        auto [Cmax, new_vars] = find_tied_max_correlations();
        if (new_vars.empty() || Cmax < 100 * eps_) {
            log_info("The largest correlation is about 0 or no variable is left to add, so the path ends here.");
            break;
        }

        prune_tied_dummies(new_vars, T_stop, early_stop);
        apply_exchangeable_tie_break(new_vars);

        // ================================================================
        // STEP 2: Update active set (with inherited dummy tracking)
        // ================================================================

        actions_.emplace_back(update_active_set(new_vars));
        if (actives_.empty()) {
            log_warning("the active set is empty, so the path ends here.");
            break;
        }

        // ================================================================
        // STEP 3 & 4: Approximate conjugate direction
        //   d^{n} = c^{n}_A + b_1 * d^{n-1}
        // ================================================================

        compute_gradient_direction();

        // ================================================================
        // STEP 5: Project direction into data space
        // p^{n} = X_A * d^{n}
        // ================================================================

        project_direction();

        // ================================================================
        // STEP 6: Store d^n and p^n as d^{n-1} and p^{n-1}
        // ================================================================

        store_previous_direction();

        // ================================================================
        // STEP 7: Compute step size
        //  alpha^{n} =  <r^{n-1}, p^{n}> / ||p^{n}||^2
        // ================================================================

        step_size_ = compute_step_size();
        if (std::abs(step_size_) < eps_) {
            log_info("The step size is about 0, so the path ends here.");
            break;
        }

        // ==========================================================
        // STEP 8: Update active coefficients:
        // beta_A^n += alpha^n * d^n
        // ==========================================================

        update_active_coefficients();

        // ================================================================
        // STEP 9: Update residual
        // r^{n} = r^{n-1} - alpha^{n} * p^{n}
        // ================================================================

        update_residuals();

        // ================================================================
        // STEP 10: Update path and diagnostics
        // ================================================================

        currentStep_++;
        update_beta_path();

        double rss = r_.dot(r_);
        RSS_.emplace_back(rss);
        R2_.emplace_back(1.0 - rss / RSS_[0]);
        update_dummy_tracking();
        DoF_.emplace_back(actives_.size() + intercept_dof());

        // ================================================================
        // STEP 11: Update correlations c^n = X^T r for ALL variables
        // ================================================================

        update_correlations();
    }
}


// ==================================================================================
// ACGP Specific Methods and Overrides
// ==================================================================================

void TSolverACGP::compute_gradient_direction() {

    // Extract active correlations c^{n}_A
    std::size_t k = actives_.size();
    direction_.resize(static_cast<Eigen::Index>(k));

    // Extract gradient for active variables
    for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(k); ++i) {
        direction_[i] = correlations_[static_cast<Eigen::Index>(actives_[i])];
    }

    // Conjugate correction (Blumensath & Davies 2008, Sec. III-B/C): when the
    // active set grew, the previous direction is zero-extended to the current
    // dimension ("the elements associated with the new dimensions are set to
    // zero"), which preserves conjugacy — so the correction applies on growth
    // steps too, not only on re-selection steps. The projected direction
    // p^{n-1} = X_A d^{n-1} is unaffected by the zero padding.
    if (projected_direction_prev_.size() > 0 &&
        static_cast<std::size_t>(direction_prev_.size()) <= k) {

        std::size_t k_prev = static_cast<std::size_t>(direction_prev_.size());
        if (k_prev < k) {
            direction_prev_.conservativeResize(static_cast<Eigen::Index>(k));
            direction_prev_.tail(static_cast<Eigen::Index>(k - k_prev)).setZero();
        }

        b_1_ = compute_b_1();

        // d^n = c^n_A + b_1 * d^{n-1}
        for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(k); ++i) {
            direction_[i] += b_1_ * direction_prev_[i];
        }

    } else {
        b_1_ = 0.0; // first iteration
    }
}


double TSolverACGP::compute_b_1() {

    // b_1 = - <p^{n-1}, X_A c^n_A> / ||p^{n-1}||^2
    std::size_t k = actives_.size();

    // Step 1: X_A^T p^{n-1}  (one dot product per active column, cost O(nk))
    Eigen::VectorXd Xtp(k);

    [[maybe_unused]] const int nt = threads_for(static_cast<double>(X_->rows()) * static_cast<double>(k));
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(k); ++i) {
        Xtp[i] = get_column(actives_[i]).dot(projected_direction_prev_);
    }

    // Step 2: Numerator = <c^n_A, X_A^T p^{n-1}>, summed in a fixed order so
    // the value does not depend on the thread count
    double numerator = 0.0;
    for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(k); ++i) {
        numerator += Xtp[i] * correlations_[static_cast<Eigen::Index>(actives_[i])];
    }

    // Step 3: Denominator = ||p^{n-1}||^2
    double denominator = projected_direction_prev_.squaredNorm();

    if (denominator < eps_) {
        log_warning("the squared norm of the previous direction is about 0, so the step falls back to the pure "
                    "gradient.");
        return 0.0; // no correction
    }

    // Combine with negative sign
    double b_1 = - numerator / denominator;

    // Sanity check: a huge correction is amplified numerical garbage;
    // fall back to the pure gradient direction instead.
    if (std::abs(b_1) > 1e10) {
        log_warning("the computed b_1 is huge, so the step falls back to the pure gradient.");
        return 0.0;
    }

    return b_1;
}


void TSolverACGP::store_previous_direction() {
    // Store current direction and projection for next iteration
    // d^{n-1} <- d^{n}
    direction_prev_ = direction_;
    // p^{n-1} <- p^{n}
    projected_direction_prev_ = projected_direction_;
}


// ==================================================================================
// Memory report
// ==================================================================================

std::size_t TSolverACGP::get_memory_bytes() const noexcept {
    using solver_utils::memory_bytes::bytes_of;
    return TSolverGP::get_memory_bytes() + bytes_of(direction_prev_) +
           bytes_of(projected_direction_prev_);
}


// ==================================================================================
// De-/Serialization
// ==================================================================================

void TSolverACGP::save(const std::string& filename) const { save_impl(*this, filename); }


TSolverACGP TSolverACGP::load(const std::string& filename,
                              Eigen::Map<Eigen::MatrixXd>& X,
                              Eigen::Map<Eigen::MatrixXd>& D) {
    return load_impl<TSolverACGP>(filename, X, D);
}

// ==================================================================================
} /* End of namespace trex::tsolvers::ad::linear_model::omp_based */
