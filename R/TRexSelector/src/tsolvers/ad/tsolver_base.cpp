// ===================================================================================
// tsolver_base.cpp
// ===================================================================================
/**
 * @file tsolver_base.cpp
 *
 * @brief Implementation file for the TSolverBase class, providing common
 * functionality for all terminating variable selection solvers.
 */
// ===================================================================================

// std includes
#include <utils/logging/logger.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>


// tsolvers includes
#include <tsolvers/ad/tsolver_base.hpp>
#include <tsolvers/ad/solver_utils/memory_bytes.hpp>
#include <tsolvers/ad/solver_utils/solver_preprocessing.hpp>

// utils includes
#include <utils/openmp/utils_openmp.hpp>
#include <utils/fp_classify/fp_classify.hpp>

// ===================================================================================

// Embedded into trex::tsolvers::ad namespace
namespace trex::tsolvers::ad {

// ===================================================================================

// Alias namespaces
namespace su_preproc = trex::tsolvers::ad::solver_utils::preprocessing;
namespace bufreg     = trex::tsolvers::ad::solver_utils::buffer_registry;
namespace fpc = trex::utils::fp_classify;

// ===================================================================================

// ============================================================================
// Constructor
// ============================================================================

TSolverBase::TSolverBase(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::MatrixXd>& D,
    Eigen::Map<Eigen::VectorXd>& y,
    const TSolverOptions& options
    )
    : X_(X), D_(D), y_(y), normalize_(options.normalize),
      scaling_mode_(options.scaling_mode), intercept_(options.intercept),
      precentered_(options.precentered), verbose_(options.verbose),
      is_connected_(true) {

    // Numerics and tie-breaking (construction-time options).
    eps_ = valid_tolerance(options.tol, kSharedCheckOwner);
    set_exchangeable_tie(options.exch_tie_alpha, options.exch_tie_floor);
    if (options.tie_seed >= 0) {
        rng_.seed(static_cast<std::uint32_t>(options.tie_seed));
    }
    n_threads_ = resolve_thread_budget(options.n_threads, kSharedCheckOwner);

    p_original_ = static_cast<std::size_t>(X.cols());
    num_dummies_ = static_cast<std::size_t>(D.cols());
    dummy_start_idx_ = p_original_;

    // Validation
    if (X.rows() == 0 || X.cols() == 0) {
        throw std::invalid_argument(
            concat_msg("T-solver: X must have at least one row and one column. Got: ", X.rows(), " x ", X.cols()));
    }
    if (X.rows() != y.size()) {
        throw std::invalid_argument(
            concat_msg("T-solver: y must have one entry per row of X. Got: ", y.size(), " entries and ",
                         X.rows(), " rows.")
        );
    }
    if (D.rows() != X.rows()) {
        throw std::invalid_argument(
            concat_msg("T-solver: D must have the rows of X. Got: ", D.rows(), " rows of D and ", X.rows(),
             " rows of X.")
        );
    }

    if (X.rows() == 1 && intercept_) {
        throw std::invalid_argument(
            "T-solver: cannot fit intercept with only one sample."
        );
    }

    // Row bound of the active set and n of the Cp calculation: centered data
    // (fitted intercept or caller-centered) have rank at most n - 1
    effective_n_ = X.rows() - intercept_dof();
}


// ============================================================================
// Thread budget
// ============================================================================

double TSolverBase::valid_tolerance(double tol, const std::string& owner) const {
    if (!(tol > 0.0) || !std::isfinite(tol)) {
        throw std::invalid_argument(
            concat_msg(owner, ": tol must be positive and finite. Got: ", ::trex::utils::text::number(tol)));
    }
    return tol;
}

int TSolverBase::resolve_thread_budget(int n_threads, const std::string& owner) const {
    if (n_threads < 1) {
        throw std::invalid_argument(
            concat_msg(owner, ": n_threads must be >= 1. Got: ", n_threads));
    }
    return n_threads;
}


int TSolverBase::threads_for(double work) const noexcept {
    return trex::utils::openmp::threads_for(n_threads_, work);
}


// ============================================================================
// Internal Tools & Utilities
// ============================================================================

void TSolverBase::preprocess() {
    // 0. Single-owner invariant for in-place preprocessing: this
    //    solver is about to transform the caller's X and D through the maps,
    //    so it claims both buffers for its lifetime (or until restore()). A
    //    second writer on a claimed buffer throws: a second in-place
    //    transformation is not idempotent, it moves the data by rounding and
    //    downstream near-ties resolve differently. Readers (normalize = false,
    //    intercept = false) never reach this function and never claim.
    //    A value that is not finite would turn its whole column into NaN, so it is refused first.
    refuse_non_finite("X", *X_);
    if (D_.has_value() && num_dummies_ > 0) { refuse_non_finite("D", *D_); }
    claim_x_ = bufreg::BufferClaim(X_->data(), static_cast<std::size_t>(X_->size()) * sizeof(double),
                                   writer_claim_message("X"));
    if (D_.has_value() && num_dummies_ > 0) {
        claim_d_ = bufreg::BufferClaim(D_->data(), static_cast<std::size_t>(D_->size()) * sizeof(double),
                                       writer_claim_message("D"));
    }

    // 1.-5. The shared standardization, on the caller's buffers
    Eigen::MatrixXd no_dummies;
    const Eigen::Ref<Eigen::MatrixXd> D = D_.has_value() ? Eigen::Ref<Eigen::MatrixXd>(*D_)
                                                         : Eigen::Ref<Eigen::MatrixXd>(no_dummies);
    standardize_blocks(*X_, D, y_);

    // From here on this object is responsible for writing back.
    holds_preprocessed_.value = true;
}


void TSolverBase::standardize_blocks(Eigen::Ref<Eigen::MatrixXd> X, Eigen::Ref<Eigen::MatrixXd> D,
                                     Eigen::Ref<Eigen::VectorXd> y, bool warn_preprocessed) {
    const bool with_dummies = num_dummies_ > 0 && D.cols() > 0;

    // 1. Preprocess original predictors X
    su_preproc::preprocess_mat_statistics(X, intercept_, normalize_,
        eps_, meansx_, normsx_, dropped_indices_, scaling_mode_,
        threads_for(static_cast<double>(X.rows()) * static_cast<double>(X.cols())));

    // 2. Preprocess dummy predictors D (Offset dropped indices)
    if (with_dummies) {
        std::vector<std::size_t> d_dropped;
        su_preproc::preprocess_mat_statistics(D, intercept_, normalize_,
            eps_, meansd_, normsd_, d_dropped, scaling_mode_,
            threads_for(static_cast<double>(D.rows()) * static_cast<double>(D.cols())));

        // Map D drops into the unified index space
        for (std::size_t j : d_dropped) {
            dropped_indices_.push_back(j + dummy_start_idx_);
        }
    }

    // 3. Center Response
    if (intercept_) { su_preproc::center_response(y, mu_y_); }

    // 4. Log any dropped columns due to low variance
    if (normalize_ && !dropped_indices_.empty()) {
        std::sort(dropped_indices_.begin(), dropped_indices_.end());
        for (std::size_t j : dropped_indices_) {
            log_warning(
                concat_msg("column ", j, " (0-based) has a variance below the tolerance and was dropped."));
        }
    }

    // 5. The statistics just computed say whether the buffers were already
    //    centered and unit-norm before this solver touched them (a
    //    pre-scaled pipeline that should run as constructed, or a previous
    //    writer that was destroyed without restore()). A warning, not an
    //    error: standardized raw data are legitimate. No extra pass.
    if (!warn_preprocessed) { return; }  // own copies: the caller's data stay untouched
    warn_if_already_preprocessed("X", meansx_, normsx_);
    if (with_dummies) {
        warn_if_already_preprocessed("D", meansd_, normsd_);
    }
}


void TSolverBase::check_loaded_statistics(std::size_t p, std::size_t L, const Eigen::VectorXd& meansx,
                                          const Eigen::VectorXd& normsx, const Eigen::VectorXd& meansd,
                                          const Eigen::VectorXd& normsd, int scaling_mode,
                                          const std::vector<std::size_t>& dropped) const {
    const auto fits = [](const Eigen::VectorXd& v, std::size_t n) {
        return v.size() == 0 || static_cast<std::size_t>(v.size()) == n;
    };
    const char* bad = !fits(meansx, p) ? "meansx_" : !fits(normsx, p) ? "normsx_"
                    : !fits(meansd, L) ? "meansd_" : !fits(normsd, L) ? "normsd_" : nullptr;
    if (bad == nullptr && scaling_mode != static_cast<int>(TSolverScalingMode::L2) &&
        scaling_mode != static_cast<int>(TSolverScalingMode::ZSCORE)) {
        bad = "scaling_mode";
    }
    if (bad == nullptr && std::any_of(dropped.begin(), dropped.end(), [&](std::size_t j) { return j >= p + L; })) {
        bad = "dropped_indices_";
    }
    if (bad != nullptr) {
        throw std::runtime_error(concat_msg(message_tag(), ": load(): the field ", bad,
                                            " does not fit the sizes of the archive (p = ", p, ", L = ", L,
                                            "), so the file is damaged."));
    }
}


TSolverBase::~TSolverBase() {
    // A writer that was never restore()d — including a derived constructor
    // that threw after this base had preprocessed — writes X and D back
    // here, so the caller's buffers never stay preprocessed without an
    // owner (the T-Rex selector does the same). No-op for readers.
    write_back_owned_buffers();
}


void TSolverBase::write_back_owned_buffers() const noexcept {
    if (!holds_preprocessed_.value) { return; }
    try {
        // The stored maps view the caller's writable buffers (the constructor
        // received them as non-const maps); the const_cast only undoes the
        // constness of this method, which restore() has always been.
        if (X_.has_value()) {
            Eigen::Map<Eigen::MatrixXd> xm(const_cast<double*>(X_->data()),
                                           X_->rows(), X_->cols());
            su_preproc::restore_mat_statistics(
                xm, intercept_, meansx_, normalize_, normsx_,
                threads_for(static_cast<double>(xm.rows()) * static_cast<double>(xm.cols())));
        }
        if (D_.has_value() && num_dummies_ > 0) {
            Eigen::Map<Eigen::MatrixXd> dm(const_cast<double*>(D_->data()),
                                           D_->rows(), D_->cols());
            su_preproc::restore_mat_statistics(
                dm, intercept_, meansd_, normalize_, normsd_,
                threads_for(static_cast<double>(dm.rows()) * static_cast<double>(dm.cols())));
        }
    } catch (...) {
        // never throw from the destructor path; the claims are released below
    }
    // The buffers are back in the caller's state: hand them over (a later
    // writer may claim them).
    claim_x_.release();
    claim_d_.release();
    holds_preprocessed_.value = false;
}


void TSolverBase::restore(Eigen::Map<Eigen::MatrixXd>& X,
                           Eigen::Map<Eigen::MatrixXd>& D,
                           Eigen::Map<Eigen::VectorXd>& y) const {

    // Idempotent, and a no-op for readers and resumed solvers: only the
    // object whose preprocessing is in effect writes back.
    if (!holds_preprocessed_.value) { return; }

    // Safety assertions
    if (static_cast<std::size_t>(X.cols()) != p_original_) {
        throw std::invalid_argument(
            concat_msg(message_tag(), ": restore(): X must have the ", p_original_, " columns of the solver. Got: ",
                       X.cols())
        );
    }
    if (static_cast<std::size_t>(D.cols()) != num_dummies_) {
        throw std::invalid_argument(
            concat_msg(message_tag(), ": restore(): D must have the ", num_dummies_, " columns of the solver. Got: ",
                       D.cols())
        );
    }
    if (y.size() != X.rows()) {
        throw std::invalid_argument(
            concat_msg(message_tag(), ": restore(): y must have one entry per row of X. Got: ", y.size(),
                       " entries and ", X.rows(), " rows.")
        );
    }

    // The passed maps must be the buffers this solver was constructed on;
    // the write-back goes through the stored maps (same memory).
    if (X.data() != X_->data()) {
        throw std::invalid_argument(
            concat_msg(message_tag(),
                      ": restore(): X is not the matrix this solver was constructed on.")
        );
    }
    if (num_dummies_ > 0 && D_.has_value() && D.data() != D_->data()) {
        throw std::invalid_argument(
            concat_msg(message_tag(),
                      ": restore(): D is not the matrix this solver was constructed on.")
        );
    }

    // NOTE: y is NOT modified. The constructor copies the response into y_
    // and centers only the internal copy, so the caller's y buffer was never
    // preprocessed in place — adding mu_y_ back would corrupt it.
    write_back_owned_buffers();
    gave_back_ = true;
}


std::string TSolverBase::writer_claim_message(const char* which) const {
    return concat_msg(
        message_tag(), ": the input matrix ", which,
        " is already held by another live T-solver or T-Rex selector or by a "
        "PCA that preprocessed it in place, also through a view that shares its "
        "memory. A second in-place preprocessing is not "
        "idempotent (it moves the data by rounding) and would corrupt both. "
        "Pre-scale once in front and construct the solvers with normalize = "
        "false and intercept = false (readers never claim a buffer), or "
        "restore() the previous solver, or let it go out of scope first.");
}


void TSolverBase::refuse_non_finite(const char* which, const Eigen::Ref<const Eigen::MatrixXd>& M) const {
    for (Eigen::Index j = 0; j < M.cols(); ++j) {
        if (M.col(j).allFinite()) { continue; }
        for (Eigen::Index i = 0; i < M.rows(); ++i) {
            if (!std::isfinite(M(i, j))) {
                throw std::invalid_argument(concat_msg(
                    message_tag(), ": ", which, "(", i, ", ", j, ") is not finite (NaN or Inf; 0-based indices). "
                    "A writer standardizes ", which, " in place, which turns that column into NaN: clean or impute "
                    "column ", j, " before constructing the solver, or construct a reader (normalize = false, "
                    "intercept = false)."));
            }
        }
    }
}


void TSolverBase::warn_if_already_preprocessed(const char* which,
                                             const Eigen::VectorXd& means,
                                             const Eigen::VectorXd& norms) const {
    constexpr double tol = 1e-10;
    if (intercept_) {
        if (means.size() == 0 || (means.array().abs() > tol).any()) { return; }
    }
    if (normalize_) {
        if (norms.size() == 0 || ((norms.array() - 1.0).abs() > tol).any()) { return; }
    }
    log_warning(concat_msg(
        "the input matrix ", which, " was already ",
        (intercept_ && normalize_) ? "centered and unit-norm"
                                   : (intercept_ ? "centered" : "unit-norm"),
        " (every column within 1e-10) before this solver preprocessed it in "
        "place; the second transformation moves the data by rounding. If ",
        which, " was pre-scaled, construct the solver with normalize = false "
        "and intercept = false (run as constructed); if a previous solver "
        "preprocessed it, call restore() on that solver first."));
}


void TSolverBase::update_dummy_tracking() {
    dummies_at_step_.push_back(count_active_dummies_);
}


void TSolverBase::initialize_inactives() {
    inactives_.clear();
    std::size_t p_tot = p_original_ + num_dummies_;
    inactives_.reserve(p_tot - dropped_indices_.size());
    constexpr std::size_t HASH_THRESHOLD{10};

    if (dropped_indices_.size() < HASH_THRESHOLD) {
        for (std::size_t j = 0; j < p_tot; ++j) {
            if (std::find(dropped_indices_.begin(), dropped_indices_.end(), j) ==
                dropped_indices_.end())
                inactives_.push_back(j);
        }
    } else {
        std::unordered_set<std::size_t> dropped_set(
            dropped_indices_.begin(), dropped_indices_.end());
        for (std::size_t j = 0; j < p_tot; ++j) {
            if (dropped_set.find(j) == dropped_set.end())
                inactives_.push_back(j);
        }
    }
}


void TSolverBase::update_inactive_set() {
    if (!any_dropped_) return;

    inactives_.clear();
    std::unordered_set<std::size_t> active_set(actives_.begin(), actives_.end());
    std::unordered_set<std::size_t> dropped_set(
        dropped_indices_.begin(), dropped_indices_.end());
    std::size_t p_tot = p_original_ + num_dummies_;

    // A serial O(p_tot) scan: the hash lookups never pay a fork-join.
    inactives_.reserve(p_tot);
    for (std::size_t j = 0; j < p_tot; ++j) {
        if (!active_set.contains(j) && !dropped_set.contains(j)) {
            inactives_.push_back(j);
        }
    }

    any_dropped_ = false;
}

// ============================================================================
// Beta Path Storage (sparse)
// ============================================================================

void TSolverBase::init_beta_path_storage() {
    clear_running_beta();
    betaPathSparse_.clear();
    betaPathSparse_.emplace_back();  // all-zero step 0
}


double TSolverBase::running_beta(std::size_t j) const {
    auto it = beta_pos_.find(j);
    return (it == beta_pos_.end()) ? 0.0 : beta_val_[it->second];
}


double& TSolverBase::running_beta_ref(std::size_t j) {
    auto it = beta_pos_.find(j);
    if (it != beta_pos_.end()) { return beta_val_[it->second]; }

    beta_pos_[j] = beta_idx_.size();
    beta_idx_.push_back(j);
    beta_val_.push_back(0.0);
    return beta_val_.back();
}


void TSolverBase::remove_running_beta(std::size_t j) {
    auto it = beta_pos_.find(j);
    if (it == beta_pos_.end()) { return; }

    // Swap-remove; fix the lookup of the entry moved into the freed slot.
    std::size_t slot = it->second;
    std::size_t last = beta_idx_.size() - 1;
    if (slot != last) {
        beta_idx_[slot] = beta_idx_[last];
        beta_val_[slot] = beta_val_[last];
        beta_pos_[beta_idx_[slot]] = slot;
    }
    beta_idx_.pop_back();
    beta_val_.pop_back();
    beta_pos_.erase(it);
}


void TSolverBase::clear_running_beta() {
    beta_idx_.clear();
    beta_val_.clear();
    beta_pos_.clear();
}


void TSolverBase::set_running_beta(const std::vector<std::size_t>& idx,
                                  const Eigen::Ref<const Eigen::VectorXd>& values) {
    clear_running_beta();
    beta_idx_ = idx;
    beta_val_.assign(values.data(), values.data() + values.size());
    beta_pos_.reserve(idx.size());
    for (std::size_t s = 0; s < idx.size(); ++s) {
        beta_pos_[idx[s]] = s;
    }
}


void TSolverBase::record_beta_step() {
    SparseBetaStep step;
    step.idx = beta_idx_;
    step.val = beta_val_;
    betaPathSparse_.push_back(std::move(step));
}


SparseBetaPath TSolverBase::make_scaled_sparse_path(double pre_divisor) const {
    SparseBetaPath out;
    out.p_total = p_original_ + num_dummies_;
    out.steps = betaPathSparse_;
    scale_sparse_path(out, pre_divisor);
    return out;
}


void TSolverBase::scale_sparse_path(SparseBetaPath& out, double pre_divisor) const {
    for (SparseBetaStep& step : out.steps) {
        for (std::size_t k = 0; k < step.idx.size(); ++k) {
            // Same operation order as the dense accessors: penalty rescale
            // first (x / 1.0 is bit-exact for the unpenalized case), then
            // de-normalization by the column norm.
            double v = step.val[k] / pre_divisor;
            if (normalize_) {
                std::size_t j = step.idx[k];
                if (j < p_original_) {
                    if (normsx_.size() > 0) {
                        v /= normsx_(static_cast<Eigen::Index>(j));
                    }
                } else if (normsd_.size() > 0) {
                    v /= normsd_(static_cast<Eigen::Index>(j - p_original_));
                }
            }
            step.val[k] = v;
        }
    }
}


// ============================================================================
// Correlation Utilities
// ============================================================================

void TSolverBase::initialize_correlations() {
    // setZero (not resize): entries of dropped columns are never written but
    // are serialized — leaving them uninitialized makes checkpoints
    // nondeterministic.
    correlations_.setZero(static_cast<Eigen::Index>(p_original_ + num_dummies_));
    [[maybe_unused]] const int nt = threads_for(static_cast<double>(X_->rows()) *
                              static_cast<double>(inactives_.size()));
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (std::size_t i = 0; i < inactives_.size(); ++i) {
        std::size_t j = inactives_[i];
        correlations_(static_cast<Eigen::Index>(j)) = get_column(j).dot(y_);
    }
}


std::pair<double, std::vector<std::size_t>>
TSolverBase::find_tied_max_correlations() const {
    double Cmax = 0.0;
    std::vector<std::size_t> tied;
    tied.reserve(10);

    for (std::size_t j : inactives_) {
        double abs_corr = std::abs(correlations_(static_cast<Eigen::Index>(j)));
        if (abs_corr > Cmax + eps_) {
            Cmax = abs_corr;
            tied.clear();
            tied.push_back(j);
        } else if (abs_corr >= Cmax - eps_) {
            tied.push_back(j);
        }
    }
    return {Cmax, tied};
}


std::pair<double, std::vector<std::size_t>>
TSolverBase::find_tied_max_correlations_all_non_dropped() const {
    double Cmax = 0.0;
    std::vector<std::size_t> tied;
    tied.reserve(10);
    std::size_t p_tot = p_original_ + num_dummies_;

    std::unordered_set<std::size_t> dropped_set(dropped_indices_.begin(),
                                                dropped_indices_.end());
    for (std::size_t j = 0; j < p_tot; ++j) {
        if (dropped_set.find(j) != dropped_set.end()) { continue; }

        double abs_corr = std::abs(correlations_(static_cast<Eigen::Index>(j)));
        if (abs_corr > Cmax + eps_) {
            Cmax = abs_corr;
            tied.clear();
            tied.push_back(j);
        } else if (abs_corr >= Cmax - eps_) {
            tied.push_back(j);
        }
    }
    return {Cmax, tied};
}


void TSolverBase::refresh_inactive_correlations() {
    [[maybe_unused]] const int nt = threads_for(static_cast<double>(X_->rows()) *
                              static_cast<double>(inactives_.size()));
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (std::size_t i = 0; i < inactives_.size(); ++i) {
        std::size_t j = inactives_[i];
        correlations_(static_cast<Eigen::Index>(j)) = get_column(j).dot(r_);
    }
}


void TSolverBase::refresh_all_correlations() {
    std::size_t p_tot = p_original_ + num_dummies_;
    std::unordered_set<std::size_t> dropped_set(dropped_indices_.begin(),
                                                dropped_indices_.end());
    [[maybe_unused]] const int nt = threads_for(static_cast<double>(X_->rows()) * static_cast<double>(p_tot));
    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (std::size_t j = 0; j < p_tot; ++j) {
        correlations_(static_cast<Eigen::Index>(j)) =
            dropped_set.contains(j) ? 0.0 : get_column(j).dot(r_);
    }
}

// ============================================================================
// Cholesky update/downdate
// ============================================================================

Eigen::MatrixXd TSolverBase::update_R(const Eigen::Ref<const Eigen::VectorXd>& xnew, double eps) {
    std::size_t m = actives_.size();
    double xtx = xnew.dot(xnew);

    if (R_.size() == 0 || m == 0) {
        Eigen::MatrixXd newR(1, 1);
        newR(0, 0) = std::sqrt(xtx);
        last_updateR_rank_ = 1;
        return newR;
    }

    Eigen::VectorXd cross_prod(m);
    for (std::size_t k = 0; k < m; ++k) {
        cross_prod(static_cast<Eigen::Index>(k)) = xnew.dot(get_column(actives_[k]));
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


Eigen::MatrixXd TSolverBase::downdate_R(const Eigen::Ref<const Eigen::MatrixXd>& R,
                                        std::size_t k,
                                        double eps
) {
    std::size_t p = R.rows();
    if (p == 1) { return Eigen::MatrixXd(); } // Dropping last variable

    // 1. Delete k-th row and k-th column
    Eigen::MatrixXd Rnew(R.rows(), R.cols() - 1);
    if (k > 0) {
        Rnew.leftCols(k) = R.leftCols(k);
    }
    if (k < static_cast<std::size_t>(R.cols()) - 1) {
        Rnew.rightCols(R.cols() - k - 1) = R.rightCols(R.cols() - k - 1);
    }

    // 2. Restore upper-triangular form via Givens rotations
    for (std::size_t i = k; i < p - 1; ++i) {
        if (i < static_cast<std::size_t>(Rnew.cols())) {
            double a = Rnew(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i));
            double b = Rnew(static_cast<Eigen::Index>(i + 1), static_cast<Eigen::Index>(i));
            double r = std::hypot(a, b);

            if (r > eps) {
                double c = a / r;
                double s = -b / r;
                for (std::size_t j = i; j < static_cast<std::size_t>(Rnew.cols()); ++j) {

                    double temp_i = Rnew(static_cast<Eigen::Index>(i),
                                         static_cast<Eigen::Index>(j));

                    double temp_ip1 = Rnew(static_cast<Eigen::Index>(i + 1),
                                           static_cast<Eigen::Index>(j));

                    Rnew(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                        c * temp_i - s * temp_ip1;

                    Rnew(static_cast<Eigen::Index>(i + 1), static_cast<Eigen::Index>(j)) =
                        s * temp_i + c * temp_ip1;
                }
            } else {
                // Prevent zeros on the diagonal
                Rnew(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i)) = eps;
            }
        }
    }

    // 3. Drop bottom row
    Rnew.conservativeResize(static_cast<Eigen::Index>(p) - 1, Rnew.cols());
    return Rnew;
}


// ============================================================================
// Triangular Solvers
// ============================================================================

Eigen::VectorXd TSolverBase::backsolve(
    const Eigen::Ref<const Eigen::MatrixXd>& R,
    const Eigen::Ref<const Eigen::VectorXd>& b
) {
    return R.triangularView<Eigen::Upper>().solve(b);
}


Eigen::VectorXd TSolverBase::backsolve_T(
    const Eigen::Ref<const Eigen::MatrixXd>& R,
    const Eigen::Ref<const Eigen::VectorXd>& b
) {
    return R.transpose().triangularView<Eigen::Lower>().solve(b);
}


// ============================================================================
// Tie Handling
// ============================================================================

void TSolverBase::prune_tied_dummies(std::vector<std::size_t>& new_vars,
                                    std::size_t T_stop,
                                    bool early_stop
) {
    if (!early_stop || T_stop == 0 || new_vars.size() <= 1)  return;

    // Check before subtracting: the unsigned difference would wrap if the
    // budget were already exhausted, silently disabling the pruning below.
    if (count_active_dummies_ >= T_stop) {
        throw std::logic_error(
            concat_msg(message_tag(), ": T_stop must exceed the number of active dummies. Got: T_stop = ",
                       T_stop, ", active dummies = ", count_active_dummies_));
    }
    std::size_t budget = T_stop - count_active_dummies_;

    std::vector<std::size_t> real_vars, dummy_vars;
    for (std::size_t j : new_vars) {
        (j >= dummy_start_idx_ ? dummy_vars : real_vars).push_back(j);
    }

    if (dummy_vars.size() > budget) {
        std::shuffle(dummy_vars.begin(), dummy_vars.end(), rng_);
        dummy_vars.resize(budget);
        new_vars = std::move(real_vars);
        new_vars.insert(new_vars.end(), dummy_vars.begin(), dummy_vars.end());
    }
}


void TSolverBase::apply_exchangeable_tie_break(std::vector<std::size_t>& new_vars) {
    if (exch_tie_alpha_ <= 0.0 || new_vars.empty()) { return; }

    // Top candidate among the step's proposed additions.
    std::size_t jstar = new_vars[0];
    double cmax = std::abs(correlations_(static_cast<Eigen::Index>(jstar)));
    for (std::size_t j : new_vars) {
        const double a = std::abs(correlations_(static_cast<Eigen::Index>(j)));
        if (a > cmax) { cmax = a; jstar = j; }
    }
    if (jstar >= dummy_start_idx_) { return; }  // dummy pick stays deterministic
    // A re-selected active variable is no new entry (TGP, TACGP, TMP, TNCGMP).
    if (std::find(actives_.begin(), actives_.end(), jstar) != actives_.end()) { return; }

    // Pairwise ranking-noise scale: the gap c_j* - c_k = (x_j* - x_k)^T r has
    // sd ~ ||x_j* -/+ x_k|| * ||r|| / sqrt(n) under exchangeability. The
    // sign-matched distance nj2 + nk2 - 2|dot| also covers anti-correlated
    // pairs (the |c| ranking is sign-blind).
    const Eigen::VectorXd xj = get_column(jstar);
    const double nj2 = xj.squaredNorm();
    const double sig = r_.norm() /
        std::sqrt(static_cast<double>(std::max<Eigen::Index>(r_.size(), 1)));

    std::vector<std::size_t> tie_set{jstar};
    for (std::size_t k : inactives_) {
        if (k == jstar || k >= dummy_start_idx_) { continue; }
        const auto xk = get_column(k);
        const double nk2   = xk.squaredNorm();
        const double dot   = xj.dot(xk);
        const double denom = std::sqrt(nj2 * nk2);
        if (denom <= eps_) { continue; }
        if (std::abs(dot) / denom < exch_tie_floor_) { continue; }
        const double band = exch_tie_alpha_ * sig *
            std::sqrt(std::max(0.0, nj2 + nk2 - 2.0 * std::abs(dot)));
        const double gap =
            cmax - std::abs(correlations_(static_cast<Eigen::Index>(k)));
        if (gap <= band) { tie_set.push_back(k); }
    }
    if (tie_set.size() <= 1) { return; }

    std::uniform_int_distribution<std::size_t> pick(0, tie_set.size() - 1);
    new_vars.assign(1, tie_set[pick(rng_)]);
}


// ============================================================================
// Getters and Diagnostics
// ============================================================================

Eigen::VectorXd TSolverBase::get_beta(int step) const {
    if (betaPathSparse_.empty()) {
        throw std::logic_error(
            concat_msg(message_tag(), ": get_beta(): no path is available.")
        );
    }
    // -1 reads the last step; another negative step is no step of the path
    std::size_t use_step = (step < 0) ? betaPathSparse_.size() - 1
                                      : static_cast<std::size_t>(step);
    if (step < -1 || use_step >= betaPathSparse_.size()) {
        throw std::out_of_range(
            concat_msg(message_tag(), ": get_beta(): step must be in [0, ", betaPathSparse_.size() - 1,
                      "]. Got: ", step)
        );
    }

    Eigen::VectorXd coef = Eigen::VectorXd::Zero(
        static_cast<Eigen::Index>(p_original_ + num_dummies_));
    const SparseBetaStep& s = betaPathSparse_[use_step];
    for (std::size_t k = 0; k < s.idx.size(); ++k) {
        coef(static_cast<Eigen::Index>(s.idx[k])) = s.val[k];
    }
    scale_coefficients(coef);
    return coef;
}


void TSolverBase::scale_coefficients(Eigen::VectorXd& coef) const {
    if (normalize_) {
        if (normsx_.size() > 0) coef.head(p_original_).array() /= normsx_.array();
        if (normsd_.size() > 0) coef.tail(num_dummies_).array() /= normsd_.array();
    }
}


double TSolverBase::get_intercept(int step) const {
    if (!intercept_) return 0.0;
    // get_beta() checks the step for every solver; its refusal names this method
    const auto renamed = [](const std::exception& e) {
        std::string text = e.what();
        const std::string from = ": get_beta(): ";
        if (const auto at = text.find(from); at != std::string::npos) {
            text.replace(at, from.size(), ": get_intercept(): ");
        }
        return text;
    };
    Eigen::VectorXd beta_orig;
    try {
        beta_orig = get_beta(step);
    } catch (const std::out_of_range& e) {
        throw std::out_of_range(renamed(e));
    } catch (const std::logic_error& e) {
        throw std::logic_error(renamed(e));
    }

    double intercept = mu_y_;
    if (meansx_.size() > 0) { intercept -= meansx_.dot(beta_orig.head(p_original_)); }
    if (meansd_.size() > 0) { intercept -= meansd_.dot(beta_orig.tail(num_dummies_)); }
    return intercept;
}


SparseBetaPath TSolverBase::get_beta_path() const {
    return make_scaled_sparse_path(1.0);
}


std::vector<double> TSolverBase::get_cp() const {
    std::vector<double> cp_out;
    if (RSS_.empty() || DoF_.empty()) return cp_out;

    // Derive n from serialized state so Cp is available on disconnected solvers
    std::size_t n = effective_n_ + intercept_dof();
    double resvar = fpc::quiet_nan();

    for (int i = static_cast<int>(RSS_.size()) - 1; i >= 0; --i) {
        if (DoF_[i] < n && RSS_[i] > 0) {
            resvar = RSS_[i] / static_cast<double>(n - DoF_[i]);
            break;
        }
    }

    if (!fpc::isfinite(resvar)) return std::vector<double>(
        RSS_.size(), fpc::quiet_nan());

    for (std::size_t k = 0; k < RSS_.size(); ++k) {
        cp_out.push_back((DoF_[k] < n && resvar > 0) ?
            (RSS_[k] / resvar - static_cast<double>(n) + 2.0 * static_cast<double>(DoF_[k])) :
            fpc::quiet_nan());
    }
    return cp_out;
}


std::vector<double> TSolverBase::get_cp(double sigma_hat_sq) const {
    std::vector<double> cp_out;
    cp_out.reserve(RSS_.size());

    // Derive n from serialized state so Cp is available on disconnected solvers
    std::size_t n = effective_n_ + intercept_dof();
    bool valid = fpc::isfinite(sigma_hat_sq) && sigma_hat_sq > 0;
    for (std::size_t k = 0; k < RSS_.size(); ++k) {
        cp_out.push_back((DoF_[k] < n && valid) ? (RSS_[k] / sigma_hat_sq -
            static_cast<double>(n) + 2.0 * static_cast<double>(DoF_[k])) :
            fpc::quiet_nan());
    }
    return cp_out;
}


std::vector<std::size_t> TSolverBase::get_active_predictor_indices() const {
    std::vector<std::size_t> res;
    res.reserve(actives_.size() - count_active_dummies_);
    for (std::size_t j : actives_) if (j < dummy_start_idx_) res.push_back(j);
    return res;
}


std::vector<std::size_t> TSolverBase::get_active_dummy_indices() const {
    std::vector<std::size_t> res;
    res.reserve(count_active_dummies_);
    for (std::size_t j : actives_) if (j >= dummy_start_idx_) res.push_back(j);
    return res;
}


std::size_t TSolverBase::get_memory_bytes() const noexcept {
    using solver_utils::memory_bytes::bytes_of;

    // X_ and D_ view the caller's buffers (borrowed); y_ is an own copy
    std::size_t bytes = bytes_of(y_) + bytes_of(r_) + bytes_of(correlations_) + bytes_of(R_);

    // Sparse path and the running coefficients
    bytes += bytes_of(betaPathSparse_, [](const SparseBetaStep& step) noexcept {
        return bytes_of(step.idx) + bytes_of(step.val);
    });
    bytes += bytes_of(beta_idx_) + bytes_of(beta_val_) + bytes_of(beta_pos_);

    // Diagnostics, index sets, dummy tracking
    bytes += bytes_of(RSS_) + bytes_of(R2_) + bytes_of(DoF_) + bytes_of(actions_) +
             bytes_of(warnings_);
    bytes += bytes_of(actives_) + bytes_of(inactives_) + bytes_of(dropped_indices_) +
             bytes_of(dummies_at_step_);

    // Writer statistics (empty for readers)
    bytes += bytes_of(meansx_) + bytes_of(normsx_) + bytes_of(meansd_) + bytes_of(normsd_);
    return bytes;
}

// ============================================================================
// Logging & Profiling
// ============================================================================


void TSolverBase::log_msg(const std::string& msg) const { if (verbose_) TREX_INFO(msg); }

void TSolverBase::log_warning(const std::string& msg) const {
    // Warnings are user-relevant (dropped columns, collinear rejections):
    // record for programmatic retrieval and print unconditionally.
    warnings_.push_back(msg);
    TREX_WARN(message_tag() + ": " + msg);
}

void TSolverBase::log_info(const std::string& msg) const { log_msg("[Info] " + msg); }


// ============================================================================
// Serialization
// ============================================================================

void TSolverBase::validate_connected() const {
    if (gave_back_) {
        throw std::logic_error(
            concat_msg(message_tag(), ": execute_step(): restore() gave X and D back, and the state of the solver "
                       "fits them standardized. Construct a new solver, or reconnect() it to matrices in that state.")
        );
    }
    if (!is_connected_ || !X_.has_value()) {
        throw std::logic_error(
            concat_msg(message_tag(), ": the solver is not connected to a design matrix. Call reconnect().")
        );
    }

    if (num_dummies_ > 0 && !D_.has_value()) {
        throw std::logic_error(
            concat_msg(message_tag(), ": the solver is not connected to a dummy matrix. Call reconnect().")
        );
    }
    // The sparse path stores global indices bounded by construction; the
    // former dense-path row check has no equivalent invariant to validate.
}


void TSolverBase::reconnect(Eigen::Map<Eigen::MatrixXd>& X, Eigen::Map<Eigen::MatrixXd>& D) {
    // A writer writes X and D back through the stored views, so it rebinds only to the
    // matrices it holds. A rebind to other ones would write into them.
    const bool other_x = X_.has_value() && X.data() != X_->data();
    const bool other_d = num_dummies_ > 0 && D_.has_value() && D.data() != D_->data();
    if (holds_preprocessed_.value && (other_x || other_d)) {
        throw std::invalid_argument(
            concat_msg(
                message_tag(), ": reconnect(): the solver holds X and D preprocessed in place and "
                "writes them back through its views, so it rebinds only to the same matrices. restore() "
                "gives them back first."
            )
        );
    }
    if (static_cast<std::size_t>(X.cols()) != p_original_ || X.rows() == 0) {
        throw std::invalid_argument(
            concat_msg(
                message_tag(), ": reconnect(): X must have the ", p_original_,
                " columns of the saved state and at least one row. Got: ", X.rows(), " x ", X.cols()
            )
        );
    }
    if (static_cast<std::size_t>(D.cols()) != num_dummies_ || D.rows() != X.rows()) {
        throw std::invalid_argument(
            concat_msg(
                message_tag(), ": reconnect(): D must have the ", num_dummies_,
                " columns of the saved state and the rows of X. Got: ", D.rows(), " x ", D.cols()
            )
        );
    }
    // The response of the state fixes n; a solver without one (a wrapper) takes any n
    if (y_.size() > 0 && y_.size() != X.rows()) {
        throw std::invalid_argument(
            concat_msg(
                message_tag(), ": reconnect(): X must have one row per entry of the saved response. Got: ",
                X.rows(), " rows and ", y_.size(), " entries."
            )
        );
    }

    // Re-bind the views in place (Eigen::Map has no sane copy assignment)
    X_.emplace(X);
    D_.emplace(D);
    is_connected_ = true;
    gave_back_ = false;   // the caller vouches for the state of the new matrices
    log_info(
        concat_msg("[", solver_type_to_string(), "] reconnect successful: Unified space ready.")
    );
}

bool TSolverBase::is_preprocessed_like(const TSolverBase& other) const noexcept {
    // Equal up to a relative 1e-12, because a thread count may change the order of a sum
    const auto close = [](const Eigen::VectorXd& a, const Eigen::VectorXd& b) {
        if (a.size() != b.size()) { return false; }
        for (Eigen::Index i = 0; i < a.size(); ++i) {
            const double scale = std::max({1.0, std::abs(a[i]), std::abs(b[i])});
            if (!(std::abs(a[i] - b[i]) <= 1e-12 * scale)) { return false; }
        }
        return true;
    };
    return normalize_ == other.normalize_ && intercept_ == other.intercept_ &&
           precentered_ == other.precentered_ && scaling_mode_ == other.scaling_mode_ &&
           p_original_ == other.p_original_ && num_dummies_ == other.num_dummies_ &&
           close(meansx_, other.meansx_) && close(normsx_, other.normsx_) &&
           close(meansd_, other.meansd_) && close(normsd_, other.normsd_);
}

// ============================================================================
} /* End of namespace trex::tsolvers::ad */
// ============================================================================
