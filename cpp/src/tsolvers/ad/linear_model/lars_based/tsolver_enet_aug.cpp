// ============================================================================
// tsolver_enet_aug.cpp
// ============================================================================
/**
 * @file tsolver_enet_aug.cpp
 *
 * @brief Implementation of TSolverENETAug: thin wrapper around TSolverLASSO
 * on a data-augmented system encoding the EN ridge penalty.
 */
// ============================================================================

// std includes
#include <cmath>
#include <fstream>
#include <stdexcept>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet_aug.hpp>
#include <tsolvers/ad/solver_utils/memory_bytes.hpp>

// ============================================================================

namespace trex::tsolvers::ad::linear_model::lars_based {

// ============================================================================
// Alias
// ============================================================================
namespace {
using MapMatXd = Eigen::Map<Eigen::MatrixXd>;
using MapVecXd = Eigen::Map<Eigen::VectorXd>;
} // anonymous namespace

// ============================================================================
// Static helpers
// ============================================================================

Eigen::MatrixXd TSolverENETAug::build_X_aug(
    const MapMatXd& X,
    std::size_t p,
    std::size_t L,
    double d1,
    double d2)
{
    const auto n     = static_cast<Eigen::Index>(X.rows());
    const auto p_idx = static_cast<Eigen::Index>(p);
    const auto L_idx = static_cast<Eigen::Index>(L);

    // d2 * [ X      ]   (n rows: data)
    //      [ d1·Ip  ]   (p rows: X ridge block)
    //      [ 0      ]   (L rows: D-ridge placeholder)
    //
    // The ridge diagonal entry is the FIXED constant d2*d1 (= d2*sqrt(lambda2)),
    // matching the R original (lm_dummy.R: diag(sqrt(lambda_2_lars))). The
    // subsequent scale() of the augmented matrix (applied by the inner solver,
    // see the constructor) re-normalises every column, so the data-to-ridge
    // balance is governed solely by the column mass of X (z-scored => n-1) vs
    // lambda2, exactly as in the reference implementation.
    Eigen::MatrixXd X_aug = Eigen::MatrixXd::Zero(n + p_idx + L_idx, p_idx);
    X_aug.topRows(n) = d2 * X;
    for (Eigen::Index j = 0; j < p_idx; ++j) {
        X_aug(n + j, j) = d2 * d1;
    }
    return X_aug;
}

// ----------------------------------------------------------------------------

Eigen::MatrixXd TSolverENETAug::build_D_aug(
    const MapMatXd& D,
    std::size_t p,
    std::size_t L,
    double d1,
    double d2)
{
    const auto n     = static_cast<Eigen::Index>(D.rows());
    const auto p_idx = static_cast<Eigen::Index>(p);
    const auto L_idx = static_cast<Eigen::Index>(L);

    // d2 * [ D      ]   (n rows: data)
    //      [ 0      ]   (p rows: X-ridge placeholder)
    //      [ d1·IL  ]   (L rows: D ridge block)
    //
    // Fixed ridge diagonal entry d2*d1 (see build_X_aug), matching the R original.
    Eigen::MatrixXd D_aug = Eigen::MatrixXd::Zero(n + p_idx + L_idx, L_idx);
    D_aug.topRows(n) = d2 * D;
    for (Eigen::Index j = 0; j < L_idx; ++j) {
        D_aug(n + p_idx + j, j) = d2 * d1;
    }
    return D_aug;
}

// ----------------------------------------------------------------------------

Eigen::VectorXd TSolverENETAug::build_y_aug(
    const MapVecXd& y,
    std::size_t pL)
{
    const auto n      = static_cast<Eigen::Index>(y.size());
    const auto pL_idx = static_cast<Eigen::Index>(pL);
    Eigen::VectorXd y_aug(n + pL_idx);
    y_aug.head(n).array()     = y.array();
    y_aug.tail(pL_idx).setZero();
    return y_aug;
}

// ----------------------------------------------------------------------------

void TSolverENETAug::build_maps() {
    X_aug_map_ = std::make_unique<MapMatXd>(
        X_aug_owned_.data(), X_aug_owned_.rows(), X_aug_owned_.cols());
    D_aug_map_ = std::make_unique<MapMatXd>(
        D_aug_owned_.data(), D_aug_owned_.rows(), D_aug_owned_.cols());
    y_aug_map_ = std::make_unique<MapVecXd>(
        y_aug_owned_.data(), y_aug_owned_.size());
}

void TSolverENETAug::build_inner_solver(bool normalize, bool intercept, bool precentered,
                                       bool verbose, TSolverScalingMode scaling_mode,
                                       long long tie_seed, int n_threads) {
    TSolverOptions inner;
    inner.normalize    = normalize;
    inner.intercept    = intercept;
    inner.precentered  = precentered;
    inner.verbose      = verbose;
    inner.scaling_mode = scaling_mode;
    inner.tol          = eps_;
    inner.tie_seed     = tie_seed;
    inner.n_threads    = n_threads;
    if (use_lars_inner_) {
        // Pure-LARS inner solver: never drops variables (matches R type="lar").
        inner_ = std::make_unique<TSolverLARS>(
            *X_aug_map_, *D_aug_map_, *y_aug_map_, inner);
    } else {
        // Default LARS-LASSO inner solver: can drop variables on sign change.
        inner_ = std::make_unique<TSolverLASSO>(
            *X_aug_map_, *D_aug_map_, *y_aug_map_, inner);
    }
}

// ============================================================================
// Constructor
// ============================================================================

TSolverENETAug::TSolverENETAug(
    MapMatXd& X,
    MapMatXd& D,
    MapVecXd& y,
    const TSolverOptions& options
) {
    // TSolverOptions fields consumed here.
    const double      lambda2        = options.lambda2;
    const bool        normalize      = options.normalize;
    const bool        intercept      = options.intercept;
    const bool        precentered    = options.precentered;
    const bool        verbose        = options.verbose;
    const TSolverScalingMode scaling_mode   = options.scaling_mode;
    const bool        use_lars_inner = options.tenet_aug_use_lars;
    eps_ = options.tol;
    // The wrapper builds its base by hand: the budget is set here and on the inner solver
    n_threads_ = resolve_thread_budget(options.n_threads);
    if (lambda2 < 0.0) {
        throw std::invalid_argument("TSolverENETAug: lambda2 must be non-negative.");
    }
    lambda2_ = lambda2;
    use_lars_inner_ = use_lars_inner;
    const double d1 = std::sqrt(lambda2_);
    d2_ = 1.0 / std::sqrt(1.0 + lambda2_);

    const std::size_t p = static_cast<std::size_t>(X.cols());
    const std::size_t L = static_cast<std::size_t>(D.cols());

    // Populate the inherited static metadata so the base getters and the
    // synced diagnostics operate in the original (p + L) index space.
    p_original_ = p;
    num_dummies_ = L;
    dummy_start_idx_ = p;
    normalize_ = normalize;
    intercept_ = intercept;
    precentered_ = precentered;
    verbose_ = verbose;
    effective_n_ = static_cast<std::size_t>(X.rows()) - intercept_dof();

    // Inner-solver scaling configuration. Defaults to whatever the caller
    // requested (used only for the non-augmented lambda2 == 0 path, where the
    // external scaling of X/D must be respected).
    bool inner_normalize       = normalize;
    bool inner_intercept       = intercept;
    bool inner_precentered     = precentered;
    TSolverScalingMode inner_scaling  = scaling_mode;

    if (lambda2_ == 0.0) {
        // lambda2 = 0: no ridge penalty.  TENETAug collapses to TLASSO on
        // the original data — no augmentation rows, d2_ = 1.0 (already set).
        // Using the augmented (n+p+L)-row system here would inflate
        // effective_n_ from n to n+p+L, giving wrong max_actives/loop limits.
        X_aug_owned_ = Eigen::MatrixXd(X);
        D_aug_owned_ = Eigen::MatrixXd(D);
        y_aug_owned_ = Eigen::VectorXd(y);
    } else {
        // lambda2 > 0: build the augmented system d2 * [X; d1·I], d2 * [D; d1·I].
        X_aug_owned_ = build_X_aug(X, p, L, d1, d2_);
        D_aug_owned_ = build_D_aug(D, p, L, d1, d2_);
        y_aug_owned_ = build_y_aug(y, p + L);

        // Run the inner TLASSO on the augmented system EXACTLY as the reference
        // augmented-LASSO recipe (R Demo_06b_enet_comparison.R `lasso_star`):
        //     Xstar = d2 * rbind(X, d1·I);  ystar = c(y, 0)
        //     lars(Xstar, ystar, normalize = FALSE, intercept = FALSE)
        //     beta  = lasso_star$beta / d2
        // => normalize=false, intercept=false.  This was VERIFIED in
        // demo_ts_13_tenet_aug_comparison: a plain TLASSO on these augmented
        // matrices (normalize=false) matches the Gram-based TSolverENET to
        // machine precision (max L2 < 1e-13) under BOTH L2 and z-score scaling,
        // whereas inner re-normalisation (normalize=true) makes the path diverge
        // from the reference. The augmented columns must be fed to the LASSO
        // as constructed; the caller is responsible for any external scaling of
        // X/D (and centering of y), exactly as in the 1.x versions.
        inner_normalize = false;
        inner_intercept = false;
        // The appended ridge rows are not centered: the augmented design
        // keeps its full row bound.
        inner_precentered = false;
        inner_scaling   = scaling_mode;
    }

    build_maps();
    build_inner_solver(inner_normalize, inner_intercept, inner_precentered, verbose,
                     inner_scaling, options.tie_seed, options.n_threads);
    sync_diagnostics_from_inner();
}

// ============================================================================
// Core interface delegation
// ============================================================================

void TSolverENETAug::execute_step(std::size_t T_stop, bool early_stop) {
    inner_->execute_step(T_stop, early_stop);
    sync_diagnostics_from_inner();
}


void TSolverENETAug::sync_diagnostics_from_inner() {
    if (!inner_) { return; }

    RSS_             = inner_->get_rss();
    R2_              = inner_->get_r2();
    DoF_             = inner_->get_dof();
    // For lambda2 > 0 the inner solver runs intercept-free on the augmented
    // system; the wrapper's model carries the intercept of the centered data
    // blocks (intercept or precentered), as the pathwise solvers count it.
    if (lambda2_ > 0.0 && intercept_dof() == 1) {
        for (std::size_t& dof : DoF_) { ++dof; }
    }
    actions_         = inner_->get_actions();
    actives_         = inner_->get_actives();
    inactives_       = inner_->get_inactives();
    dropped_indices_ = inner_->get_dropped_indices();
    r_               = inner_->get_residuals();
    currentStep_     = inner_->get_num_steps();
    count_active_dummies_ = inner_->get_active_dummy_indices().size();
    is_connected_    = inner_->is_connected();
    warnings_        = inner_->get_warnings();
}


double TSolverENETAug::get_intercept(int step) const {
    return inner_->get_intercept(step);
}

SparseBetaPath TSolverENETAug::get_beta_path() const {
    // Inner LASSO betas are in the augmented space (scaled by d2).
    // Divide by d2 (= multiply by 1/d2 = sqrt(1+lambda2)) to recover
    // original-scale coefficients, matching Demo_06b_enet_comparison.R:
    //   lasso_star_beta <- lasso_star$beta / d2
    SparseBetaPath sp = inner_->get_beta_path();
    for (SparseBetaStep& step : sp.steps) {
        for (double& v : step.val) { v /= d2_; }
    }
    return sp;
}

Eigen::VectorXd TSolverENETAug::get_beta(int step) const {
    return inner_->get_beta(step) / d2_;
}

// ============================================================================
// Memory report
// ============================================================================

std::size_t TSolverENETAug::get_memory_bytes() const noexcept {
    using solver_utils::memory_bytes::bytes_of;

    // Base part: the diagnostic mirror (X_, D_ are never connected here)
    std::size_t bytes = TSolverBase::get_memory_bytes() + bytes_of(X_aug_owned_) +
                        bytes_of(D_aug_owned_) + bytes_of(y_aug_owned_);

    // View objects and the inner solver: heap allocations of the wrapper
    if (X_aug_map_) { bytes += sizeof(MapMatXd); }
    if (D_aug_map_) { bytes += sizeof(MapMatXd); }
    if (y_aug_map_) { bytes += sizeof(MapVecXd); }
    if (inner_) {
        bytes += (use_lars_inner_ ? sizeof(TSolverLARS) : sizeof(TSolverLASSO)) +
                 inner_->get_memory_bytes();
    }
    return bytes;
}

// ============================================================================
// De-/Serialization
// ============================================================================

void TSolverENETAug::save(const std::string& filename) const { save_impl(*this, filename); }


TSolverENETAug TSolverENETAug::load(
    const std::string& filename,
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::MatrixXd>& D
) {
    TSolverENETAug solver;
    std::ifstream is(filename, std::ios::binary);
    if (!is.is_open()) {
        throw std::runtime_error(
            solver.concat_msg(solver.solver_type_to_string(),
                             ": load(): Cannot open '", filename, "'")
        );
    }
    cereal::PortableBinaryInputArchive iarchive(is);
    iarchive(solver);

    // The wrapper owns its augmented buffers; the passed maps are only
    // validated against the serialized dimensions (API parity with siblings).
    if (static_cast<std::size_t>(X.cols()) != solver.p_original_ ||
        static_cast<std::size_t>(D.cols()) != solver.num_dummies_) {
        throw std::runtime_error(
            solver.concat_msg(solver.solver_type_to_string(),
                             ": load(): X/D dimensions do not match serialized state.")
        );
    }
    return solver;
}

// ============================================================================
} // namespace trex::tsolvers::ad::linear_model::lars_based
// ============================================================================

// ============================================================================
// Cereal polymorphic registration
// ============================================================================
// Registered in this source and not in the header: every source that includes
// the header would otherwise compile the serialization code again. The
// bindings cover the archives included above, binary and portable binary.
CEREAL_REGISTER_DYNAMIC_INIT(trex_tenet_aug_solver)
// The name is the key of this class in saved files and stays as it was written.
CEREAL_REGISTER_TYPE_WITH_NAME(trex::tsolvers::ad::linear_model::lars_based::TSolverENETAug,
                               "trex::tsolvers::ad::linear_model::lars_based::TENETAug_Solver")
CEREAL_REGISTER_POLYMORPHIC_RELATION(trex::tsolvers::ad::TSolverBase,
                                     trex::tsolvers::ad::linear_model::lars_based::TSolverENETAug)
