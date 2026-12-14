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
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <vector>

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
    const Eigen::Ref<const Eigen::MatrixXd>& X,
    std::size_t p,
    std::size_t L,
    double d1,
    double d2)
{
    const auto n     = static_cast<Eigen::Index>(X.rows());
    const auto p_idx = static_cast<Eigen::Index>(p);
    const auto L_idx = static_cast<Eigen::Index>(L);

    // d2 * [X; d1·Ip; 0_L] (data, X ridge block, D-ridge placeholder) with the fixed ridge entry d2*d1 of
    // Zou and Hastie. The augmented columns are not rescaled, so the data-to-ridge balance follows the
    // squared column norm of the standardized X (1 under L2, n - 1 under ZSCORE) against lambda2, as in
    // TSolverENET.
    Eigen::MatrixXd X_aug = Eigen::MatrixXd::Zero(n + p_idx + L_idx, p_idx);
    X_aug.topRows(n) = d2 * X;
    for (Eigen::Index j = 0; j < p_idx; ++j) {
        X_aug(n + j, j) = d2 * d1;
    }
    return X_aug;
}

// ----------------------------------------------------------------------------

Eigen::MatrixXd TSolverENETAug::build_D_aug(
    const Eigen::Ref<const Eigen::MatrixXd>& D,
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
    // Fixed ridge diagonal entry d2*d1 (see build_X_aug).
    Eigen::MatrixXd D_aug = Eigen::MatrixXd::Zero(n + p_idx + L_idx, L_idx);
    D_aug.topRows(n) = d2 * D;
    for (Eigen::Index j = 0; j < L_idx; ++j) {
        D_aug(n + p_idx + j, j) = d2 * d1;
    }
    return D_aug;
}

// ----------------------------------------------------------------------------

Eigen::VectorXd TSolverENETAug::build_y_aug(
    const Eigen::Ref<const Eigen::VectorXd>& y,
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

void TSolverENETAug::build_inner_solver(bool verbose, TSolverScalingMode scaling_mode, long long tie_seed,
                                        int n_threads) {
    // A reader on the augmented system; it counts the intercept of the centered data blocks itself
    TSolverOptions inner;
    inner.normalize    = false;
    inner.intercept    = false;
    inner.precentered  = intercept_dof() == 1;
    inner.verbose      = verbose;
    inner.scaling_mode = scaling_mode;
    inner.tol          = eps_;
    inner.tie_seed     = tie_seed;
    inner.n_threads    = n_threads;
    if (use_lars_inner_) {
        // Pure-LARS inner solver: never drops variables (matches R type="lar").
        inner_.reset(new TSolverLARS(*X_aug_map_, *D_aug_map_, *y_aug_map_, inner,
                                     SolverTypeLarsBased::TLARS, dropped_indices_));
    } else {
        // Default LARS-LASSO inner solver: can drop variables on sign change.
        inner_.reset(new TSolverLASSO(*X_aug_map_, *D_aug_map_, *y_aug_map_, inner, dropped_indices_));
    }
    // The inner solver speaks under the tag of this solver
    hand_over_message_tag(*inner_, solver_type_to_string());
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
    const bool        use_lars_inner = options.tenet_aug_use_lars;
    eps_ = options.tol;
    // The wrapper builds its base by hand: the budget is set here and on the inner solver
    n_threads_ = resolve_thread_budget(options.n_threads, kSharedCheckOwner);
    if (!(lambda2 >= 0.0)) {
        throw std::invalid_argument("TENETAug: lambda2 must be >= 0. Got: " + ::trex::utils::text::number(lambda2));
    }
    if (X.rows() != y.size()) {
        throw std::invalid_argument(concat_msg("T-solver: y must have one entry per row of X. Got: ", y.size(),
                                               " entries and ", X.rows(), " rows."));
    }
    if (D.rows() != X.rows()) {
        throw std::invalid_argument(concat_msg("T-solver: D must have the rows of X. Got: ", D.rows(),
                                               " rows of D and ", X.rows(), " rows of X."));
    }
    if (X.rows() == 1 && options.intercept) {
        throw std::invalid_argument("T-solver: cannot fit intercept with only one sample.");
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
    normalize_ = options.normalize;
    intercept_ = options.intercept;
    precentered_ = options.precentered;
    verbose_ = options.verbose;
    scaling_mode_ = options.scaling_mode;
    effective_n_ = static_cast<std::size_t>(X.rows()) - intercept_dof();

    // Own copies, standardized by the routine and in the order of TSolverENET, as n-row
    // Eigen matrices: their packet layout makes them equal to the twin's in-place result
    // to the bit. Without a flag no copy is needed, because nothing is computed. The
    // caller's data stay untouched, so no already-preprocessed warning.
    const bool standardize = normalize_ || intercept_;
    Eigen::MatrixXd X_std;
    Eigen::MatrixXd D_std;
    Eigen::VectorXd y_std;
    if (standardize) {
        X_std = X;
        D_std = D;
        y_std = y;
        standardize_blocks(X_std, D_std, y_std, false);
    }
    const Eigen::Ref<const Eigen::MatrixXd> Xs = standardize ? Eigen::Ref<const Eigen::MatrixXd>(X_std)
                                                             : Eigen::Ref<const Eigen::MatrixXd>(X);
    const Eigen::Ref<const Eigen::MatrixXd> Ds = standardize ? Eigen::Ref<const Eigen::MatrixXd>(D_std)
                                                             : Eigen::Ref<const Eigen::MatrixXd>(D);
    const Eigen::Ref<const Eigen::VectorXd> ys = standardize ? Eigen::Ref<const Eigen::VectorXd>(y_std)
                                                             : Eigen::Ref<const Eigen::VectorXd>(y);

    if (lambda2_ == 0.0) {
        // lambda2 = 0: no ridge rows. The system is the n-row copy, as TSolverENET collapses
        // to T-LASSO; ridge rows of zeros would raise the row bound from n to n + p + L.
        if (standardize) {
            X_aug_owned_ = std::move(X_std);
            D_aug_owned_ = std::move(D_std);
            y_aug_owned_ = std::move(y_std);
        } else {
            X_aug_owned_ = X;
            D_aug_owned_ = D;
            y_aug_owned_ = y;
        }
    } else {
        // lambda2 > 0: the system d2 * [X; d1·I], d2 * [D; d1·I] of the standardized copies,
        // run as constructed (no rescaling of the augmented columns, the recipe
        // lars(d2 * rbind(X, d1·I), c(y, 0), normalize = FALSE, intercept = FALSE), beta / d2).
        X_aug_owned_ = build_X_aug(Xs, p, L, d1, d2_);
        D_aug_owned_ = build_D_aug(Ds, p, L, d1, d2_);
        y_aug_owned_ = build_y_aug(ys, p + L);
    }

    build_maps();
    build_inner_solver(options.verbose, options.scaling_mode, options.tie_seed, options.n_threads);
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
    // The steps converted before stay, only the new ones are converted
    take_mirror(mirror_of(*inner_, lambda2_, RSS_, R2_, dropped_indices_, warnings_, inner_warnings_taken_));
}


void TSolverENETAug::append_data_row_statistics(const TSolverLARS& inner, double lambda2, std::vector<double>& rss,
                                                std::vector<double>& r2) {
    const std::vector<double>& rss_aug = inner.get_rss();
    const std::vector<double>& r2_aug = inner.get_r2();
    const std::vector<SparseBetaStep>& path = inner.betaPathSparse_;
    const std::size_t steps = std::min({rss_aug.size(), r2_aug.size(), path.size()});
    if (rss.size() != r2.size() || rss.size() > steps) {
        rss.clear();
        r2.clear();
    }
    // The ridge rows hold d2 d1 theta, whose squared norm is lambda2 / (1 + lambda2) ||theta||^2
    const double ridge_weight = lambda2 / (1.0 + lambda2);
    for (std::size_t k = rss.size(); k < steps; ++k) {
        if (lambda2 == 0.0) {
            rss.push_back(rss_aug[k]);
            r2.push_back(r2_aug[k]);
            continue;
        }
        double theta_sq = 0.0;
        for (double v : path[k].val) { theta_sq += v * v; }
        const double rss_k = std::max(rss_aug[k] - ridge_weight * theta_sq, 0.0);
        rss.push_back(rss_k);
        // R^2 as TSolverENET records it, 0 at the all-zero start
        r2.push_back(k == 0 ? r2_aug[0] : 1.0 - rss_k / rss[0]);
    }
}


TSolverENETAug::InnerMirror TSolverENETAug::mirror_of(const TSolverLARS& inner, double lambda2,
                                                      std::vector<double> rss, std::vector<double> r2,
                                                      std::vector<std::size_t> dropped,
                                                      std::vector<std::string> warnings,
                                                      std::size_t warnings_taken) {
    InnerMirror m;
    m.rss = std::move(rss);
    m.r2 = std::move(r2);
    append_data_row_statistics(inner, lambda2, m.rss, m.r2);
    m.dof = inner.get_dof();
    m.actions = inner.get_actions();
    m.actives = inner.get_actives();
    m.inactives = inner.get_inactives();
    // The wrapper's drop set first (the inner solver starts with it), then the inner rejections
    m.dropped = std::move(dropped);
    for (std::size_t j : inner.get_dropped_indices()) {
        if (std::find(m.dropped.begin(), m.dropped.end(), j) == m.dropped.end()) { m.dropped.push_back(j); }
    }
    m.residuals = inner.get_residuals();
    m.steps = inner.get_num_steps();
    m.active_dummies = inner.get_active_dummy_indices().size();
    m.connected = inner.is_connected();
    // The wrapper's warnings, then the inner warnings not merged yet
    m.warnings = std::move(warnings);
    const std::vector<std::string>& inner_warnings = inner.get_warnings();
    const std::size_t from = std::min(warnings_taken, inner_warnings.size());
    m.warnings.insert(m.warnings.end(), inner_warnings.begin() + static_cast<std::ptrdiff_t>(from),
                      inner_warnings.end());
    m.warnings_taken = inner_warnings.size();
    return m;
}


void TSolverENETAug::take_mirror(InnerMirror&& mirror) noexcept {
    RSS_ = std::move(mirror.rss);
    R2_ = std::move(mirror.r2);
    DoF_ = std::move(mirror.dof);
    actions_ = std::move(mirror.actions);
    actives_ = std::move(mirror.actives);
    inactives_ = std::move(mirror.inactives);
    dropped_indices_ = std::move(mirror.dropped);
    r_ = std::move(mirror.residuals);
    currentStep_ = mirror.steps;
    count_active_dummies_ = mirror.active_dummies;
    is_connected_ = mirror.connected;
    warnings_ = std::move(mirror.warnings);
    inner_warnings_taken_ = mirror.warnings_taken;
}


double TSolverENETAug::get_intercept(int step) const {
    // mean(y) - means' beta with the wrapper's statistics, over get_beta() below
    return TSolverBase::get_intercept(step);
}

const std::vector<double>& TSolverENETAug::get_lambda() const noexcept {
    static const std::vector<double> kNoKnots;
    return inner_ ? inner_->get_lambda() : kNoKnots;
}

double TSolverENETAug::get_alpha() const {
    // No lambda1 before the first step
    if (!inner_ || inner_->get_num_steps() == 0) { return 1.0; }

    // Current lambda1: the level of the inner active set on the inner residual (r_ mirrors it)
    const std::vector<std::size_t>& actives = inner_->get_actives();
    const std::vector<std::size_t>& cols = actives.empty() ? inner_->get_inactives() : actives;
    double lambda1 = 0.0;
    for (std::size_t j : cols) {
        const auto jj = static_cast<Eigen::Index>(j);
        const double c = (j < p_original_) ? X_aug_owned_.col(jj).dot(r_)
                                           : D_aug_owned_.col(jj - static_cast<Eigen::Index>(p_original_)).dot(r_);
        lambda1 = std::max(lambda1, std::abs(c));
    }
    const double total = lambda1 + lambda2_;
    // Guard against division by zero (both penalties zero = no regularization)
    if (total < eps_) { return 1.0; }
    return lambda1 / total;
}

SparseBetaPath TSolverENETAug::get_beta_path() const {
    // Inner LASSO betas are in the augmented space (scaled by d2). Each value is divided
    // by d2 (= multiplied by sqrt(1+lambda2)), then by its column scale under normalize,
    // as TSolverENET does; a division keeps the bits the screening selector reads.
    SparseBetaPath sp = inner_->get_beta_path();
    scale_sparse_path(sp, d2_);
    return sp;
}

Eigen::VectorXd TSolverENETAug::get_beta(int step) const {
    Eigen::VectorXd coef = inner_->get_beta(step) / d2_;
    scale_coefficients(coef);
    return coef;
}

// ============================================================================
// Memory report
// ============================================================================

std::size_t TSolverENETAug::get_memory_bytes() const noexcept {
    using solver_utils::memory_bytes::bytes_of;

    // Base part: the diagnostic mirror and the statistics (X_ and D_ only view the caller's data)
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
            solver.concat_msg(solver.message_tag(),
                             ": load(): cannot open '", filename, "' for reading.")
        );
    }
    trex::utils::serialization::load_checked(
        is, solver.concat_msg(solver.message_tag(), ": load() of '", filename, "'"),
        [&solver](auto& archive) { archive(solver); });

    // The wrapper owns its augmented buffers; the passed maps are only
    // validated against the serialized dimensions (API parity with siblings).
    if (static_cast<std::size_t>(X.cols()) != solver.p_original_ ||
        static_cast<std::size_t>(D.cols()) != solver.num_dummies_) {
        throw std::invalid_argument(
            solver.concat_msg(solver.message_tag(),
                             ": load(): X and D must have the ", solver.p_original_, " and ",
                              solver.num_dummies_, " columns of the saved state. Got: ", X.cols(), " and ",
                              D.cols())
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
