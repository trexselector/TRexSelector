// ============================================================================
// tsolver_ienet_aug.cpp
// ============================================================================
/**
 * @file tsolver_ienet_aug.cpp
 *
 * @brief Implementation of TSolverIENETAug: thin wrapper around
 * TSolverLASSO / TSolverLARS on a group-informed row-augmented system
 * encoding the Informed Elastic Net (IEN) penalty.
 */
// ============================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <stdexcept>
#include <vector>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_ienet_aug.hpp>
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

Eigen::MatrixXd TSolverIENETAug::build_group_block(
    const Eigen::VectorXi& groups,
    std::size_t M,
    double lambda2)
{
    const auto p     = groups.size();
    const auto M_idx = static_cast<Eigen::Index>(M);
    const double sqrt_l2 = std::sqrt(lambda2);

    // Group sizes p_m.
    Eigen::VectorXd sizes = Eigen::VectorXd::Zero(M_idx);
    for (Eigen::Index j = 0; j < p; ++j) {
        sizes(groups(j)) += 1.0;
    }

    // B(m, j) = sqrt(lambda2) / sqrt(p_m) on group-m columns
    // (Theorem 1, Machkour et al., CAMSAP 2023; R lm_dummy.R:
    //  sqrt(l2) * (1/sqrt(cluster_sizes)) * IEN_cl_id_vectors).
    Eigen::MatrixXd B = Eigen::MatrixXd::Zero(M_idx, p);
    for (Eigen::Index j = 0; j < p; ++j) {
        const Eigen::Index m = groups(j);
        B(m, j) = sqrt_l2 / std::sqrt(sizes(m));
    }
    return B;
}

// ----------------------------------------------------------------------------

void TSolverIENETAug::build_maps() {
    X_aug_map_ = std::make_unique<MapMatXd>(
        X_aug_owned_.data(), X_aug_owned_.rows(), X_aug_owned_.cols());
    D_aug_map_ = std::make_unique<MapMatXd>(
        D_aug_owned_.data(), D_aug_owned_.rows(), D_aug_owned_.cols());
    y_aug_map_ = std::make_unique<MapVecXd>(
        y_aug_owned_.data(), y_aug_owned_.size());
}

void TSolverIENETAug::build_inner_solver(bool verbose, TSolverScalingMode scaling_mode, long long tie_seed,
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

TSolverIENETAug::TSolverIENETAug(
    MapMatXd& X,
    MapMatXd& D,
    MapVecXd& y,
    const Eigen::VectorXi& groups,
    const TSolverOptions& options
) {
    // TSolverOptions fields consumed here.
    const double      lambda2        = options.lambda2;
    const bool        use_lars_inner = options.tenet_aug_use_lars;
    eps_ = options.tol;
    // The wrapper builds its base by hand: the budget is set here and on the inner solver
    n_threads_ = resolve_thread_budget(options.n_threads, kSharedCheckOwner);
    if (!(lambda2 >= 0.0)) {
        throw std::invalid_argument("TIENETAug: lambda2 must be >= 0. Got: " + ::trex::utils::text::number(lambda2));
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

    const std::size_t p = static_cast<std::size_t>(X.cols());
    const std::size_t L = static_cast<std::size_t>(D.cols());

    // ---- Validate the group structure --------------------------------------
    if (static_cast<std::size_t>(groups.size()) != p) {
        throw std::invalid_argument(
            "TIENETAug: groups must have one entry per predictor. Got: " +
            std::to_string(groups.size()) + " entries and p = " + std::to_string(p));
    }
    Eigen::Index max_id = -1;
    for (Eigen::Index j = 0; j < groups.size(); ++j) {
        if (groups(j) < 0) {
            throw std::invalid_argument(
                "TIENETAug: the group ids must run from 0 to M - 1 without gaps. Got: id = " +
                std::to_string(groups(j)));
        }
        if (groups(j) > max_id) { max_id = groups(j); }
    }
    const std::size_t M = static_cast<std::size_t>(max_id + 1);
    {
        std::vector<bool> seen(M, false);
        for (Eigen::Index j = 0; j < groups.size(); ++j) {
            seen[static_cast<std::size_t>(groups(j))] = true;
        }
        for (std::size_t m = 0; m < M; ++m) {
            if (!seen[m]) {
                throw std::invalid_argument(
                    "TIENETAug: the group ids must run from 0 to M - 1 without gaps. The id " +
                    std::to_string(m) + " is missing.");
            }
        }
    }

    lambda2_        = lambda2;
    groups_         = groups;
    M_              = M;
    use_lars_inner_ = use_lars_inner;

    // Populate the inherited static metadata so the base getters and the
    // synced diagnostics operate in the original (p + L) index space.
    p_original_      = p;
    num_dummies_     = L;
    dummy_start_idx_ = p;
    normalize_       = options.normalize;
    intercept_       = options.intercept;
    precentered_     = options.precentered;
    verbose_         = options.verbose;
    scaling_mode_    = options.scaling_mode;
    effective_n_     = static_cast<std::size_t>(X.rows()) - intercept_dof();

    // The T-Rex+GVS dummy convention: D consists of L/p layers of p
    // columns, dummy column j of each layer sharing variable j's group,
    // so the group-ridge block B tiles once per layer.
    if (lambda2_ > 0.0 && L % p != 0) {
        throw std::invalid_argument(
            "TIENETAug: the number of dummies must be a multiple of p, one group-aligned dummy layer "
            "per p columns. Got: L = " + std::to_string(L) + ", p = " + std::to_string(p));
    }

    // Own n-row copies of the data blocks, standardized by the routine and in the order of TSolverIENET,
    // equal the twin's in-place result to the bit (Eigen packet layout). The group-ridge rows follow, and
    // the augmented columns are never rescaled or centered (the file doc gives the deviation from R).
    // The caller's data stay untouched, so no already-preprocessed warning.
    Eigen::MatrixXd X_data = X;
    Eigen::MatrixXd D_data = D;
    Eigen::VectorXd y_data = y;
    if (normalize_ || intercept_) { standardize_blocks(X_data, D_data, y_data, false); }

    if (lambda2_ == 0.0) {
        // lambda2 = 0: the group penalty vanishes. TIENETAug collapses to a
        // plain TLASSO / TLARS on the standardized copies, with no augmentation
        // rows (mirror of TSolverENETAug; the (n+M)-row system would raise the
        // row bound to n + M).
        X_aug_owned_ = std::move(X_data);
        D_aug_owned_ = std::move(D_data);
        y_aug_owned_ = std::move(y_data);
    } else {
        const std::size_t w = L / p;  // number of dummy layers

        const auto n     = static_cast<Eigen::Index>(X.rows());
        const auto p_idx = static_cast<Eigen::Index>(p);
        const auto L_idx = static_cast<Eigen::Index>(L);
        const auto M_idx = static_cast<Eigen::Index>(M);

        const Eigen::MatrixXd B = build_group_block(groups_, M_, lambda2_);

        // X_aug = [ X ; B ]  ((n + M) x p). No global 1/sqrt(1+lambda2)
        // factor for the IEN (Theorem 1; the sqrt(l2) and 1/sqrt(l2)
        // factors cancel on the data block).
        X_aug_owned_.resize(n + M_idx, p_idx);
        X_aug_owned_.topRows(n)        = X_data;
        X_aug_owned_.bottomRows(M_idx) = B;

        // D_aug = [ D ; B tiled per layer ]  ((n + M) x L).
        D_aug_owned_.resize(n + M_idx, L_idx);
        D_aug_owned_.topRows(n) = D_data;
        for (std::size_t li = 0; li < w; ++li) {
            D_aug_owned_.block(n, static_cast<Eigen::Index>(li) * p_idx,
                               M_idx, p_idx) = B;
        }

        // y_aug = [ y ; 0_M ].
        y_aug_owned_.resize(n + M_idx);
        y_aug_owned_.head(n) = y_data;
        y_aug_owned_.tail(M_idx).setZero();
    }

    // The inner solver: a reader with precentered = intercept || precentered. Centered data
    // blocks have the left null vector [1_n; 0_M] (B carries weight 0 in it, so its rows need
    // no centering), and the rank n - 1 + M of the augmented system is its row bound.
    build_maps();
    build_inner_solver(options.verbose, options.scaling_mode, options.tie_seed, options.n_threads);
    sync_diagnostics_from_inner();
}

// ============================================================================
// Core interface delegation
// ============================================================================

void TSolverIENETAug::execute_step(std::size_t T_stop, bool early_stop) {
    inner_->execute_step(T_stop, early_stop);
    sync_diagnostics_from_inner();
}


void TSolverIENETAug::sync_diagnostics_from_inner() {
    if (!inner_) { return; }
    // The steps converted before stay, only the new ones are converted
    take_mirror(mirror_of(*inner_, lambda2_, groups_, M_, RSS_, R2_, dropped_indices_, warnings_,
                          inner_warnings_taken_));
}


void TSolverIENETAug::append_data_row_statistics(const TSolverLARS& inner, double lambda2,
                                                 const Eigen::VectorXi& groups, std::size_t M,
                                                 std::vector<double>& rss, std::vector<double>& r2) {
    const std::vector<double>& rss_aug = inner.get_rss();
    const std::vector<double>& r2_aug = inner.get_r2();
    const std::vector<SparseBetaStep>& path = inner.betaPathSparse_;
    const std::size_t steps = std::min({rss_aug.size(), r2_aug.size(), path.size()});
    if (rss.size() != r2.size() || rss.size() > steps) {
        rss.clear();
        r2.clear();
    }
    if (rss.size() == steps) { return; }

    // Real group sizes p_m; dummy p + t lies in the group of variable t mod p
    const auto p = static_cast<std::size_t>(groups.size());
    const auto group_of = [&groups](std::size_t var) {
        return static_cast<std::size_t>(groups(static_cast<Eigen::Index>(var)));
    };
    std::vector<double> sizes(M, 0.0);
    for (std::size_t j = 0; j < p; ++j) { sizes[group_of(j)] += 1.0; }
    const bool penalized = lambda2 > 0.0 && p > 0;
    std::vector<double> sigma(M, 0.0);
    for (std::size_t k = rss.size(); k < steps; ++k) {
        if (!penalized) {
            rss.push_back(rss_aug[k]);
            r2.push_back(r2_aug[k]);
            continue;
        }
        // Row m of the group-ridge block holds sqrt(lambda2 / p_m) sigma_m
        std::fill(sigma.begin(), sigma.end(), 0.0);
        const SparseBetaStep& s = path[k];
        for (std::size_t i = 0; i < s.idx.size(); ++i) {
            const std::size_t j = s.idx[i];
            sigma[group_of(j < p ? j : (j - p) % p)] += s.val[i];
        }
        double ridge = 0.0;
        for (std::size_t m = 0; m < M; ++m) {
            if (sizes[m] > 0.0) { ridge += sigma[m] * sigma[m] / sizes[m]; }
        }
        const double rss_k = std::max(rss_aug[k] - lambda2 * ridge, 0.0);
        rss.push_back(rss_k);
        // R^2 as TSolverIENET records it, 0 at the all-zero start
        r2.push_back(k == 0 ? r2_aug[0] : 1.0 - rss_k / rss[0]);
    }
}


TSolverIENETAug::InnerMirror TSolverIENETAug::mirror_of(const TSolverLARS& inner, double lambda2,
                                                        const Eigen::VectorXi& groups, std::size_t M,
                                                        std::vector<double> rss, std::vector<double> r2,
                                                        std::vector<std::size_t> dropped,
                                                        std::vector<std::string> warnings,
                                                        std::size_t warnings_taken) {
    InnerMirror m;
    m.rss = std::move(rss);
    m.r2 = std::move(r2);
    append_data_row_statistics(inner, lambda2, groups, M, m.rss, m.r2);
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


void TSolverIENETAug::take_mirror(InnerMirror&& mirror) noexcept {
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


double TSolverIENETAug::get_intercept(int step) const {
    // mean(y) - means' beta with the wrapper's statistics, over get_beta() below
    return TSolverBase::get_intercept(step);
}

const std::vector<double>& TSolverIENETAug::get_lambda() const noexcept {
    static const std::vector<double> kNoKnots;
    return inner_ ? inner_->get_lambda() : kNoKnots;
}

SparseBetaPath TSolverIENETAug::get_beta_path() const {
    // No global rescaling factor exists for the IEN: the inner path divided by the
    // column scales under normalize, as TSolverIENET gives it
    SparseBetaPath sp = inner_->get_beta_path();
    scale_sparse_path(sp, 1.0);
    return sp;
}

Eigen::VectorXd TSolverIENETAug::get_beta(int step) const {
    Eigen::VectorXd coef = inner_->get_beta(step);
    scale_coefficients(coef);
    return coef;
}

// ============================================================================
// Memory report
// ============================================================================

std::size_t TSolverIENETAug::get_memory_bytes() const noexcept {
    using solver_utils::memory_bytes::bytes_of;

    // Base part: the diagnostic mirror and the statistics (X_ and D_ only view the caller's data)
    std::size_t bytes = TSolverBase::get_memory_bytes() + bytes_of(groups_) +
                        bytes_of(X_aug_owned_) + bytes_of(D_aug_owned_) +
                        bytes_of(y_aug_owned_);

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

void TSolverIENETAug::save(const std::string& filename) const { save_impl(*this, filename); }


TSolverIENETAug TSolverIENETAug::load(
    const std::string& filename,
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::MatrixXd>& D
) {
    TSolverIENETAug solver;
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
} // End of namespace trex::tsolvers::ad::linear_model::lars_based
// ============================================================================

// ============================================================================
// Cereal polymorphic registration
// ============================================================================
// Registered in this source and not in the header: every source that includes
// the header would otherwise compile the serialization code again. The
// bindings cover the archives included above, binary and portable binary.
CEREAL_REGISTER_DYNAMIC_INIT(trex_tienet_aug_solver)
// The name is the key of this class in saved files and stays as it was written.
CEREAL_REGISTER_TYPE_WITH_NAME(trex::tsolvers::ad::linear_model::lars_based::TSolverIENETAug,
                               "trex::tsolvers::ad::linear_model::lars_based::TIENETAug_Solver")
CEREAL_REGISTER_POLYMORPHIC_RELATION(trex::tsolvers::ad::TSolverBase,
                                     trex::tsolvers::ad::linear_model::lars_based::TSolverIENETAug)
