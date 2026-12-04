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
#include <cmath>
#include <fstream>
#include <stdexcept>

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

void TSolverIENETAug::center_and_scale_columns(Eigen::MatrixXd& A,
                                             double eps,
                                             TSolverScalingMode scaling_mode,
                                             bool center,
                                             bool scale)
{
    const Eigen::Index n_rows = A.rows();
    if (n_rows == 0 || (!center && !scale)) { return; }

    // z-score divides by the sample SD = ||x_c|| / sqrt(rows - 1); fall back
    // to plain L2 if rows < 2. Mirrors the shared data-normalizer convention.
    const double sd_factor =
        (scaling_mode == TSolverScalingMode::ZSCORE && n_rows > 1)
            ? std::sqrt(static_cast<double>(n_rows - 1))
            : 1.0;

    for (Eigen::Index j = 0; j < A.cols(); ++j) {
        if (center) { A.col(j).array() -= A.col(j).mean(); }
        if (!scale) { continue; }
        double scale_j = A.col(j).norm() / sd_factor;
        // Degenerate (near-constant) column: keep scale 1.0 instead of
        // throwing, consistent with center_and_l2_normalize_X / -Matrix.
        if (scale_j < eps) { scale_j = 1.0; }
        A.col(j) /= scale_j;
    }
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

void TSolverIENETAug::build_inner_solver(bool normalize,
                                        bool intercept,
                                        bool precentered,
                                        bool verbose,
                                        TSolverScalingMode scaling_mode,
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

TSolverIENETAug::TSolverIENETAug(
    MapMatXd& X,
    MapMatXd& D,
    MapVecXd& y,
    const Eigen::VectorXi& groups,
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
        throw std::invalid_argument("TSolverIENETAug: lambda2 must be non-negative.");
    }

    const std::size_t p = static_cast<std::size_t>(X.cols());
    const std::size_t L = static_cast<std::size_t>(D.cols());

    // ---- Validate the group structure --------------------------------------
    if (static_cast<std::size_t>(groups.size()) != p) {
        throw std::invalid_argument(
            "TSolverIENETAug: groups length must equal the number of "
            "predictors p.");
    }
    Eigen::Index max_id = -1;
    for (Eigen::Index j = 0; j < groups.size(); ++j) {
        if (groups(j) < 0) {
            throw std::invalid_argument(
                "TSolverIENETAug: groups must be 0-based non-negative ids.");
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
                    "TSolverIENETAug: group ids are non-contiguous (id " +
                    std::to_string(m) + " is missing).");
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
    normalize_       = normalize;
    intercept_       = intercept;
    precentered_     = precentered;
    verbose_         = verbose;
    effective_n_     = static_cast<std::size_t>(X.rows()) - intercept_dof();

    // Inner-solver preprocessing configuration. Defaults to the caller's
    // request (used only for the non-augmented lambda2 == 0 path, where the
    // external scaling of X/D must be respected).
    bool inner_normalize   = normalize;
    bool inner_intercept   = intercept;
    bool inner_precentered = precentered;

    if (lambda2_ == 0.0) {
        // lambda2 = 0: the group penalty vanishes. TIENETAug collapses to a
        // plain TLASSO / TLARS on the original data — no augmentation rows
        // (mirror of TSolverENETAug's degenerate path; using the (n+M)-row
        // system here would inflate effective_n_).
        X_aug_owned_ = Eigen::MatrixXd(X);
        D_aug_owned_ = Eigen::MatrixXd(D);
        y_aug_owned_ = Eigen::VectorXd(y);
    } else {
        // The T-Rex+GVS dummy convention: D consists of L/p layers of p
        // columns, dummy column j of each layer sharing variable j's group,
        // so the group-ridge block B tiles once per layer.
        if (L % p != 0) {
            throw std::invalid_argument(
                "TSolverIENETAug: D.cols() must be a multiple of X.cols() "
                "(one group-aligned dummy layer per p columns).");
        }
        const std::size_t w = L / p;  // number of dummy layers

        const auto n     = static_cast<Eigen::Index>(X.rows());
        const auto p_idx = static_cast<Eigen::Index>(p);
        const auto L_idx = static_cast<Eigen::Index>(L);
        const auto M_idx = static_cast<Eigen::Index>(M);

        const Eigen::MatrixXd B = build_group_block(groups_, M_, lambda2_);

        // Standardize the DATA blocks FIRST (family convention: X is
        // L2-normalized once, D likewise, y centered — honoring the caller's
        // normalize/intercept flags and TSolverScalingMode), THEN append the
        // group-ridge rows. The augmented columns are NOT re-normalized:
        // rescaling them divides data and penalty rows by
        // sqrt(||x_j||^2 + lambda2/p_m), i.e. a per-column reweighting of
        // lambda1 (a different problem than the IEN Lagrangian; the effect
        // grows with heterogeneous group sizes and, from raw-scale inputs,
        // silently shrinks the effective lambda2 by the data-column norms).
        // Likewise the B rows are never centered (centering turns their
        // structural zeros into -mean entries, weakly coupling all groups)
        // and the appended zero responses stay exactly zero.
        //
        // NOTE (R parity): this intentionally deviates from lm_dummy.R,
        // which rescales the augmented system (`X_Dummy <- scale(X_Dummy)`)
        // and thereby solves the perturbed problem described above. The
        // pre-augmentation convention makes this wrapper exactly equivalent
        // to the native TSolverIENET path.
        Eigen::MatrixXd X_data = X;
        Eigen::MatrixXd D_data = D;
        Eigen::VectorXd y_data = y;
        center_and_scale_columns(X_data, eps_, scaling_mode, intercept, normalize);
        center_and_scale_columns(D_data, eps_, scaling_mode, intercept, normalize);
        if (intercept) { y_data.array() -= y_data.mean(); }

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

        inner_normalize = false;
        inner_intercept = false;
        // The appended group-ridge rows are not centered: the augmented
        // design keeps its full row bound.
        inner_precentered = false;
    }

    build_maps();
    build_inner_solver(inner_normalize, inner_intercept, inner_precentered, verbose,
                     scaling_mode, options.tie_seed, options.n_threads);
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


double TSolverIENETAug::get_intercept(int step) const {
    return inner_->get_intercept(step);
}

SparseBetaPath TSolverIENETAug::get_beta_path() const {
    // Coefficients on the normalized augmented-column scale (no global
    // rescaling factor exists for the IEN; see the class documentation).
    return inner_->get_beta_path();
}

Eigen::VectorXd TSolverIENETAug::get_beta(int step) const {
    return inner_->get_beta(step);
}

// ============================================================================
// Memory report
// ============================================================================

std::size_t TSolverIENETAug::get_memory_bytes() const noexcept {
    using solver_utils::memory_bytes::bytes_of;

    // Base part: the diagnostic mirror (X_, D_ are never connected here)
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
