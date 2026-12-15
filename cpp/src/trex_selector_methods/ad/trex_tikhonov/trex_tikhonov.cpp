// ===================================================================================
// trex_tikhonov.cpp
// ===================================================================================
/**
 * @file trex_tikhonov.cpp
 *
 * @brief Implementation of TRexTikhonovSelector (general-Tikhonov T-Rex).
 */
// ===================================================================================

// Class header
#include <trex_selector_methods/ad/trex_tikhonov/trex_tikhonov.hpp>

// std includes
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <random>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// lambda2 CV tuners (sparse-K overloads)
#include <ml_methods/model_selection/ienet_cv_ccd.hpp>
#include <ml_methods/model_selection/tikhonov_cv_svd.hpp>

// Cluster-aware dummy machinery, shared with the GVS selector
#include <trex_selector_methods/ad/trex_utils/trex_cluster_dummies.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_cluster_hac.hpp>

// Content check of the penalty matrix (shared with the solvers)
#include <tsolvers/ad/solver_utils/tikhonov_validation.hpp>

// Seed mixing (CV fold seed derivation, mirrors TRexGVSSelector)
#include <utils/datageneration/utils_dummygen.hpp>
#include <utils/logging/logger.hpp>

// ===================================================================================

namespace trex::trex_selector_methods::ad::trex_tikhonov {

// Local namespace aliases
namespace cdum = trex::trex_selector_methods::ad::utils::cluster_dummies;
namespace dn   = trex::trex_selector_methods::ad::utils::data_normalizer;
namespace ms   = trex::ml_methods::model_selection;


// ===================================================================================
// Constructor
// ===================================================================================



namespace {

/**
 * @brief The base part of a T-Rex+Tikhonov control, as the base selector checks it.
 *
 * @details The selector reads the `lambda2` of its own control and writes it into the solver parameters
 *          of every run, so the field of the solver parameters holds its default here and is not checked.
 *
 * @param tikhonov_control The control.
 * @return Its base part.
 */
tc::TRexControl prepare_tikhonov_base_control(const TRexTikhonovControl& tikhonov_control) {
    tc::TRexControl base = tikhonov_control;
    base.solver_params.lambda2 = disp::TSolverParams{}.lambda2;
    return base;
}

/**
 * @brief Resolves the penalty matrix of a T-Rex+Tikhonov control and checks its own fields.
 *
 * @details Runs inside the base constructor, behind its checks and before X is standardized. Under
 *          GROUP_CENTERING the control gets the centering matrix of its groups.
 *
 * @param tikhonov_control The control.
 * @param base The resolved base part of the control.
 * @param n Number of observations.
 * @param p Number of predictors.
 *
 * @throws std::invalid_argument for a value out of range or a choice that the selector does not run.
 */
void resolve_and_validate_tikhonov_control(TRexTikhonovControl& tikhonov_control, const tc::TRexControl& base,
                                           std::size_t n, std::size_t p) {

    // ---- lambda2 ----------------------------------------------------------
    tc::validate_lambda2_value(tikhonov_control, "TRexTikhonovSelector");
    const bool pilot_requested =
        tikhonov_control.lambda2 < 0.0 &&
        tikhonov_control.lambda2_method == TikhonovLambda2Method::PILOT_KNEE;

    // ---- Penalty matrix / structure ---------------------------------------
    const auto p_idx = static_cast<Eigen::Index>(p);
    const bool group_centering = tikhonov_control.penalty_structure ==
                                 TikhonovPenaltyStructure::GROUP_CENTERING;
    if (group_centering) {
        // Groups are REQUIRED (they define K_GC). K is built internally
        // when absent.
        if (tikhonov_control.prior_groups.empty()) {
            throw std::invalid_argument(
                "TRexTikhonovSelector: penalty_structure = GROUP_CENTERING needs prior_groups, which define "
                "the centering matrix.");
        }
        cdum::validate_prior_groups(tikhonov_control.prior_groups, p,
                                  "TRexTikhonovSelector");
        Eigen::SparseMatrix<double> K_gc =
            TRexTikhonovSelector::build_group_centering_K(tikhonov_control.prior_groups);
        if (tikhonov_control.tikhonov_K.nonZeros() != 0) {
            // A supplied matrix has to be the centering matrix: the selector
            // runs on the centering matrix of prior_groups, so another one
            // would be replaced without a word.
            bool same = tikhonov_control.tikhonov_K.rows() == p_idx &&
                        tikhonov_control.tikhonov_K.cols() == p_idx;
            if (same) {
                const Eigen::SparseMatrix<double> diff =
                    tikhonov_control.tikhonov_K - K_gc;
                for (int j = 0; j < diff.outerSize() && same; ++j) {
                    for (Eigen::SparseMatrix<double>::InnerIterator it(diff, j); it; ++it) {
                        if (!(std::abs(it.value()) <= 1e-10)) { same = false; break; }
                    }
                }
            }
            if (!same) {
                throw std::invalid_argument(
                    "TRexTikhonovSelector: under penalty_structure = "
                    "GROUP_CENTERING a supplied tikhonov_K must be the "
                    "centering matrix of prior_groups, "
                    "blockdiag(I - 1 1^T / p_m). Leave tikhonov_K empty and "
                    "the selector builds it.");
            }
        }
        tikhonov_control.tikhonov_K = std::move(K_gc);
    }
    // An ALL-SINGLETON partition under GROUP_CENTERING is legitimate: every
    // block of K_GC = I - J/p_m vanishes, the penalty is identically zero and
    // the path degenerates to the lasso with per-variable cluster dummies —
    // the "near-white" regime a too-high HAC cut produces. K then stays a
    // p x p sparse matrix without nonzeros, which every consumer handles;
    // only the user-supplied SPARSE_GENERAL route requires a non-empty K.
    const bool zero_K_from_singleton_groups =
        tikhonov_control.penalty_structure == TikhonovPenaltyStructure::GROUP_CENTERING
        && tikhonov_control.tikhonov_K.nonZeros() == 0;
    if (tikhonov_control.tikhonov_K.nonZeros() == 0 &&
        !zero_K_from_singleton_groups) {
        throw std::invalid_argument(
            "TRexTikhonovSelector: tikhonov_K must not be empty. Supply a p x p positive semi-definite "
            "penalty matrix, for example through gamma_to_K().");
    }
    if (tikhonov_control.tikhonov_K.rows() != p_idx ||
        tikhonov_control.tikhonov_K.cols() != p_idx) {
        throw std::invalid_argument(
            "TRexTikhonovSelector: tikhonov_K must be p x p. Got: " +
            std::to_string(tikhonov_control.tikhonov_K.rows()) + " x " +
            std::to_string(tikhonov_control.tikhonov_K.cols()) + ", p = " + std::to_string(p));
    }
    tikhonov_control.tikhonov_K.makeCompressed();

    // The content of a supplied K is checked once, here. The solvers of the
    // selector skip their own check (build_runner_config()). The centering
    // matrix is built above and valid by construction.
    if (!group_centering) {
        trex::tsolvers::ad::solver_utils::tikhonov::validate_tikhonov_K(
            tikhonov_control.tikhonov_K, "TRexTikhonovSelector");
    }

    // ---- Solver gate ------------------------------------------------------
    // TIKNET, the homotopy solver, is the one solver of the selector.
    if (base.solver_type != disp::TSolverType::TIKNET) {
        throw std::invalid_argument(
            "TRexTikhonovSelector: solver_type must be TIKNET, the "
            "solver of the general Tikhonov penalty.");
    }

    // ---- Cluster-aware dummy gates ----------------------------------------
    if (tikhonov_control.cluster_dummies) {
        // All stored, on-demand, and memory-mapped strategies are served by
        // the DummyGenerator cluster mode (deterministic layer streams; the
        // mmap writer regenerates layers bit-exactly). Only the PERMUTATION
        // variants are rejected: K row-permuted copies of ONE base cannot
        // carry the per-cluster MVN convention (same reasoning as
        // TRexGVSSelector).
        switch (base.lloop_strategy) {
            case tc::LLoopStrategy::PERMUTATION:
            case tc::LLoopStrategy::PERMUTATION_SEEDED:
                throw std::invalid_argument(
                    std::string("TRexTikhonovSelector: lloop_strategy must be STANDARD, HCONCAT, SKIPL or "
                                "SEEDED when cluster_dummies = true. Row permutations of one base dummy "
                                "matrix cannot carry the covariance of the cluster dummies. Got: ") +
                    tc::lloop_strategy_name(base.lloop_strategy));
            default:
                break;
        }
        cdum::validate_prior_groups(tikhonov_control.prior_groups, p,
                                  "TRexTikhonovSelector");
        // The clustering runs only without supplied groups.
        if (tikhonov_control.prior_groups.empty()) {
            if (p < 2) {
                throw std::invalid_argument(
                    "TRexTikhonovSelector: cluster_dummies without prior_groups clusters the columns, which needs at "
                    "least 2 of them. Got: p = " + std::to_string(p));
            }
            if (!(tikhonov_control.corr_max >= 0.0 && tikhonov_control.corr_max <= 1.0)) {
                throw std::invalid_argument(
                    "TRexTikhonovSelector: corr_max must be in [0, 1]. Got: " +
                    ::trex::utils::text::number(tikhonov_control.corr_max));
            }
            const hac::LinkageMethod linkage = tikhonov_control.hc_linkage;
            if (linkage != hac::LinkageMethod::SINGLE &&
                linkage != hac::LinkageMethod::COMPLETE &&
                linkage != hac::LinkageMethod::AVERAGE &&
                linkage != hac::LinkageMethod::WPGMA) {
                throw std::invalid_argument(
                    "TRexTikhonovSelector: hc_linkage must be SINGLE, COMPLETE, AVERAGE or WPGMA.");
            }
        }
    }

    // ---- Pilot rule gates -------------------------------------------------
    if (pilot_requested) {
        (void)validate_lambda2_grid(tikhonov_control.pilot_grid);
        if (tikhonov_control.pilot_K < 2) {
            throw std::invalid_argument(
                "TRexTikhonovSelector: pilot_K must be >= 2. It is capped at K. Got: " +
                std::to_string(tikhonov_control.pilot_K));
        }
        if (tikhonov_control.pilot_dummy_multiplier < 1 ||
            tikhonov_control.pilot_dummy_multiplier > base.max_dummy_multiplier) {
            throw std::invalid_argument(
                "TRexTikhonovSelector: pilot_dummy_multiplier must be in [1, max_dummy_multiplier]. Got: "
                "pilot_dummy_multiplier = " + std::to_string(tikhonov_control.pilot_dummy_multiplier) +
                ", max_dummy_multiplier = " + std::to_string(base.max_dummy_multiplier));
        }
        if (tikhonov_control.pilot_T < 1) {
            throw std::invalid_argument(
                "TRexTikhonovSelector: pilot_T must be >= 1. Got: " + std::to_string(tikhonov_control.pilot_T));
        }
        if (!(tikhonov_control.pilot_knee_tolerance >= 0.0)) {
            throw std::invalid_argument(
                "TRexTikhonovSelector: pilot_knee_tolerance must be >= 0. Got: " +
                ::trex::utils::text::number(tikhonov_control.pilot_knee_tolerance));
        }
        if (tikhonov_control.pilot_statistic == PilotStatistic::GROUP_MAJORITY) {
            if (tikhonov_control.prior_groups.size() != static_cast<std::size_t>(p)) {
                throw std::invalid_argument(
                    "TRexTikhonovSelector: pilot_statistic = GROUP_MAJORITY reads the pilot count per group, "
                    "so prior_groups must have one entry per predictor. Got: " +
                    std::to_string(tikhonov_control.prior_groups.size()) + " entries and " +
                    std::to_string(p) + " predictors.");
            }
            if (!(tikhonov_control.pilot_group_fraction > 0.0 &&
                  tikhonov_control.pilot_group_fraction <= 1.0)) {
                throw std::invalid_argument(
                    "TRexTikhonovSelector: pilot_group_fraction must be in (0, 1]. Got: " +
                    ::trex::utils::text::number(tikhonov_control.pilot_group_fraction));
            }
        }
        if (tikhonov_control.pilot_shared_dummies &&
            (base.lloop_strategy == tc::LLoopStrategy::PERMUTATION ||
             base.lloop_strategy == tc::LLoopStrategy::PERMUTATION_SEEDED)) {
            throw std::invalid_argument(
                "TRexTikhonovSelector: pilot_shared_dummies = true has no first block to share under "
                "lloop_strategy = PERMUTATION or PERMUTATION_SEEDED. Use the independent pilot dummies, "
                "which are the default.");
        }
    }

    // ---- CV tuner gates ---------------------------------------------------
    // Support cap of the IEN-geometry tuner: any finite value (<= 0 disables).
    if (!std::isfinite(tikhonov_control.cv_dfmax_ratio)) {
        throw std::invalid_argument(
            "TRexTikhonovSelector: cv_dfmax_ratio must be finite. A value <= 0 switches the support cap "
            "off. Got: " + ::trex::utils::text::number(tikhonov_control.cv_dfmax_ratio));
    }
    // The sizes a cross-validation rule needs, checked here so that the
    // error does not come from the tuner in the middle of select().
    if (tikhonov_control.lambda2 < 0.0 && !pilot_requested) {
        const bool ien_rule =
            tikhonov_control.lambda2_method == TikhonovLambda2Method::CV_1SE_IEN_CCD ||
            tikhonov_control.lambda2_method == TikhonovLambda2Method::CV_MIN_IEN_CCD;
        tc::validate_lambda2_cv_sizes(tikhonov_control, n, ien_rule, "TRexTikhonovSelector");
    }
}

} // namespace



TRexTikhonovSelector::TRexTikhonovSelector(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::VectorXd>& y,
    TRexTikhonovControl           tikhonov_control
) :
    // The base part of the control: the base selector refuses a derived control as a whole
    tc::TRexSelector(X, y, prepare_tikhonov_base_control(tikhonov_control),
                     [&tikhonov_control](const tc::TRexControl& base, std::size_t n, std::size_t p) {
                         resolve_and_validate_tikhonov_control(tikhonov_control, base, n, p);
                     },
                     "TRexTikhonovSelector"),
    tikhonov_control_(std::move(tikhonov_control))
{
    // ---- CV fold seed (mirrors TRexGVSSelector) ---------------------------
    if (tikhonov_control_.cv_seed >= 0) {
        resolved_cv_seed_ = static_cast<unsigned int>(tikhonov_control_.cv_seed);
    } else if (seed_ >= 0) {
        resolved_cv_seed_ = trex::utils::datageneration::dummygen::mix_seed(
            static_cast<std::uint32_t>(seed_), 1u);
    } else {
        resolved_cv_seed_ = std::random_device{}();
    }
}


// ===================================================================================
// gamma_to_K — K = Gamma^T Gamma
// ===================================================================================

Eigen::SparseMatrix<double> TRexTikhonovSelector::gamma_to_K(
    const Eigen::SparseMatrix<double>& gamma)
{
    Eigen::SparseMatrix<double> K =
        (Eigen::SparseMatrix<double>(gamma.transpose()) * gamma).pruned();
    K.makeCompressed();
    return K;
}


// ===================================================================================
// build_group_centering_K — K_GC = blockdiag(I - J/p_m)
// ===================================================================================

Eigen::SparseMatrix<double> TRexTikhonovSelector::build_group_centering_K(
    const std::vector<Eigen::Index>& prior_groups)
{
    const auto p = static_cast<Eigen::Index>(prior_groups.size());
    // A public entry: an id outside [0, p - 1] would index past the column lists
    cdum::validate_prior_groups(prior_groups, prior_groups.size(), "build_group_centering_K");

    // Per-group column lists of the validated ids.
    Eigen::Index M = 0;
    for (const Eigen::Index g : prior_groups) { M = std::max(M, g + 1); }
    std::vector<std::vector<Eigen::Index>> cols(static_cast<std::size_t>(M));
    for (std::size_t j = 0; j < prior_groups.size(); ++j) {
        cols[static_cast<std::size_t>(prior_groups[j])]
            .push_back(static_cast<Eigen::Index>(j));
    }

    // Triplets carry the matrix's StorageIndex (int), so the Eigen::Index
    // group members are converted explicitly.
    using StorageIndex = Eigen::SparseMatrix<double>::StorageIndex;
    std::vector<Eigen::Triplet<double, StorageIndex>> trip;
    for (const auto& members : cols) {
        if (members.size() < 2) { continue; }   // singleton: no penalty
        const double w = 1.0 / static_cast<double>(members.size());
        for (const Eigen::Index a : members) {
            for (const Eigen::Index b : members) {
                const double delta = (a == b) ? 1.0 : 0.0;
                trip.emplace_back(static_cast<StorageIndex>(a), static_cast<StorageIndex>(b),
                                  delta - w);
            }
        }
    }
    Eigen::SparseMatrix<double> K(p, p);
    K.setFromTriplets(trip.begin(), trip.end());
    K.makeCompressed();
    return K;
}


// ===================================================================================
// on_select_begin — resolve lambda2 before the L-loop
// ===================================================================================

void TRexTikhonovSelector::on_select_begin() {

    // 1. Dummy cluster model (X_ is already centered + scaled by the base
    //    constructor, so both the HAC distance and Sigma_m are valid).
    if (tikhonov_control_.cluster_dummies) {
        if (verbose_) {
            print_progress("Tikhonov: Setting up dummy cluster structure...");
        }
        setup_cluster_model();
        if (verbose_) {
            print_progress("Tikhonov: dummy clusters M = " +
                          std::to_string(clusters_list_.size()));
        }
    }

    // 2. lambda2 (working scale). Timed here rather than inside
    //    compute_lambda2(), so a CV tuner's (or the pilot's) cost is
    //    attributable on its own instead of hiding inside the first solver
    //    run. The pilot needs the cluster model of step 1 (its dummies are
    //    drawn by the same generator) and the runner, hence its place here.
    {
        const auto t0 = std::chrono::steady_clock::now();
        lambda2_pilot_ = Lambda2PilotResult{};
        lambda2_ = pilot_requested() ? run_lambda2_pilot() : compute_lambda2();
        lambda2_cv_diag_.seconds =
            std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
    }
    if (verbose_) {
        std::ostringstream oss;
        oss.imbue(std::locale::classic());
        oss << "Tikhonov: lambda2 = " << lambda2_;
        print_progress(oss.str());
    }
}


// ===================================================================================
// setup_cluster_model — dummy clustering + per-cluster Cholesky factors
// ===================================================================================

void TRexTikhonovSelector::setup_cluster_model() {

    if (!tikhonov_control_.prior_groups.empty()) {
        clusters_list_ = cdum::clusters_from_prior_groups(
            tikhonov_control_.prior_groups, p_);
    } else {
        const auto merges = cdum::run_corr_hac(
            *X_, tikhonov_control_.hc_linkage, verbose_);
        clusters_list_ = cdum::clusters_from_hac(
            merges, p_, tikhonov_control_.corr_max);
    }

    // The record of get_dummy_clusters().
    dummy_clusters_.num_groups = clusters_list_.size();
    dummy_clusters_.assigned_groups.resize(static_cast<Eigen::Index>(p_));
    for (std::size_t m = 0; m < clusters_list_.size(); ++m) {
        for (const Eigen::Index j : clusters_list_[m]) {
            dummy_clusters_.assigned_groups(j) = static_cast<int>(m);
        }
    }
    dummy_clusters_.hc_linkage_used = tikhonov_control_.prior_groups.empty()
        ? cdum::linkage_name(tikhonov_control_.hc_linkage) : "prior";

    auto cholesky_lower_list = cdum::build_cluster_choleskys(
        *X_, clusters_list_, n_, "TRexTikhonovSelector");

    // Hand the model to the base DummyGenerator: from here on, EVERY
    // generation entry point — stored (STANDARD / HCONCAT / SKIPL),
    // on-demand (one D_k at a time, serial), and the memory-mapped writers
    // (mmap pre-allocated at maximum dimensions, filled per L-iteration) —
    // draws per-cluster colored MVN layers on the shared streams instead of
    // i.i.d. columns. No hook override is needed; the base
    // prepare_dummies_for_L_step / ExperimentRunner machinery runs unchanged.
    dummy_gen_.set_cluster_model(clusters_list_,
                               std::move(cholesky_lower_list), p_);
}


// ===================================================================================
// build_runner_config — base config + Tikhonov injection
// ===================================================================================

er::ExperimentRunnerConfig TRexTikhonovSelector::build_runner_config(
    std::size_t num_dummies,
    std::size_t T_stop,
    bool use_warm_start,
    er::ExperimentStrategy strategy,
    std::size_t seed_factor,
    std::size_t existing_cols_on_disk) const
{
    er::ExperimentRunnerConfig cfg = tc::TRexSelector::build_runner_config(
        num_dummies, T_stop, use_warm_start, strategy, seed_factor,
        existing_cols_on_disk);

    // The K matrix lives in tikhonov_control_ and outlives every run() call;
    // lambda2_ was resolved in on_select_begin().
    cfg.tikhonov_K            = &tikhonov_control_.tikhonov_K;
    cfg.tikhonov_K_validated  = true;   // checked once in the constructor
    cfg.solver_params.lambda2 = lambda2_;

    return cfg;
}


// ===================================================================================
// lambda2 — user supplied or auto-computed via the sparse-K tuners
// ===================================================================================

namespace {

/** @brief The boundary-pick guard (warning-only): one warning
 *  when the returned lambda2 sits on its grid boundary or, for the IEN
 *  tuner, when its profiled lambda_1 optimum sits on the truncation edge.
 *  The pick is returned unchanged; get_lambda2_cv_diagnostics() carries the
 *  flags. Not gated on verbose: a boundary pick is a result-quality
 *  condition the caller must see. */
void warn_if_boundary_pick(const ms::Lambda2CVDiagnostics& d,
                        const char* method, double lambda2) {
    const std::string msg =
        ms::boundary_pick_message(d, "TRexTikhonovSelector", method, lambda2);
    if (!msg.empty()) { TREX_WARN(msg); }
}

} // namespace


double TRexTikhonovSelector::compute_lambda2() const {

    lambda2_cv_diag_ = ms::Lambda2CVDiagnostics{};

    if (tikhonov_control_.lambda2 >= 0.0) {
        // Fixed user value (>= 0); lambda2 == 0 -> pure lasso path.
        // Used as it is, on the scale of the standardized columns.
        return tikhonov_control_.lambda2;
    }

    // CV is entered with X centered + scaled per trex_control_.scaling_mode and
    // y centered (base-class constructor). The tuners re-normalize per fold
    // to unit L2, so their pick refers to columns of unit norm;
    // the ZSCORE working scale (squared column norm n - 1 instead of 1)
    // needs the (n - 1) factor — same conversion as the IEN-geometry
    // methods in TRexGVSSelector::compute_lambda2(). L2 and NONE (user-managed
    // design, unit-L2-commensurate by contract) need no factor.
    const double scale_adjust = lambda2_scale_factor(
        trex_control_.scaling_mode == dn::ScalingMode::ZSCORE, n_);

    switch (tikhonov_control_.lambda2_method) {
        case TikhonovLambda2Method::CV_1SE_IEN_CCD:
        case TikhonovLambda2Method::CV_MIN_IEN_CCD: {
            // 2D (lambda2 x lambda_1) CV with lambda_1 profiled out;
            // well-posed in any p/n regime. The lambda2 grid size is
            // ctrl.cv_n_lambda2; the nuisance lambda_1 path length is
            // ctrl.cv_n_lambda1. Warm-started across lambda2 with the
            // glmnet fdev/devmax/dfmax truncation of a full-data reference
            // scan; the dfmax support cap (ctrl.cv_dfmax_ratio) is what makes
            // it affordable. max_iter / tol are the tuner's defaults.
            ms::ienet_cv_ccd cv;
            cv.set_num_threads(trex_control_.max_inner_threads);
            cv.fit(*X_, y_, tikhonov_control_.tikhonov_K,
                   tikhonov_control_.cv_n_folds,
                   tikhonov_control_.cv_n_lambda2,
                   /*lambda2_ratio=*/1e4,
                   tikhonov_control_.cv_n_lambda1,
                   /*lambda1_min_ratio=*/-1.0,
                   resolved_cv_seed_,
                   /*max_iter=*/100000,
                   /*tol=*/1e-4,
                   tikhonov_control_.cv_dfmax_ratio);
            const bool one_se =
                (tikhonov_control_.lambda2_method ==
                 TikhonovLambda2Method::CV_1SE_IEN_CCD);
            lambda2_cv_diag_ = cv.diagnostics(one_se);
            const double l2 = one_se ? cv.get_cv_1se() : cv.get_cv_min();
            warn_if_boundary_pick(lambda2_cv_diag_,
                               one_se ? "CV_1SE_IEN_CCD" : "CV_MIN_IEN_CCD",
                               l2 * scale_adjust);
            return l2 * scale_adjust;
        }
        case TikhonovLambda2Method::CV_1SE_TIK_SVD:
        case TikhonovLambda2Method::CV_MIN_TIK_SVD: {
            // Analytic lambda_1 = 0 backbone; refused when the unpenalized
            // null-space block interpolates the training folds (any pick
            // there is floor-driven).
            ms::tikhonov_cv_svd cv;
            cv.set_num_threads(trex_control_.max_inner_threads);
            cv.fit(*X_, y_, tikhonov_control_.tikhonov_K,
                   tikhonov_control_.cv_n_folds,
                   tikhonov_control_.cv_n_lambda,
                   /*lambda_ratio=*/1e4,
                   resolved_cv_seed_);
            if (cv.contrast_interpolates()) {
                throw std::runtime_error(
                    "TRexTikhonovSelector: CV_*_TIK_SVD is "
                    "structurally uninformative on this design "
                    "(null_dim >= n_train: the unpenalized null-space block "
                    "interpolates the training folds). Use CV_*_IEN_CCD "
                    "instead.");
            }
            lambda2_cv_diag_.ran = true;
            const bool one_se =
                (tikhonov_control_.lambda2_method ==
                 TikhonovLambda2Method::CV_1SE_TIK_SVD);
            ms::record_grid_pick(lambda2_cv_diag_,
                                 one_se ? cv.get_index_1se() : cv.get_index_min(),
                                 cv.get_lambdas().size());
            const double l2 = one_se ? cv.get_cv_1se() : cv.get_cv_min();
            warn_if_boundary_pick(lambda2_cv_diag_,
                               one_se ? "CV_1SE_TIK_SVD" : "CV_MIN_TIK_SVD",
                               l2 * scale_adjust);
            return l2 * scale_adjust;
        }
        case TikhonovLambda2Method::PILOT_KNEE:
            throw std::logic_error(
                "TRexTikhonovSelector: the pilot rule is "
                "resolved by run_lambda2_pilot(), not here.");
    }
    throw std::logic_error(
        "TRexTikhonovSelector: unknown TikhonovLambda2Method.");
}


// ===================================================================================
// The result of the run
// ===================================================================================

TRexTikhonovResult TRexTikhonovSelector::get_result() const {
    TRexTikhonovResult result;
    static_cast<tc::TRexResult&>(result) = tc::TRexSelector::get_result();
    result.lambda2_used = lambda2_;
    result.lambda2_cv_diagnostics = lambda2_cv_diag_;
    result.lambda2_pilot = lambda2_pilot_;
    result.dummy_clusters = dummy_clusters_;
    return result;
}


// ===================================================================================
// lambda2 pilot — the power rule read off a few random experiments
// ===================================================================================

bool TRexTikhonovSelector::pilot_requested() const noexcept {
    return tikhonov_control_.lambda2 < 0.0 &&
           tikhonov_control_.lambda2_method == TikhonovLambda2Method::PILOT_KNEE;
}


std::size_t TRexTikhonovSelector::pilot_dummy_tag() const {
    // The tag under which the main strategy draws its FIRST block of p
    // dummies per experiment (trex_dummy_generator.hpp, tag conventions):
    // prefix-stable strategies live under tag 0 (in cluster mode layer li
    // draws from stream li + 1, so one layer is stream 1 either way);
    // STANDARD redraws under tag L_iter; SKIPL under the maximum multiplier;
    // SEEDED in cluster mode derives the tag from the requested width.
    switch (trex_control_.lloop_strategy) {
        case tc::LLoopStrategy::HCONCAT:
            return 0;
        case tc::LLoopStrategy::STANDARD:
            return tikhonov_control_.pilot_dummy_multiplier;
        case tc::LLoopStrategy::SKIPL:
            return trex_control_.max_dummy_multiplier;
        case tc::LLoopStrategy::SEEDED:
            return tikhonov_control_.cluster_dummies
                       ? tikhonov_control_.pilot_dummy_multiplier : 0;
        case tc::LLoopStrategy::PERMUTATION:
        case tc::LLoopStrategy::PERMUTATION_SEEDED:
            break;
    }
    throw std::logic_error(
        "TRexTikhonovSelector: the PERMUTATION family has no "
        "shared pilot block (refused at construction).");
}


double TRexTikhonovSelector::run_lambda2_pilot() {

    const TRexTikhonovControl& c = tikhonov_control_;
    const std::size_t K_pilot = std::min(c.pilot_K, trex_control_.K);
    const std::size_t L_0     = c.pilot_dummy_multiplier * p_;
    const std::size_t half_n  = (n_ + 1) / 2;   // ceil(n / 2), the T-loop's cap
    const std::size_t T_pilot =
        std::max<std::size_t>(1, std::min({c.pilot_T, L_0, half_n}));
    // The grid is stated for columns of unit L2 norm. The pilot runs on the
    // working scale, as the CV rules return their pick: times n - 1 under
    // ZSCORE, so one grid means the same shrinkage in every scaling mode.
    const double grid_scale = lambda2_scale_factor(
        trex_control_.scaling_mode == dn::ScalingMode::ZSCORE, n_);
    std::vector<double> grid = validate_lambda2_grid(c.pilot_grid);
    for (double& value : grid) { value *= grid_scale; }
    const Eigen::VectorXd     v_grid = create_voting_grid(K_pilot);
    const std::size_t tag = c.pilot_shared_dummies ? pilot_dummy_tag()
                                                   : kPilotDummyTag;
    const std::size_t G = grid.size();
    const auto t_all = std::chrono::steady_clock::now();

    Lambda2PilotResult res;
    res.ran        = true;
    res.grid       = grid;
    res.grid_scale = grid_scale;
    res.K_pilot   = K_pilot;
    res.T_pilot   = T_pilot;
    res.L_0       = L_0;
    res.dummy_tag = tag;
    res.counts.assign(G, 0);
    res.calibrated.assign(G, 0);
    res.group_majority.assign(G, 0);
    res.groups_qualifying.assign(G, 0);
    res.curve_majority.assign(G, std::vector<std::size_t>(T_pilot, 0));
    res.curve_soft.assign(G, std::vector<double>(T_pilot, 0.0));
    res.probe_seconds.assign(G, 0.0);

    // One dummy set for every candidate (common random numbers): the probes
    // differ by lambda2 alone. Retained warm-start solvers view the store,
    // so they are dropped first (the pilot runs cold anyway).
    warm_start_mgr_.invalidate();
    if (!trex_control_.use_memory_mapping) {
        dummy_gen_.generate_and_store(K_pilot, L_0, tag);
    }

    for (std::size_t g = 0; g < G; ++g) {
        const auto t0 = std::chrono::steady_clock::now();
        lambda2_ = grid[g];   // build_runner_config() injects it into the solver
        er::ExperimentRunnerConfig cfg = build_runner_config(
            L_0, T_pilot, /*use_warm_start=*/false,
            er::ExperimentStrategy::STANDARD, /*seed_factor=*/tag,
            /*existing_cols_on_disk=*/0);
        cfg.K = K_pilot;   // the runner aggregates by 1 / cfg.K
        const er::ExperimentResults exp = experiment_runner_->run(cfg);

        for (std::size_t t = 0; t < T_pilot; ++t) {
            const auto col = exp.phi_T_mat.col(static_cast<Eigen::Index>(t));
            res.curve_majority[g][t] =
                static_cast<std::size_t>((col.array() > 0.5).count());
            res.curve_soft[g][t] = col.sum();
        }
        res.calibrated[g] = static_cast<std::size_t>(
            select_from_Phi_T(exp.phi_T_mat, L_0, v_grid,
                           /*drop_last_row=*/false).selected_var.sum());
        if (c.prior_groups.size() == static_cast<std::size_t>(p_)) {
            const Eigen::VectorXd phi_T =
                exp.phi_T_mat.col(static_cast<Eigen::Index>(T_pilot - 1));
            const GroupMajorityCount gm = group_majority_count(
                phi_T, c.prior_groups, c.pilot_group_fraction);
            res.group_majority[g]    = gm.members;
            res.groups_qualifying[g] = gm.groups;
        }
        switch (c.pilot_statistic) {
            case PilotStatistic::MAJORITY:
                res.counts[g] = res.curve_majority[g][T_pilot - 1];
                break;
            case PilotStatistic::CALIBRATED:
                res.counts[g] = res.calibrated[g];
                break;
            case PilotStatistic::GROUP_MAJORITY:
                res.counts[g] = res.group_majority[g];
                break;
        }
        res.probe_seconds[g] = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
    }

    res.pick         = pick_lambda2_index(res.counts, c.pilot_knee_tolerance);
    res.index        = res.pick.index;
    res.lambda2      = grid[res.index];
    res.at_lower_end = (res.index == 0);
    res.at_upper_end = (res.index + 1 == G);

    // Leave nothing of the pilot behind: the main L-loop regenerates or
    // rewrites its dummies from scratch, and a SEEDED main run never touches
    // the store, so the store is emptied explicitly.
    warm_start_mgr_.invalidate();
    if (!trex_control_.use_memory_mapping) {
        dummy_gen_.clear_stored();
    }
    lambda2_cv_diag_     = ms::Lambda2CVDiagnostics{};
    lambda2_cv_diag_.ran = true;
    res.seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_all).count();

    if (verbose_) {
        std::ostringstream oss;
        oss.imbue(std::locale::classic());
        oss << "Tikhonov: lambda2 pilot (K " << K_pilot << ", T " << T_pilot
            << ", L_0 " << L_0 << ") counts:";
        for (std::size_t g = 0; g < G; ++g) {
            oss << " " << grid[g] << ":" << res.counts[g];
        }
        oss << " -> pick " << res.lambda2;
        print_progress(oss.str());
    }

    lambda2_pilot_ = std::move(res);
    return lambda2_pilot_.lambda2;
}


const Lambda2PilotResult& TRexTikhonovSelector::run_pilot_only() {
    if (!pilot_requested()) {
        throw std::logic_error(
            "TRexTikhonovSelector: run_pilot_only(): the pilot needs lambda2 < 0 and "
            "lambda2_method = PILOT_KNEE.");
    }
    begin_run();
    const GiveXBackOnError give_x_back(*this);
    if (tikhonov_control_.cluster_dummies) {
        setup_cluster_model();
    }
    const auto t0 = std::chrono::steady_clock::now();
    lambda2_pilot_ = Lambda2PilotResult{};
    lambda2_ = run_lambda2_pilot();
    lambda2_cv_diag_.seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    denormalize_and_release_X();
    return lambda2_pilot_;
}

// ===================================================================================
} /* End of namespace trex::trex_selector_methods::ad::trex_tikhonov */
// ===================================================================================
