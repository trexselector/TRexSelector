// ===================================================================================
// trex_gvs.cpp
// ===================================================================================
/**
 * @file trex_gvs.cpp
 *
 * @brief Implementation of the Grouped Variable Selection T-Rex Selector (GVS T-Rex).
 */
// ===================================================================================

// std includes
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <memory>
#include <random>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Eigen
#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>


// GVS header
#include <trex_selector_methods/ad/trex_gvs/trex_gvs.hpp>
#include <utils/logging/logger.hpp>

// Ridge lambda-selection (header-only): four retained k-fold CV variants.
//   SVD      -> RidgeCV    (JacobiSVD direct ridge)
//   CCD      -> ElasticNetCV     (glmnet-faithful coordinate descent, alpha=0)
//   IEN_CCD  -> ienet_cv_ccd    (IEN geometry, lambda1 profiled out)
//   TIK_SVD  -> tikhonov_cv_svd (IEN geometry, analytic lambda1 = 0 backbone)
#include <ml_methods/model_selection/ridge_cv_svd.hpp>
#include <ml_methods/model_selection/enet_cv_ccd.hpp>
#include <ml_methods/model_selection/ienet_cv_ccd.hpp>
#include <ml_methods/model_selection/tikhonov_cv_svd.hpp>

// Data normalization helpers
#include <trex_selector_methods/ad/trex_utils/trex_cluster_dummies.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_cluster_hac.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_data_normalizer.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_region_error.hpp>

// Solver dispatch
#include <trex_selector_methods/ad/trex_utils/trex_solver_dispatch.hpp>

// Concrete solver types (for direct in-memory warm-start)
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet_aug.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_ienet.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_ienet_aug.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_lasso.hpp>

// OpenMP (parallel-K loop)
#ifdef _OPENMP
#include <omp.h>
#endif

// ===================================================================================

namespace trex::trex_selector_methods::ad::trex_gvs {

// Local namespace aliases
namespace cdum = trex::trex_selector_methods::ad::utils::cluster_dummies;
namespace dn   = trex::trex_selector_methods::ad::utils::data_normalizer;
namespace lars = trex::tsolvers::ad::linear_model::lars_based;
namespace mm  = trex::trex_selector_methods::ad::utils::memmap_manager;
namespace rerr = trex::trex_selector_methods::ad::utils::region_error;

// Static helper: prepare the base control parameters before they are frozen
// into the base class.
//
//   1. `use_memory_mapping` is forced to false, so the base ctor does not
//      pre-allocate `memmap_mgr_` with the base layout (shared files for
//      SEEDED) and no base code path can enter its memory-mapped runner.
//      GVS re-allocates the manager in `on_select_begin()` with the
//      per-experiment (shared = false) files its parallel-K loop and its
//      no-rewrite T-steps require.
//   2. `solver_type` names the solver on both tracks. Its default TENET
//      stands for TIENET on the IEN track, as the default of lambda2_method
//      stands for the IEN rule there. The constructor refuses every other
//      solver that does not fit the track.
static tc::TRexControl prepare_base_control(const TRexGVSControl& g)
{
    tc::TRexControl q = g;   // the base part of the control
    q.use_memory_mapping = false;
    // The selector reads the lambda2 of its own control, so the base does not check the one of the solvers
    q.solver_params.lambda2 = disp::TSolverParams{}.lambda2;
    if (g.gvs_type == GVSType::IEN && q.solver_type == disp::TSolverType::TENET) {
        q.solver_type = disp::TSolverType::TIENET;
    }
    return q;
}


// ===================================================================================
// Constructor
// ===================================================================================



TRexGVSSelector::TRexGVSSelector(
    Eigen::Map<Eigen::MatrixXd>& X,
    Eigen::Map<Eigen::VectorXd>& y,
    TRexGVSControl               gvs_control
) :
    tc::TRexSelector(X, y, prepare_base_control(gvs_control),
                     [&gvs_control](const tc::TRexControl&, std::size_t n, std::size_t p) {
                         resolve_and_validate_gvs_control(gvs_control, n, p, "TRexGVSSelector");
                     },
                     "TRexGVSSelector"),
    gvs_control_(std::move(gvs_control)),
    gvs_use_memory_mapping_(gvs_control_.use_memory_mapping)
{
    // Resolve CV fold-permutation seed (analogous to permutation_base_seed_ in base).
    if (gvs_control_.cv_seed >= 0) {
        resolved_cv_seed_ = static_cast<unsigned int>(gvs_control_.cv_seed);
    } else if (seed_ >= 0) {
        resolved_cv_seed_ = trex::utils::datageneration::dummygen::mix_seed(
            static_cast<std::uint32_t>(seed_), 1u);
    } else {
        resolved_cv_seed_ = std::random_device{}();
    }

    // ---- Memory mapping --------------------------------------------------
    // The user-requested flag is captured in the member-initializer list as
    // `gvs_use_memory_mapping_` (read from the *original* parameter copy). The flag
    // passed to the base ctor was stripped via prepare_base_control() so the
    // base does not pre-allocate `memmap_mgr_` with the base layout — GVS
    // re-allocates the manager in `on_select_begin()` with per-experiment
    // (shared=false) files, which its parallel-K loop and its no-rewrite
    // T-steps REQUIRE (see the warning at the allocation site).

    // Note: lambda2 < 0 is the "auto-compute" sentinel. lambda2 == 0 is the
    // degenerate (pure-TLASSO) case, lambda2 > 0 is a fixed ridge penalty.
    if (gvs_control_.lambda2 == 0.0) {
        TREX_WARN("TRexGVSSelector: lambda2 = 0 is the degenerate no-ridge case (pure T-LASSO), "
                  "not automatic cross-validation. Use lambda2 < 0 (e.g. -1) to determine "
                  "lambda2 by cross-validation.");
    }
}


// ===================================================================================
// Validation
// ===================================================================================

void resolve_and_validate_gvs_control(TRexGVSControl& gvs_control, std::size_t n, std::size_t p,
                                      const char* selector) {

    const std::string who = std::string(selector) + ": ";

    // The control names the solver that runs (TIENET for the default on the IEN track)
    if (gvs_control.gvs_type == GVSType::IEN && gvs_control.solver_type == disp::TSolverType::TENET) {
        gvs_control.solver_type = disp::TSolverType::TIENET;
    }

    // ---- Solver-type compatibility checks ---------------------------------
    if (gvs_control.gvs_type == GVSType::EN) {
        // EN: the elastic net, on the Gram matrix or as a LASSO on augmented rows
        if (gvs_control.solver_type != disp::TSolverType::TENET &&
            gvs_control.solver_type != disp::TSolverType::TENET_AUG) {
            throw std::invalid_argument(
                who + "solver_type must be TENET (the default) or TENET_AUG for gvs_type = EN.");
        }
    } else { // IEN
        // IEN drives its concrete solver from solver_type directly:
        // TIENET (native pathwise LARS-IEN) or TIENET_AUG (group penalty
        // absorbed into the row-augmented system built by TSolverIENETAug).
        // Both solve the same IEN problem family.
        if (gvs_control.solver_type != disp::TSolverType::TIENET &&
            gvs_control.solver_type != disp::TSolverType::TIENET_AUG) {
            throw std::invalid_argument(
                who + "solver_type must be TIENET (which the default TENET stands for) or TIENET_AUG for "
                "gvs_type = IEN.");
        }
    }

    // ---- lambda2 rule by track -------------------------------------------
    // The struct default CV_1SE_CCD is the EN-geometry tuner; on the IEN track
    // it stands for the IEN-geometry tuner CV_1SE_IEN_CCD (the rule of every
    // surface). The IEN-geometry tuners consume the group structure, so the
    // EN track refuses them here, before any work.
    const bool ien_rule =
        gvs_control.lambda2_method == GVSLambda2Method::CV_1SE_IEN_CCD ||
        gvs_control.lambda2_method == GVSLambda2Method::CV_MIN_IEN_CCD ||
        gvs_control.lambda2_method == GVSLambda2Method::CV_1SE_TIK_SVD ||
        gvs_control.lambda2_method == GVSLambda2Method::CV_MIN_TIK_SVD;
    if (gvs_control.gvs_type == GVSType::IEN) {
        if (gvs_control.lambda2_method == GVSLambda2Method::CV_1SE_CCD) {
            gvs_control.lambda2_method = GVSLambda2Method::CV_1SE_IEN_CCD;
        }
    } else if (ien_rule) {
        throw std::invalid_argument(
            who + "lambda2_method must be CV_1SE_CCD, CV_MIN_CCD, CV_1SE_SVD or CV_MIN_SVD for gvs_type = EN. "
            "The rules CV_*_IEN_CCD and CV_*_TIK_SVD read the group structure and need gvs_type = IEN.");
    }

    // ---- L-loop strategy gate ---------------------------------------------
    // Supported: STANDARD, HCONCAT, SKIPL, SEEDED.
    //   * STANDARD / SKIPL / SEEDED: redraw all `LL` layers from scratch
    //     per L-iteration. SKIPL collapses to a single iteration with
    //     `LL = max_dummy_multiplier`. SEEDED is functionally identical to
    //     STANDARD inside GVS because the overridden `evaluate_step`
    //     consumes `D_solver_bufs_` rather than streaming from disk — NOTE
    //     that this includes the MEMORY profile: GVS keeps one buffer (or
    //     one mmap file) per experiment either way, so SEEDED's usual
    //     "one dummy matrix at a time" saving does NOT apply here.
    //   * HCONCAT: append one fresh layer per L-iteration.
    // Rejected: PERMUTATION, PERMUTATION_SEEDED. Row permutations of the
    // base dummy matrix would destroy the per-cluster MVN covariance
    // structure that the GVS dummies are explicitly designed to mirror.
    if (gvs_control.lloop_strategy == tc::LLoopStrategy::PERMUTATION ||
        gvs_control.lloop_strategy == tc::LLoopStrategy::PERMUTATION_SEEDED) {
        throw std::invalid_argument(
            who + "lloop_strategy must be STANDARD, HCONCAT, SKIPL or SEEDED. Row permutations of one base "
            "dummy matrix cannot carry the covariance of the cluster dummies. Got: " +
            tc::lloop_strategy_name(gvs_control.lloop_strategy));
    }

    if (!(gvs_control.corr_max >= 0.0 && gvs_control.corr_max <= 1.0)) {
        throw std::invalid_argument(
            who + "corr_max must be in [0, 1]. Got: " + ::trex::utils::text::number(gvs_control.corr_max));
    }

    // Reject Ward (non-Euclidean correlation distance).
    if (gvs_control.hc_linkage != hac::LinkageMethod::SINGLE &&
        gvs_control.hc_linkage != hac::LinkageMethod::COMPLETE &&
        gvs_control.hc_linkage != hac::LinkageMethod::AVERAGE &&
        gvs_control.hc_linkage != hac::LinkageMethod::WPGMA) {
        throw std::invalid_argument(who + "hc_linkage must be SINGLE, COMPLETE, AVERAGE or WPGMA.");
    }

    // lambda2 and, when a rule will choose it, the sizes of its cross-validation
    tc::validate_lambda2_value(gvs_control, selector);
    if (gvs_control.lambda2 < 0.0) {
        const bool two_grids =
            gvs_control.lambda2_method == GVSLambda2Method::CV_1SE_IEN_CCD ||
            gvs_control.lambda2_method == GVSLambda2Method::CV_MIN_IEN_CCD;
        tc::validate_lambda2_cv_sizes(gvs_control, n, two_grids, selector);
    }

    // Support cap of the IEN-geometry tuner: any finite value (<= 0 disables).
    if (!std::isfinite(gvs_control.cv_dfmax_ratio)) {
        throw std::invalid_argument(
            who + "cv_dfmax_ratio must be finite. A value <= 0 switches the support cap off. Got: " +
            ::trex::utils::text::number(gvs_control.cv_dfmax_ratio));
    }

    // Without prior_groups the selector clusters the columns, which needs two of them
    if (gvs_control.prior_groups.empty() && p < 2) {
        throw std::invalid_argument(
            who + "without prior_groups the selector clusters the columns, which needs at least 2 of them. Got: "
            "p = " + std::to_string(p));
    }
    // Validate prior_groups (length p, 0-based, contiguous in [0, M-1]).
    if (!gvs_control.prior_groups.empty()) {
        cdum::validate_prior_groups(gvs_control.prior_groups, p, selector);
        // the ids run from 0 to M - 1 without gaps, so the largest is M - 1
        const auto num_groups = static_cast<std::size_t>(
            *std::max_element(gvs_control.prior_groups.begin(), gvs_control.prior_groups.end()) + 1);

        // check: every label in group_labels (if provided) they must correspond to a cluster ID.
        if (!gvs_control.group_labels.empty() && gvs_control.group_labels.size() != num_groups) {
            throw std::invalid_argument(
                who + "group_labels must have one entry per group. Got: " +
                std::to_string(gvs_control.group_labels.size()) + " entries and " + std::to_string(num_groups) +
                " groups.");
        }
    }
}


// ===================================================================================
// Setup: cluster discovery and per-cluster pre-computation
// ===================================================================================

void TRexGVSSelector::setup_gvs() {
    if (!gvs_control_.prior_groups.empty()) {
        setup_gvs_prior_groups();
    } else {
        setup_gvs_cluster();
    }
    finalize_setup();
}


void TRexGVSSelector::setup_gvs_prior_groups() {

    gvs_setup_.hc_linkage_used = "prior";

    // Determine M
    Eigen::Index max_id = -1;
    for (auto id : gvs_control_.prior_groups) {
        if (id > max_id) max_id = id;
    }
    const std::size_t M = static_cast<std::size_t>(max_id + 1);
    gvs_setup_.num_groups = M;

    // Variables by cluster
    gvs_setup_.clusters_list.assign(M, {});
    for (Eigen::Index j = 0;
         j < static_cast<Eigen::Index>(p_); ++j) {
        const Eigen::Index id = gvs_control_.prior_groups[static_cast<std::size_t>(j)];
        gvs_setup_.clusters_list[static_cast<std::size_t>(id)].push_back(j);
    }

    // Groups_vec
    gvs_setup_.assigned_groups.resize(static_cast<Eigen::Index>(p_));
    for (Eigen::Index j = 0;
         j < static_cast<Eigen::Index>(p_); ++j) {
        gvs_setup_.assigned_groups(j) = static_cast<int>(
            gvs_control_.prior_groups[static_cast<std::size_t>(j)]);
    }
}


std::vector<hac::MergeStep> TRexGVSSelector::run_clustering() const {
    // Shared correlation-HAC dispatch (trex_cluster_dummies.hpp) — the same
    // machinery TRexTikhonovSelector uses for its cluster-aware dummies.
    return cdum::run_corr_hac(*X_, gvs_control_.hc_linkage, verbose_);
}


void TRexGVSSelector::setup_gvs_cluster() {

    // Linkage tag
    gvs_setup_.hc_linkage_used = cdum::linkage_name(gvs_control_.hc_linkage);

    auto merges = run_clustering();

    // Cut at height = 1 - corr_max
    const double height = 1.0 - gvs_control_.corr_max;

    // Determine cluster labels
    auto labels = hac::DendrogramUtils::cut_tree_by_height(
        merges, static_cast<Eigen::Index>(p_), height);

    auto clusters = hac::DendrogramUtils::group_indices_by_label(labels);

    gvs_setup_.clusters_list  = std::move(clusters);
    gvs_setup_.num_groups   = gvs_setup_.clusters_list.size();

    // Groups vector
    gvs_setup_.assigned_groups.resize(static_cast<Eigen::Index>(p_));
    for (Eigen::Index j = 0; j < static_cast<Eigen::Index>(labels.size()); ++j) {
        gvs_setup_.assigned_groups(j) = static_cast<int>(labels[static_cast<std::size_t>(j)]);
    }
}


void TRexGVSSelector::finalize_setup() {

    const std::size_t M = gvs_setup_.num_groups;
    const auto p_idx = static_cast<Eigen::Index>(p_);

    // Per-cluster sizes
    gvs_setup_.cluster_sizes.resize(M);
    for (std::size_t m = 0; m < M; ++m) {
        gvs_setup_.cluster_sizes[m] = gvs_setup_.clusters_list[m].size();
    }

    // Per-cluster Sigma_m and Cholesky factor L_m on X_ (already normalized
    // per trex_control_.scaling_mode; the shared estimator adapts to either
    // mode — see trex_cluster_dummies.hpp).
    gvs_setup_.cholesky_lower_list = cdum::build_cluster_choleskys(
        *X_, gvs_setup_.clusters_list, n_, "TRexGVSSelector");

    // (M x p) IEN binary support matrix (row m = 1_m^T).
    gvs_setup_.IEN_cl_id_vectors = Eigen::MatrixXd::Zero(
        static_cast<Eigen::Index>(M), p_idx);

    for (std::size_t m = 0; m < M; ++m) {
        for (auto j : gvs_setup_.clusters_list[m]) {
            gvs_setup_.IEN_cl_id_vectors(static_cast<Eigen::Index>(m), j) = 1.0;
        }
    }

    // Group labels (carry through if supplied).
    if (gvs_control_.group_labels.size() == M) { // supplied labels match number of clusters
        gvs_setup_.group_labels = gvs_control_.group_labels;
    } else {
        gvs_setup_.group_labels.clear();
    }
}


// ===================================================================================
// lambda2 (LARS units) -- user supplied or auto-computed via the rule
// selected in TRexGVSControl::lambda2_method.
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
        ms::boundary_pick_message(d, "TRexGVSSelector", method, lambda2);
    if (!msg.empty()) { TREX_WARN(msg); }
}

} // namespace


double TRexGVSSelector::compute_lambda2() const {

    lambda2_cv_diag_ = ms::Lambda2CVDiagnostics{};

    if (gvs_control_.lambda2 >= 0.0) {
        // Fixed user value (>= 0). lambda2 == 0 -> degenerate TLASSO (no ridge).
        // Interpreted in the WORKING column scale (trex_control_.scaling_mode):
        // under ZSCORE the columns have squared norm (n-1) instead of 1, so a
        // value calibrated for unit-L2 columns must be multiplied by (n-1) by
        // the caller if the same effective shrinkage is desired.
        return gvs_control_.lambda2;
    }
    // lambda2 < 0: "not supplied" sentinel -> auto-compute below.

    // Auto-compute lambda2 and convert to LARS units:
    //   lambda_lars = lambda_cv * p / 2 * scale_adjust
    //
    // CV is entered with X centered and scaled per trex_control_.scaling_mode and
    // y centered, as prepared by the base-class constructor. Each CV method
    // extracts per-fold copies of (X_train, X_test, y_train, y_test) and
    // re-normalises them to UNIT L2 for itself (so no fold leaks global
    // statistics and lambda_cv is always on the unit-L2 scale regardless of
    // the working scaling mode).
    //
    // scale_adjust converts the unit-L2-calibrated lambda_cv to the working
    // column scale: the ridge penalty balances against ||x_j||^2, which is 1
    // under L2 and (n-1) under ZSCORE (sample-SD scaling). With
    // lambda_working = (n-1) * lambda_unit the augmented system
    // [c·X; sqrt(lambda_working)·I]·d2' is a global scalar multiple of the
    // unit-L2 system [X; sqrt(lambda_unit)·I]·d2 (c = sqrt(n-1)), and LARS
    // paths are invariant under global column scaling — so the selection is
    // identical to the L2 run (pinned by the ScalingModeParity GVS tests).
    //
    // Two retained variants (selected by lambda2_method):
    //   * CV_*_SVD (RidgeCV, JacobiSVD): normalises each fold column to unit
    //     L2-norm; the grid is anchored at c_max = max_j|x_j^T y_c|, so lambda_cv is on
    //     the unit-L2 scale.
    //   * CV_*_CCD (ElasticNetCV, alpha=0, coordinate descent): glmnet-faithful;
    //     standardises X/y internally (overwriting the base-class L2-normalisation),
    //     anchors at glmnet's alpha=0 lambda_max and applies fdev/devmax early-termination.
    //     Returns lambda on glmnet's reported scale (matches cv.glmnet(alpha=0)); the p/2
    //     factor below converts to LARS units exactly as lm_dummy of the 1.x
    //     versions of the R package does (lambda_2_lars = lambda * ncol(X) / 2).
    //
    // Both EN and IEN fit on the original (X, y).  Fitting on the IEN augmented reference
    // system [X; G_ref] was investigated and reverted: for high-correlation DGPs (rho ≈ 0.99)
    // it inflates lambda2 by ~3 orders of magnitude, driving all active-group columns to
    // near-identical normalised structure (bottom row ≈ 0.97), which inflates the realized FDR of
    // T-Rex in the same way as small lambda2.
    //
    // IEN lambda2 sensitivity (inherited from the 1.x versions of the R
    // package, which use the SAME CV value and the SAME * p/2 conversion for both
    // EN and IEN even though the IEN appends only M << p ridge rows): the IEN
    // group-indicator rows scale with sqrt(lambda2), so a large CV-chosen lambda2 (typical
    // for n > p designs) can make the shared bottom rows dominate the
    // augmented column geometry — each active's group-aligned dummies become
    // nearly collinear with the active itself and the FDP estimate never
    // drops below the target. If the IEN track selects nothing, supply a
    // smaller fixed lambda2 (see the EndToEnd_IEN test for a worked example).

    // ---- IEN-geometry tuners (solver scale; NO p/2 conversion) -------------
    // Both consume the group structure (gvs_setup_ is populated before this
    // call) and return lambda2 on the unit-L2 solver scale — directly
    // consumable by TIENET / TIENET_AUG; only the ZSCORE
    // working-scale factor (n-1) applies (X_ columns then have squared norm
    // n-1 instead of 1).
    const bool ien_method =
        (gvs_control_.lambda2_method == GVSLambda2Method::CV_1SE_IEN_CCD ||
         gvs_control_.lambda2_method == GVSLambda2Method::CV_MIN_IEN_CCD ||
         gvs_control_.lambda2_method == GVSLambda2Method::CV_1SE_TIK_SVD ||
         gvs_control_.lambda2_method == GVSLambda2Method::CV_MIN_TIK_SVD);
    if (ien_method) {
        if (gvs_control_.gvs_type != GVSType::IEN) {
            throw std::logic_error(
                "TRexGVSSelector: the rules CV_*_IEN_CCD and CV_*_TIK_SVD of lambda2_method read the group "
                "structure and need gvs_type = IEN.");
        }

        const double scale_adjust_ien =
            (trex_control_.scaling_mode == dn::ScalingMode::ZSCORE && n_ > 1)
                ? static_cast<double>(n_ - 1)
                : 1.0;

        switch (gvs_control_.lambda2_method) {
            case GVSLambda2Method::CV_1SE_IEN_CCD:
            case GVSLambda2Method::CV_MIN_IEN_CCD: {
                // 2D (lambda2 x lambda_1) CV with lambda_1 profiled out;
                // well-posed in any p/n regime. The lambda2 grid size is
                // ctrl.cv_n_lambda2 (NOT cv_n_lambda — the scan is a 2D
                // surface); the nuisance lambda_1 path length is
                // ctrl.cv_n_lambda1. The scan is warm-started across
                // lambda2 with the glmnet fdev/devmax/dfmax truncation of a
                // full-data reference scan (cv.glmnet grid-once semantics);
                // the dfmax support cap (ctrl.cv_dfmax_ratio) is what makes
                // it affordable. max_iter / tol are the tuner's defaults.
                ms::ienet_cv_ccd cv;
                cv.set_num_threads(trex_control_.max_inner_threads);
                cv.fit(*X_, y_, gvs_setup_.assigned_groups,
                       gvs_control_.cv_n_folds,
                       gvs_control_.cv_n_lambda2,
                       /*lambda2_ratio=*/1e4,
                       gvs_control_.cv_n_lambda1,
                       /*lambda1_min_ratio=*/-1.0,
                       resolved_cv_seed_,
                       /*max_iter=*/100000,
                       /*tol=*/1e-4,
                       gvs_control_.cv_dfmax_ratio);
                const bool one_se =
                    (gvs_control_.lambda2_method ==
                     GVSLambda2Method::CV_1SE_IEN_CCD);
                lambda2_cv_diag_ = cv.diagnostics(one_se);
                const double l2 = one_se ? cv.get_cv_1se() : cv.get_cv_min();
                warn_if_boundary_pick(lambda2_cv_diag_,
                                   one_se ? "CV_1SE_IEN_CCD" : "CV_MIN_IEN_CCD",
                                   l2 * scale_adjust_ien);
                return l2 * scale_adjust_ien;
            }
            case GVSLambda2Method::CV_1SE_TIK_SVD:
            case GVSLambda2Method::CV_MIN_TIK_SVD: {
                // Analytic lambda_1 = 0 backbone; exact for n > p, but
                // structurally uninformative once the unpenalized contrast
                // block can interpolate the training folds (p - M >=
                // n_train): any pick there is floor-driven, so refuse.
                ms::tikhonov_cv_svd cv;
                cv.set_num_threads(trex_control_.max_inner_threads);
                cv.fit(*X_, y_, gvs_setup_.assigned_groups,
                       gvs_control_.cv_n_folds,
                       gvs_control_.cv_n_lambda,
                       /*lambda_ratio=*/1e4,
                       resolved_cv_seed_);
                if (cv.contrast_interpolates()) {
                    throw std::runtime_error(
                        "TRexGVSSelector: CV_*_TIK_SVD is "
                        "structurally uninformative on this design "
                        "(p - M >= n_train: the unpenalized contrast block "
                        "interpolates the training folds and the CV curve is "
                        "floor-driven). Use CV_*_IEN_CCD instead.");
                }
                lambda2_cv_diag_.ran = true;
                const bool one_se =
                    (gvs_control_.lambda2_method ==
                     GVSLambda2Method::CV_1SE_TIK_SVD);
                ms::record_grid_pick(lambda2_cv_diag_,
                                     one_se ? cv.get_index_1se() : cv.get_index_min(),
                                     cv.get_lambdas().size());
                const double l2 = one_se ? cv.get_cv_1se() : cv.get_cv_min();
                warn_if_boundary_pick(lambda2_cv_diag_,
                                   one_se ? "CV_1SE_TIK_SVD" : "CV_MIN_TIK_SVD",
                                   l2 * scale_adjust_ien);
                return l2 * scale_adjust_ien;
            }
            default: break;  // unreachable
        }
    }

    double lambda_cv = 0.0;
    const char* method_name = "";
    switch (gvs_control_.lambda2_method) {
        // == SVD-based CV (RidgeCV, JacobiSVD direct ridge) =====================
        case GVSLambda2Method::CV_MIN_SVD: {
            ms::RidgeCV cv;
            cv.set_num_threads(trex_control_.max_inner_threads);
            cv.fit(*X_, y_,
                   gvs_control_.cv_n_folds,
                   gvs_control_.cv_n_lambda,
                   /*lambda_ratio=*/1000.0,
                   resolved_cv_seed_);
            lambda_cv = cv.get_cv_min();
            ms::record_grid_pick(lambda2_cv_diag_, cv.get_index_min(), cv.get_lambdas().size());
            method_name = "CV_MIN_SVD";
            break;
        }
        case GVSLambda2Method::CV_1SE_SVD: {
            // Largest lambda within 1 SE of the CV minimum (SVD path).
            ms::RidgeCV cv;
            cv.set_num_threads(trex_control_.max_inner_threads);
            cv.fit(*X_, y_,
                   gvs_control_.cv_n_folds,
                   gvs_control_.cv_n_lambda,
                   /*lambda_ratio=*/1000.0,
                   resolved_cv_seed_);
            lambda_cv = cv.get_cv_1se();
            ms::record_grid_pick(lambda2_cv_diag_, cv.get_index_1se(), cv.get_lambdas().size());
            method_name = "CV_1SE_SVD";
            break;
        }

        // == CCD-based CV (ElasticNetCV, alpha=0, glmnet-faithful) ===========
        case GVSLambda2Method::CV_MIN_CCD: {
            ms::ElasticNetCV cv;
            cv.set_num_threads(trex_control_.max_inner_threads);
            cv.fit(*X_, y_,
                   /*alpha=*/0.0,
                   gvs_control_.cv_n_folds,
                   gvs_control_.cv_n_lambda,
                   /*lambda_min_ratio=*/-1.0,   // auto: 1e-4 (n>p) or 1e-2 (n<=p)
                   resolved_cv_seed_);
            lambda_cv = cv.get_cv_min();
            // A last-point pick on a deviance-truncated path is benign
            // (see ElasticNetCV::grid_truncated()).
            ms::record_grid_pick(lambda2_cv_diag_, cv.get_index_min(), cv.get_lambdas().size(),
                                 /*upper_edge_benign=*/cv.is_grid_truncated());
            method_name = "CV_MIN_CCD";
            break;
        }
        case GVSLambda2Method::CV_1SE_CCD: {
            // glmnet-faithful 1SE rule via coordinate descent (default). See CV_MIN_CCD.
            ms::ElasticNetCV cv;
            cv.set_num_threads(trex_control_.max_inner_threads);
            cv.fit(*X_, y_,
                   /*alpha=*/0.0,
                   gvs_control_.cv_n_folds,
                   gvs_control_.cv_n_lambda,
                   /*lambda_min_ratio=*/-1.0,
                   resolved_cv_seed_);
            lambda_cv = cv.get_cv_1se();
            ms::record_grid_pick(lambda2_cv_diag_, cv.get_index_1se(), cv.get_lambdas().size(),
                                 /*upper_edge_benign=*/cv.is_grid_truncated());
            method_name = "CV_1SE_CCD";
            break;
        }
        default:
            throw std::logic_error(
                "TRexGVSSelector: unknown GVSLambda2Method.");
    }

    lambda2_cv_diag_.ran = true;

    // Working-scale conversion (see the scale_adjust note above). L2 and
    // NONE (unit-L2-commensurate by contract) need no factor.
    const double scale_adjust =
        (trex_control_.scaling_mode == dn::ScalingMode::ZSCORE && n_ > 1)
            ? static_cast<double>(n_ - 1)
            : 1.0;

    const double lambda2_lars = lambda_cv * static_cast<double>(p_) / 2.0 * scale_adjust;
    warn_if_boundary_pick(lambda2_cv_diag_, method_name, lambda2_lars);
    return lambda2_lars;

}


// ===================================================================================
// Augmentation note
// ===================================================================================
//
// All row augmentation lives inside the solvers:
//   - TSolverENETAug  (EN, Zou-Hastie ridge blocks; R lm_dummy.R GVS_type "EN"),
//   - TSolverIENETAug (IEN, group-indicator block;  R lm_dummy.R GVS_type "IEN").
// GVS only assembles the plain (n x L) MVN dummy blocks below.


// ===================================================================================
// Cluster-aware MVN dummy draw
// ===================================================================================

Eigen::MatrixXd TRexGVSSelector::draw_cluster_dummy_layer(std::mt19937& rng) const {
    // Shared cluster-MVN draw (trex_cluster_dummies.hpp); the draw order is
    // part of the reproducibility contract with TRexTikhonovSelector.
    return cdum::draw_cluster_dummy_layer(n_, p_,
                                       gvs_setup_.clusters_list,
                                       gvs_setup_.cholesky_lower_list,
                                       rng);
}


// ===================================================================================
// Assemble one experiment's plain (n x L) dummy block into `dst`
// ===================================================================================
//
// dst is (n x L) = horzcat of `dummy_layers_[k]`. All augmentation (ridge /
// group-indicator rows) is built inside TSolverENETAug / TSolverIENETAug.
// Column scaling: the caller centers the columns (every variant, norms kept).

template <typename Derived>
void TRexGVSSelector::assemble_dummy_block(std::size_t k,
                                         Eigen::MatrixBase<Derived>& dst) const {

    const auto n = static_cast<Eigen::Index>(n_);
    const auto p = static_cast<Eigen::Index>(p_);

    const auto& layers = dummy_layers_[k];
    Eigen::Index col = 0;
    for (const auto& layer : layers) {
        dst.block(0, col, n, p) = layer;
        col += p;
    }
}


// ===================================================================================
// extract_Phi_contrib_from_path -- accumulate per-experiment phi_T contribution
// ===================================================================================

Eigen::MatrixXd TRexGVSSelector::extract_Phi_contrib_from_path(
    const tsolvers::ad::SparseBetaPath& beta_path,
    std::size_t            p,
    std::size_t            num_dummies,
    std::size_t            T_stop,
    double                 eps,
    bool                   verbose)
{
    const auto p_idx = static_cast<Eigen::Index>(p);
    const auto T_idx = static_cast<Eigen::Index>(T_stop);
    const std::size_t n_steps = beta_path.steps.size();

    Eigen::MatrixXd contrib = Eigen::MatrixXd::Zero(p_idx, T_idx);

    if (num_dummies == 0 || n_steps == 0) return contrib;

    // Active-dummy count per step from the sparse supports (same eps
    // threshold as the former dense row scan).
    std::vector<std::size_t> dummy_count(n_steps, 0);
    for (std::size_t s = 0; s < n_steps; ++s) {
        const auto& st = beta_path.steps[s];
        for (std::size_t e = 0; e < st.idx.size(); ++e) {
            if (st.idx[e] >= p && std::abs(st.val[e]) > eps) {
                ++dummy_count[s];
            }
        }
    }

    // For each t in [1, T_stop], find the FIRST step at which at least t
    // dummy variables are non-zero (first-reach, `>= t`). At that step,
    // every active original feature gets a +1 contribution.
    //
    // Semantics (aligned with the base ExperimentRunner): a
    // recorded step that jumps from t-1 straight to t+1 dummies (a tie
    // batch: simultaneous entries within the solver's lambda tolerance)
    // contributes its support to column t as well as t+1 — the batch is
    // the crossing of every count it skips. This is the only convention
    // under which phi_T does not depend on whether a near-tie happened to
    // be recorded as one step or two. Measured effect vs strict equality:
    // none (demo_03_trex_gvs_study Part 3d, 50 MC,
    // identical at K = 2/5/20); zero columns come from the
    // `found_col == n_steps` branch (the path never reaches t dummies).
    for (std::size_t t = 1; t <= T_stop; ++t) {

        std::size_t found_col = n_steps;
        for (std::size_t s = 0; s < n_steps; ++s) {
            if (dummy_count[s] >= t) {
                found_col = s;
                break;
            }
        }

        if (found_col == n_steps) {
            if (verbose) {
                // Path never reached t active dummies; row stays 0.
            }
            continue;
        }

        // Add indicator of active original features at that step.
        const auto& st = beta_path.steps[found_col];
        for (std::size_t e = 0; e < st.idx.size(); ++e) {
            if (st.idx[e] < p && std::abs(st.val[e]) > eps) {
                contrib(static_cast<Eigen::Index>(st.idx[e]),
                        static_cast<Eigen::Index>(t - 1)) += 1.0;
            }
        }
    }

    return contrib;
}


// ===================================================================================
// Run K experiments (serial), with optional in-memory warm-start across T
// ===================================================================================

TRexGVSSelector::ExpAgg TRexGVSSelector::run_K_experiments(
    std::size_t T_stop,
    std::size_t num_dummies,
    bool        use_warm_start)
{
    const std::size_t K                      = trex_control_.K;
    const auto p_idx     = static_cast<Eigen::Index>(p_);
    const auto T_idx     = static_cast<Eigen::Index>(T_stop);
    const bool ien                           = (gvs_control_.gvs_type == GVSType::IEN);
    const bool ien_native = ien &&
        (trex_control_.solver_type == disp::TSolverType::TIENET);
    const bool en_aug   = (gvs_control_.gvs_type == GVSType::EN &&
                            trex_control_.solver_type == disp::TSolverType::TENET_AUG);

    // Single scaling convention for the whole pipeline: X (base class),
    // dummies D_k (prepare_dummies_for_L_step), and the solvers below all follow
    // trex_control_.scaling_mode. The solvers receive already-scaled X/D_k
    // (normalize=false, intercept=false), so this only governs any internal
    // augmented-column handling; propagating it keeps the convention coherent
    // (mirrors the base-class conversion in trex.cpp buildSolverConfig()).
    // NONE (user-managed, unit-L2-commensurate by contract) maps to L2.
    const tsolvers::ad::TSolverScalingMode solver_scaling =
        (trex_control_.scaling_mode == dn::ScalingMode::ZSCORE)
            ? tsolvers::ad::TSolverScalingMode::ZSCORE
            : tsolvers::ad::TSolverScalingMode::L2;

    // The outcomes of an earlier call are released before this one runs
    last_records_.clear();

    // Per-experiment phi_T contributions; summed after the parallel section.
    std::vector<Eigen::MatrixXd> phi_T_per_k(K);

    // If starting fresh (no warm-start), wipe leftover solver instances.
    // D_solver_bufs_ / D_solver_maps_ are populated by prepare_dummies_for_L_step.
    if (!use_warm_start) {
        solvers_cache_.clear();
        solvers_cache_.resize(K);
    }

    // ---- OpenMP setup (mirror base ExperimentRunner pattern) ------------
    // One owner of the cores: the K-loop takes its team size from the outer
    // option (capped at K) when the experiments are parallel; inside the
    // team every solver stays serial, so no nested team forms.
    const int outer_threads = static_cast<int>(std::min<std::size_t>(
        static_cast<std::size_t>(std::max(1, trex_control_.max_outer_threads)), K));
    [[maybe_unused]] const bool do_parallel =
        trex_control_.parallel_rnd_experiments && (outer_threads > 1);

    // An exception may not leave an OpenMP structured block — even an
    // INACTIVE region (if(false), single thread): the runtime calls
    // std::terminate, killing the host process. Record the first error,
    // drain the remaining iterations, and throw it again after the region
    // (same discipline as the base ExperimentRunner).
    rerr::RegionError first_error;

    #pragma omp parallel if(do_parallel) num_threads(outer_threads)
    {
        #pragma omp for schedule(dynamic)
        for (std::size_t k = 0; k < K; ++k) {
            if (first_error.raised()) { continue; }
            try {

            tsolvers::ad::SparseBetaPath beta_path;

            if (use_warm_start && solvers_cache_[k] != nullptr) {
                // -- Warm-start branch: solver already bound to *D_solver_maps_[k]. --
                solvers_cache_[k]->execute_step(T_stop, /*early_stop=*/true);
                beta_path = solvers_cache_[k]->get_beta_path();

            } else {
                // -- Fresh construction branch:
                //    D_solver_maps_[k] was bound by prepare_dummies_for_L_step
                //    (in-memory or mmap). X_solver_map_ / y_solver_map_ view
                //    the base-normalized X_ and centered y_ for ALL variants;
                //    the augmented solvers build and own their augmented
                //    systems internally.
                std::unique_ptr<tsolvers::ad::TSolverBase> solver;
                // Construction-time options shared by every variant below:
                // the K-loop runs the solvers AS CONSTRUCTED on
                // the pre-normalized X_ / centered y_ (normalize = false).
                tsolvers::ad::TSolverOptions opts;
                opts.lambda2            = lambda2_;
                opts.normalize          = false;
                opts.intercept          = false;
                // X_ and y_ are centered in every mode except NONE, where the
                // control's precentered states it, D_k always: rank n - 1.
                opts.precentered        = (trex_control_.scaling_mode != dn::ScalingMode::NONE)
                                          || trex_control_.precentered;
                opts.verbose            = false;
                opts.scaling_mode       = solver_scaling;
                opts.tenet_aug_use_lars = gvs_control_.tenet_aug_use_lars;
                // Per-experiment deterministic tie-break seed, derived from
                // the selector seed exactly as the base ExperimentRunner does
                // (dispatch_for_experiment); -1 seeds the solver from
                // random_device for unseeded runs. Only consulted
                // when the exchangeable-tie band is on (exch_tie_alpha > 0).
                opts.tie_seed = (seed_ >= 0)
                    ? static_cast<long long>(
                          trex::utils::datageneration::dummygen::mix_seed64(
                              static_cast<std::uint64_t>(seed_), k)
                          & 0x7FFFFFFFULL)
                    : -1LL;
                // The inner split of the cores is the solver's budget; inside
                // the parallel K-loop its regions stay serial anyway.
                opts.n_threads = trex_control_.max_inner_threads;
                // The tolerance of the control (1e-6 by default), as the base selector passes it
                // (trex_solver_dispatch.hpp). The activeness threshold below stays machine epsilon.
                opts.tol = trex_control_.solver_params.tol;
                if (ien_native) {
                    // IEN native: pathwise LARS-IEN (no augmented copies).
                    // X is the shared base-normalized map, D_k was CENTERED
                    // ONLY in prepare_dummies_for_L_step (realized dummy norms
                    // kept, the as-drawn dummy convention), y is centered, so
                    // the solver runs AS CONSTRUCTED with
                    // normalize/intercept=false (in-place normalization of
                    // the shared X across the parallel K loop is forbidden).
                    // The group penalty is absorbed into the Gram /
                    // correlation updates via lambda2 / p_m.
                    solver = std::make_unique<lars::TSolverIENET>(
                        *X_solver_map_,
                        *D_solver_maps_[k],
                        *y_solver_map_,
                        gvs_setup_.assigned_groups,
                        opts
                    );
                } else if (ien) {
                    // IEN aug: the inputs and options of TIENET (center-only D_k, normalize and intercept
                    // false), so both solve one problem in every scaling mode. The wrapper appends the
                    // group-ridge rows to its copies (none at lambda2 = 0), its inner solver is a reader.
                    solver = std::make_unique<lars::TSolverIENETAug>(
                        *X_solver_map_,
                        *D_solver_maps_[k],
                        *y_solver_map_,
                        gvs_setup_.assigned_groups,
                        opts
                    );
                } else if (en_aug) {
                    // EN-aug: Zou-Hastie augmentation inside TSolverENETAug,
                    // run AS CONSTRUCTED (inner normalize=false for
                    // lambda2 > 0): with the pre-normalized unit-scale X and
                    // D_k columns the d1/d2 algebra keeps the augmented
                    // columns unit-scale, reproducing the Gram-based TENET
                    // path to machine precision. normalize/intercept=false
                    // also cover the lambda2 == 0 collapse (data already
                    // externally scaled).
                    solver = std::make_unique<lars::TSolverENETAug>(
                        *X_solver_map_,
                        *D_solver_maps_[k],
                        *y_solver_map_,
                        opts
                    );
                }
                // Plain EN (TENET): LARS-EN path algorithm with Gram-matrix
                // ridge modification (augmentation handled inside the solver).
                else {
                    solver = std::make_unique<lars::TSolverENET>(
                        *X_solver_map_,
                        *D_solver_maps_[k],
                        *y_solver_map_,
                        opts
                    );
                }

                solver->execute_step(T_stop, /*early_stop=*/true);
                beta_path = solver->get_beta_path();
                solvers_cache_[k] = std::move(solver);
            }

            // Per-experiment phi_T contribution (independent slots).
            // Activeness threshold: machine epsilon, NOT eps_ (= solver tol).
            // Same rationale as the base runner (trex.cpp build_runner_config
            // cfg.eps): a tol-sized threshold delays the "T-th dummy entered"
            // milestone. For a solver that reports its minimizers without
            // the Zou-Hastie rescaling it also erases coefficients of scale
            // ~1/(1+lambda2) once lambda2 approaches 1/tol. Punctured dummy
            // counts then zero whole phi columns.
            phi_T_per_k[k] = extract_Phi_contrib_from_path(
                beta_path, p_, num_dummies, T_stop,
                std::numeric_limits<double>::epsilon(), verbose_);

            // Flush this experiment's dirty dummy pages and drop their
            // residency (same contract as the base ExperimentRunner):
            // otherwise the K written D regions stay resident for the whole
            // selector run. The cached solvers keep valid Eigen::Maps into
            // the region — later T-steps simply refault the data from disk.
            if (gvs_use_memory_mapping_) {
                memmap_mgr_->release_residency(k);
            }
            } catch (...) {
                first_error.capture();
            }
        }
    }

    first_error.rethrow();

    // Aggregate per-K contributions.
    Eigen::MatrixXd phi_T_acc = Eigen::MatrixXd::Zero(p_idx, T_idx);
    for (std::size_t k = 0; k < K; ++k) {
        phi_T_acc += phi_T_per_k[k];
    }

    // Keep the outcomes of this call for the jackknife of the FDP estimate
    // (the 0/1 tables as index lists, read only)
    last_records_.assign(K, {});
    for (std::size_t k = 0; k < K; ++k) {
        const Eigen::MatrixXd& contrib = phi_T_per_k[k];
        last_records_[k].resize(static_cast<std::size_t>(contrib.cols()));
        for (Eigen::Index t = 0; t < contrib.cols(); ++t) {
            for (Eigen::Index j = 0; j < contrib.rows(); ++j) {
                if (contrib(j, t) != 0.0) {
                    last_records_[k][static_cast<std::size_t>(t)].push_back(static_cast<std::size_t>(j));
                }
            }
        }
    }

    // Average over K experiments.
    phi_T_acc /= static_cast<double>(K);

    // Combine outputs into a single struct
    ExpAgg out;
    out.phi_T_mat = std::move(phi_T_acc);
    out.Phi       = out.phi_T_mat.col(T_idx - 1);
    return out;
}


// ===================================================================================
// take_experiment_records override -- the outcomes of the last K-loop
// ===================================================================================

tc::fj::ExperimentRecords TRexGVSSelector::take_experiment_records() {
    tc::fj::ExperimentRecords records = std::move(last_records_);
    last_records_.clear();
    return records;
}


// ===================================================================================
// evaluate_step override -- used by inherited run_tloop
// ===================================================================================

TRexGVSSelector::StepView TRexGVSSelector::evaluate_step(
    std::size_t            num_dummies,
    std::size_t            T_stop,
    bool                   use_warm_start,
    tc::er::ExperimentStrategy /*strategy*/,
    std::size_t            /*seed_factor*/,
    std::size_t            /*existing_on_disk*/)
{
    StepView view;

    auto agg = run_K_experiments(T_stop, num_dummies, use_warm_start);

    view.exp_results.phi_T_mat = std::move(agg.phi_T_mat);
    view.exp_results.Phi       = view.exp_results.phi_T_mat.col(
        static_cast<Eigen::Index>(T_stop) - 1);

    view.Phi       = view.exp_results.Phi;
    view.Phi_prime = compute_Phi_prime(view.exp_results.phi_T_mat,
                                     view.exp_results.Phi,
                                     num_dummies);
    view.FDP_hat   = compute_FDP_hat(voting_grid_, view.exp_results.Phi,
                                   view.Phi_prime);
    return view;
}


// ===================================================================================
// L-loop hook: cluster-aware dummy generation.
// Strategies handled: STANDARD, HCONCAT, SKIPL, SEEDED.
//   - STANDARD / SKIPL / SEEDED : redraw all LL layers from scratch.
//   - HCONCAT                   : append one fresh layer per L-iteration.
// ===================================================================================

void TRexGVSSelector::prepare_dummies_for_L_step(LStepContext& ctx)
{
    const std::size_t K     = trex_control_.K;
    const std::size_t LL    = ctx.L_iter;

    // Fresh dummy data invalidates the cached solvers. Clear them BEFORE the
    // dummy buffers they view are reassigned below, so no dangling view
    // exists even transiently (same contract as the base-class L-loop hook).
    solvers_cache_.clear();
    solvers_cache_.resize(K);

    const auto n_idx = static_cast<Eigen::Index>(n_);

    // Three of the four supported strategies follow the redraw-all path.
    // HCONCAT is the only append-only strategy. PERMUTATION variants are
    // rejected in the constructor and trigger a defensive throw here.
    bool redraw_all = false;
    switch (trex_control_.lloop_strategy) {
        case tc::LLoopStrategy::STANDARD:
        case tc::LLoopStrategy::SKIPL:
        case tc::LLoopStrategy::SEEDED:
            redraw_all = true;
            break;
        case tc::LLoopStrategy::HCONCAT:
            redraw_all = false;
            break;
        case tc::LLoopStrategy::PERMUTATION:
        case tc::LLoopStrategy::PERMUTATION_SEEDED:
        default:
            throw std::logic_error("TRexGVSSelector: unsupported L-loop strategy.");
    }

    // (Re)allocate the per-experiment layer cache on first iteration.
    // SKIPL only ever calls this hook once with LL = max_dummy_multiplier,
    // so the LL == 1 trigger generalises to "first call this select()".
    if (LL == 1 || dummy_layers_.size() != K) {
        dummy_layers_.assign(K, {});
    }

    // Deterministic per-(k, LL) RNG stream seeded from `seed_`.
    const std::uint64_t base_seed = (seed_ < 0)
        ? static_cast<std::uint64_t>(std::random_device{}())
        : static_cast<std::uint64_t>(seed_);

    // ---- Generate / extend per-experiment dummy layers -------------------
    for (std::size_t k = 0; k < K; ++k) {

        // Shared full-state seed_seq stream (trex_cluster_dummies.hpp) —
        // the same recipe the DummyGenerator cluster mode uses, so equal
        // (seed, k, LL) means bit-identical draws across GVS and the
        // Tikhonov selector. See make_layer_stream for the rationale.
        std::mt19937 rng = cdum::make_layer_stream(base_seed, k, LL);

        if (redraw_all) {
            // Redraw all LL layers from scratch.
            dummy_layers_[k].clear();
            dummy_layers_[k].reserve(LL);
            for (std::size_t li = 0; li < LL; ++li) {
                dummy_layers_[k].push_back(draw_cluster_dummy_layer(rng));
            }
        } else {
            // HCONCAT: append one fresh layer per L-iteration.
            while (dummy_layers_[k].size() < LL) {
                dummy_layers_[k].push_back(draw_cluster_dummy_layer(rng));
            }
        }
    }

    // ---- (Re)build solver-side D buffers ----------------------------------
    // ALL variants keep the realized dummy column norms (the as-drawn dummy
    // convention below — the chi fluctuation of the MVN draw is part of the dummy null
    // distribution; erasing it made dummies systematically less competitive
    // and inflated the realized FDR). The dummy columns of every variant are
    // CENTERED ONLY here: the solvers run with normalize/intercept=false on
    // the shared pre-normalized X and must not touch its data, and both IEN
    // solvers receive the same block.
    if (gvs_use_memory_mapping_) {
        // Memory-mapped path: write directly into the per-K mmap buffers
        // pre-allocated in on_select_begin() (n rows each).
        D_solver_bufs_.clear();
        D_solver_maps_.clear();
        D_solver_maps_.resize(K);
        for (std::size_t k = 0; k < K; ++k) {
            auto dmap = memmap_mgr_->get_D_map(k, ctx.num_dummies);
            if (dmap.rows() != n_idx) {
                throw std::logic_error(
                    "TRexGVSSelector: the memory-mapped dummy matrix must have n rows. Got: " +
                    std::to_string(dmap.rows()) + " rows, n = " + std::to_string(n_idx));
            }
            assemble_dummy_block(k, dmap);
            // The as-drawn dummy convention: dummies enter the solver centered
            // only, with NO per-column norm equalization. The cluster-MVN draw
            // already carries the correct population scale (Sigma_m computed
            // on the normalized X_); its random realized column norms are an
            // essential part of the dummy null distribution. Exactly
            // unit-normalizing each dummy column erased that fluctuation and
            // made dummies systematically less competitive in the EN path --
            // measured on the trex_spca rdump10 head-to-head (identical X and
            // lambda2): PC1 FDR inflated from ~0.10 (the 1.x versions of the R
            // package, which keep the fluctuation) to ~0.13. Center-only matches
            // their pipeline (dummies are centered by the augmented scale() there).
            // Applies to every variant, EN and IEN, pathwise and augmented.
            dmap.rowwise() -= dmap.colwise().mean();
            // Bind the long-lived Map for run_K_experiments. The owning
            // storage is the mmap file managed by memmap_mgr_.
            D_solver_maps_[k] = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(
                dmap.data(), dmap.rows(), dmap.cols());
        }
    } else {
        // In-memory path.
        D_solver_bufs_.assign(K, Eigen::MatrixXd(
            n_idx, static_cast<Eigen::Index>(ctx.num_dummies)));
        D_solver_maps_.clear();
        D_solver_maps_.resize(K);
        for (std::size_t k = 0; k < K; ++k) {
            assemble_dummy_block(k, D_solver_bufs_[k]);
            // Center-only, as-drawn norms — see the
            // memory-mapped branch above for the full rationale.
            D_solver_bufs_[k].rowwise() -=
                D_solver_bufs_[k].colwise().mean();
            D_solver_maps_[k] = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(
                D_solver_bufs_[k].data(),
                D_solver_bufs_[k].rows(),
                D_solver_bufs_[k].cols());
        }
    }

    // Drain the layer cache for the redraw-all strategies: the assembled
    // solver blocks (D_solver_bufs_ / mmap regions) are now the single
    // authoritative copy, and the next L-iteration rebuilds the layers from
    // scratch anyway. Keeping them would double the in-memory footprint
    // (and in mmap mode hold a full K x n x num_dummies RAM copy NEXT TO
    // the mapped files). HCONCAT is the one strategy that genuinely needs
    // the retained layers (it appends to them next iteration).
    if (redraw_all) {
        for (std::size_t k = 0; k < K; ++k) {
            dummy_layers_[k].clear();
            dummy_layers_[k].shrink_to_fit();
        }
    }

    ctx.existing_on_disk = 0;

    if (verbose_) {
        std::ostringstream oss;
        oss.imbue(std::locale::classic());
        oss << "GVS L = " << std::setw(2) << LL
            << " | num_dummies = " << ctx.num_dummies;
        print_progress(oss.str());
    }
}


// ===================================================================================
// on_select_begin -- pre-L-loop variant setup
// ===================================================================================

void TRexGVSSelector::on_select_begin() {

    // 1. Group structure (Sigma_m, L_m, IEN_cl_id_vectors).
    if (verbose_) { print_progress("GVS: Setting up group structure..."); }
    setup_gvs();

    if (verbose_) {
        print_progress("GVS: Method = " + gvs_setup_.hc_linkage_used +
                      ", M = " + std::to_string(gvs_setup_.num_groups));
    }

    // 2. lambda2 (LARS units). Timed here rather than inside
    //    compute_lambda2(), so a CV tuner's cost is attributable on its own
    //    instead of hiding inside the first solver run.
    {
        const auto t0 = std::chrono::steady_clock::now();
        lambda2_ = compute_lambda2();
        lambda2_cv_diag_.seconds =
            std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
    }
    if (verbose_) {
        std::ostringstream oss;
        oss.imbue(std::locale::classic());
        oss << "GVS: lambda2 (LARS units) = " << lambda2_;
        print_progress(oss.str());
    }

    // 3. Solver-side Maps over X_ and y_ (all variants; the augmented
    //    solvers TENETAug / TIENETAug build and own their augmented systems
    //    internally). Heap-allocated so the Map objects outlive any cached
    //    solver holding pointers to them.
    X_solver_map_ = std::make_unique<Eigen::Map<Eigen::MatrixXd>>(
        X_->data(), X_->rows(), X_->cols());
    y_solver_map_ = std::make_unique<Eigen::Map<Eigen::VectorXd>>(
        y_.data(), y_.size());

    // 4. Allocate per-K memory-mapped D files at max size if requested.
    //    shared=false: GVS draws per-experiment distinct MVN dummies, so
    //    each k requires its own backing file (also a prerequisite for the
    //    parallel-K loop in run_K_experiments). Rows = n for all variants
    //    (the files hold the plain dummy blocks; augmented buffers are
    //    solver-owned).
    //    WARNING: do NOT align this with the base class's shared-file
    //    heuristic (shared=true for SEEDED) — GVS's T-steps reuse the
    //    per-k regions with NO rewrite (evaluate_step ignores
    //    existing_on_disk entirely), so a shared file would hand every
    //    experiment the LAST experiment's dummies, the exact stale-dummy
    //    bug once fixed in the core T-loop.
    if (gvs_use_memory_mapping_) {
        const std::size_t max_dummies = trex_control_.max_dummy_multiplier * p_;
        memmap_mgr_ = std::make_unique<mm::MemmapManager>(
            n_, max_dummies, trex_control_.K, /*shared=*/false, verbose_);
        memmap_mgr_->initialize();
    }
}


// ===================================================================================
// finalize_selection_result -- widen into TRexGVSResult + GVS-side cleanup
// ===================================================================================

tc::TRexResult TRexGVSSelector::finalize_selection_result(
    tc::TRexResult&& base_result)
{
    // Copy base fields into the persistent GVS result.
    gvs_result_.selected_var   = base_result.selected_var;
    gvs_result_.selected_indices = base_result.selected_indices;
    gvs_result_.v_thresh       = base_result.v_thresh;
    gvs_result_.R_mat          = base_result.R_mat;
    gvs_result_.T_stop         = base_result.T_stop;
    gvs_result_.T_star         = base_result.T_star;
    gvs_result_.num_dummies    = base_result.num_dummies;
    gvs_result_.dummy_multiplier_L = dummy_multiplier_L_;
    gvs_result_.Phi_prime      = base_result.Phi_prime;
    gvs_result_.voting_grid    = base_result.voting_grid;
    gvs_result_.FDP_hat_mat    = base_result.FDP_hat_mat;
    gvs_result_.Phi_mat        = base_result.Phi_mat;
    gvs_result_.mean_FDP_hat   = base_result.mean_FDP_hat;
    gvs_result_.sd_FDP_hat     = base_result.sd_FDP_hat;

    // GVS-specific fields.
    gvs_result_.lambda2_used   = lambda2_;
    gvs_result_.lambda2_cv_diagnostics     = lambda2_cv_diag_;
    gvs_result_.gvs_type       = gvs_control_.gvs_type;
    gvs_result_.num_groups   = gvs_setup_.num_groups;
    gvs_result_.hc_linkage_used = gvs_setup_.hc_linkage_used;
    gvs_result_.assigned_groups     = gvs_setup_.assigned_groups;
    gvs_result_.group_labels   = gvs_setup_.group_labels;

    if (verbose_) {
        print_progress("GVS: Selection complete. Selected " +
                      std::to_string(get_num_selected()) + " variables.");
    }

    // GVS-specific cleanup: solver cache first (solvers view the D buffers
    // and the X/y Maps), then buffers and Maps. Base `select()` will
    // subsequently run warm_start_mgr_/memmap cleanup and denormalize X.
    solvers_cache_.clear();
    D_solver_bufs_.clear();
    D_solver_maps_.clear();
    X_solver_map_.reset();
    y_solver_map_.reset();
    dummy_layers_.clear();

    // Return the (also-updated) base-sliced result.  We propagate the
    // dummy_multiplier_L the GVS hook has just resolved so any base consumer
    // that inspects the TRexResult sees the correct value.
    base_result.dummy_multiplier_L = dummy_multiplier_L_;
    return base_result;
}


// ===================================================================================
} /* End of namespace trex::trex_selector_methods::ad::trex_gvs */
// ===================================================================================
