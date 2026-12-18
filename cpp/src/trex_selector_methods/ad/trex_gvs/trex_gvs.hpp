// ===================================================================================
// trex_gvs.hpp
// ===================================================================================
#ifndef TREX_SELECTOR_METHODS_TREX_GVS_HPP
#define TREX_SELECTOR_METHODS_TREX_GVS_HPP
// ===================================================================================
/**
 * @file trex_gvs.hpp
 *
 * @brief Grouped Variable Selection T-Rex (T-Rex+GVS) Selector.
 *
 * @details
 *  Extends the base class TRexSelector with cluster-aware multivariate-normal
 *  dummy generation and one of two selection policies. All augmentation is
 *  ENCAPSULATED IN THE SOLVERS: GVS always hands the solver the plain
 *  (n x p) design X_, the plain (n x L) MVN dummy block D_k, and the centered
 *  response y_.
 *
 *    - GVSType::EN    Elastic-Net penalty for grouped variable selection.
 *                     The concrete solver is solver_type of the control:
 *
 *                     - TSolverType::TENET (default) — Gram-based EN
 *                       (TSolverENET): a pathwise LARS-EN solver that absorbs
 *                       the ridge penalty via a Cholesky update on
 *                       X_A^T X_A + lambda2*I (Zou & Hastie, 2005).
 *
 *                     - TSolverType::TENET_AUG — augmented-LASSO formulation
 *                       (TSolverENETAug; Machkour et al. 2022, 2023). The
 *                       solver internally builds the Zou-Hastie system
 *                         X_aug = d2 * [ X ; d1*I_p ; 0_L ],
 *                         D_aug = d2 * [ D ; 0_p ; d1*I_L ],
 *                         y_aug = [ y ; 0_{p+L} ],
 *                       with d1 = sqrt(lambda2), d2 = 1/sqrt(1+lambda2), and
 *                       runs an inner T-LASSO (or pure T-LARS when
 *                       `tenet_aug_use_lars` is set) on it AS CONSTRUCTED —
 *                       for pre-normalized unit-scale X and D columns the
 *                       augmented columns are already unit-scale by the d1/d2
 *                       algebra, and this exactly reproduces the Gram-based
 *                       TENET path (verified to machine precision; see
 *                       tsolver_enet_aug.hpp). GVS therefore passes the SAME
 *                       pre-normalized D_k as for plain TENET.
 *
 *    - GVSType::IEN   Informed Elastic Net (Machkour et al., CAMSAP 2023).
 *                     Two mathematically equivalent solver variants,
 *                     chosen via solver_type (the default TENET stands
 *                     for TIENET):
 *                       * TIENET (native pathwise): LARS-IEN absorbs the
 *                         group penalty into the Gram / correlation updates
 *                         (no augmented copies). GVS passes the center-only
 *                         dummy block and the solver runs AS CONSTRUCTED.
 *                       * TIENET_AUG: the solver internally builds the
 *                         group-informed Lasso-type system of Theorem 1
 *                           X_aug = [ X ; B ]  (M extra rows; B(m, .) =
 *                                 (sqrt(lambda2)/sqrt(p_m)) on cluster-m cols),
 *                           D_aug = [ D ; B tiled once per dummy layer ],
 *                           y_aug = [ y ; 0_M ],
 *                         and runs an inner T-LASSO. GVS passes it the
 *                         same center-only dummy block and the same
 *                         options as TIENET, so both solve one problem
 *                         in every scaling mode.
 *                     Both receive the 0-based cluster assignment from
 *                     the one-time clustering of X.
 *
 *    Reassembly rule (ALL variants): the per-experiment cluster-aware MVN
 *    dummy block D_k is (re)assembled every L-iteration because num_dummies
 *    (L) changes; fresh solvers are then constructed at T = 1.
 *
 *    Column scaling: X_ is centered + rescaled by the base class
 *    (ScalingMode::L2 or ZSCORE). ALL dummy blocks keep their realized
 *    column norms (chi fluctuation = part of the dummy null; the as-drawn
 *    dummy convention): every block is centered (only) before it is handed
 *    to the solver.
 *
 *  Design notes:
 *  ------------
 *    - GVS does NOT use the inherited `DummyGenerator` or `ExperimentRunner`.
 *      It owns a private K-experiment loop, a private per-experiment
 *      dummy-layer cache, and a private warm-start cache of in-memory solvers
 *      (TENET / TENETAug / TIENET / TIENETAug). The
 *      inherited `MemmapManager` IS
 *      reused (re-allocated in `on_select_begin()` with n rows, and torn down
 *      by the base class at the end of `select()`); see `gvs_use_memory_mapping_`.
 *
 *    - Supported L-loop strategies:
 *      `LLoopStrategy::STANDARD`, `HCONCAT`, `SKIPL`, and `SEEDED`.
 *      `STANDARD` and `SEEDED` are equivalent inside GVS (the overridden
 *      `evaluate_step` consumes `D_solver_bufs_` rather than streaming dummies from disk).
 *      This equivalence includes the MEMORY profile: GVS keeps one dummy
 *      buffer (or one mmap file) per experiment under both, so SEEDED's
 *      usual one-matrix-at-a-time saving does not apply here.
 *      `SKIPL` collapses to a single L-iter with LL = max_dummy_multiplier.
 *      `PERMUTATION` and `PERMUTATION_SEEDED` are rejected because row permutation
 *      would destroy the per-cluster MVN covariance structure that GVS dummies
 *      are designed to mirror.
 *
 *    - Memory mapping is supported uniformly across all four allowed L-loop strategies.
 *      When enabled, K independent (non-shared) D files are allocated up-front
 *      in `on_select_begin()` with n rows (the solvers own any augmented
 *      buffers internally); each L-loop step fills the per-K columns in place
 *      via `assemble_dummy_block`.
 *
 *    - The lambda2 ridge parameter is resolved as follows:
 *        * lambda2 <  0 (default -1): "not supplied" sentinel ->
 *          auto-computed via k-fold CV on the centered +
 *          z-score/L2-normalised (X, y). The EN-shaped tuners (CV_*_SVD /
 *          CV_*_CCD) convert by p / 2 to LARS units (as `lm_dummy` of the
 *          1.x versions of the R package does);
 *          the IEN-geometry tuners (CV_*_IEN_CCD / CV_*_TIK_SVD) return
 *          lambda2 on the SOLVER scale directly (no p/2 conversion, only
 *          the ZSCORE working-scale factor);
 *        * lambda2 == 0: degenerate case -> pure T-LASSO (no ridge), with a warning;
 *        * lambda2 >  0: fixed ridge penalty.
 *
 *  Indexing convention:
 *    - All cluster IDs and column indices are 0-based throughout the C++ API.
 *      Users coming from R must pass `groups - 1L`.
 */
// ===================================================================================

// std includes
#include <cstddef>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include <optional>
#include <type_traits>
#include <utility>

// Eigen includes
#include <Eigen/Dense>

// TRex base class
#include <trex_selector_methods/ad/trex_core/trex.hpp>

// Solver dispatch (constants + SolverConfig)
#include <trex_selector_methods/ad/trex_utils/trex_solver_dispatch.hpp>

// Hierarchical clustering (Route 2 -- auto-cluster from |cor(X)|)
#include <ml_methods/clustering/hierarchical/agglomerative/agglomerative_dispatcher.hpp>
#include <ml_methods/clustering/hierarchical/agglomerative/agglomerative_types.hpp>
#include <ml_methods/clustering/hierarchical/agglomerative/dendrogram_utils.hpp>
#include <ml_methods/clustering/hierarchical/agglomerative/distance_policy.hpp>
#include <ml_methods/model_selection/lambda2_cv_diagnostics.hpp>

// Solver base for warm-start cache
#include <tsolvers/ad/tsolver_base.hpp>

// ===================================================================================

namespace trex::trex_selector_methods::ad::trex_gvs {

// Namespace aliases
namespace tc  = trex::trex_selector_methods::ad::trex_core;
namespace disp = trex::trex_selector_methods::ad::utils::solver_dispatch;
namespace hac = trex::ml_methods::clustering::hierarchical::agglomerative;
namespace ms  = trex::ml_methods::model_selection;

// ===================================================================================
// Enums
// ===================================================================================

/**
 * @brief Penalty of the grouped selection of T-Rex+GVS.
 */
enum class GVSType {
    /** @brief Ordinary Elastic Net; solver_type of the control names TENET or TENET_AUG. */
    EN,
    /** @brief Informed Elastic Net. Solver variant chosen via
     *  solver_type of the control: TIENET (native pathwise LARS-IEN) or
     *  TIENET_AUG (group-informed row-augmented system built inside
     *  TSolverIENETAug). */
    IEN
};


/**
 * @brief Old name of the solver enumeration of the EN track, kept for one release.
 * @details `solver_type` of TRexGVSControl names the solver on both tracks, so the values TENET and
 *  TENET_AUG are those of TSolverType.
 * @deprecated Use TSolverType and `solver_type` of the control.
 */
using ENSolverType [[deprecated("Use TSolverType and solver_type of the control")]] = disp::TSolverType;


/**
 * @brief Selection rule for the ridge regularisation parameter `lambda2`
 *        when no user-supplied value is given.
 *
 * @details
 *   EN-shaped methods (both tracks):
 *   - `CV_1SE_SVD` / `CV_MIN_SVD` : ridge CV via `RidgeCV` (JacobiSVD);
 *                 for numerical validation.
 *   - `CV_1SE_CCD` / `CV_MIN_CCD` : glmnet-faithful coordinate-descent ridge CV
 *                 (`ElasticNetCV`, alpha=0) with glmnet's fdev/devmax path
 *                 early-termination. Reproduces `cv.glmnet(alpha=0)` lambda.min exactly
 *                 and lambda.1se within CV fold noise; returns lambda on glmnet's
 *                 reported scale, so the p/2 factor converts to LARS units as
 *                 `lm_dummy` of the 1.x versions of the R package does.
 *
 *   IEN-geometry methods (`gvs_type == IEN` only — they consume the group
 *   structure; the selected lambda2 is on the SOLVER scale and needs NO p/2
 *   conversion, only the ZSCORE working-scale factor):
 *   - `CV_1SE_IEN_CCD` / `CV_MIN_IEN_CCD` : coordinate-descent IEN CV
 *                 (`ienet_cv_ccd`): per lambda2 candidate the full lambda_1
 *                 path is fitted per fold and profiled out. Well-posed in any
 *                 p/n regime — the recommended IEN tuner.
 *   - `CV_1SE_TIK_SVD` / `CV_MIN_TIK_SVD` : analytic generalized-Tikhonov
 *                 ridge CV (`tikhonov_cv_svd`, lambda_1 = 0 backbone).
 *                 Exact for n > p; in the p - M >= n_train regime the
 *                 prediction-CV curve is structurally uninformative
 *                 (contrast interpolation) — a warning is logged and the
 *                 IEN_CCD tuner should be preferred there.
 */
enum class GVSLambda2Method {
    /** @brief JacobiSVD direct ridge CV, 1SE. */
    CV_1SE_SVD,
    /** @brief JacobiSVD direct ridge CV, min. */
    CV_MIN_SVD,
    /** @brief Coordinate-descent ridge CV, glmnet-faithful 1SE. */
    CV_1SE_CCD,
    /** @brief Coordinate-descent ridge CV, glmnet-faithful min. */
    CV_MIN_CCD,
    /** @brief IEN-geometry coordinate-descent CV (lambda1 profiled), 1SE. */
    CV_1SE_IEN_CCD,
    /** @brief IEN-geometry coordinate-descent CV (lambda1 profiled), min. */
    CV_MIN_IEN_CCD,
    /** @brief Generalized-Tikhonov SVD ridge CV (IEN geometry), 1SE. */
    CV_1SE_TIK_SVD,
    /** @brief Generalized-Tikhonov SVD ridge CV (IEN geometry), min. */
    CV_MIN_TIK_SVD
};

/** @brief Old name of GVSLambda2Method.
 *  @deprecated Use GVSLambda2Method. */
using LambdaSelectionMethod [[deprecated("Use GVSLambda2Method")]] = GVSLambda2Method;


// ===================================================================================
// Control Parameters
// ===================================================================================

/**
 * @brief Control of the T-Rex+GVS selector: the settings of the base control and the
 *        GVS-specific ones on one level.
 * @details `solver_type` names the solver on both tracks: TENET or TENET_AUG with `GVSType::EN`,
 *  TIENET or TIENET_AUG with `GVSType::IEN`. Its default TENET stands for TIENET on the IEN track,
 *  as the default of `lambda2_method` stands for the IEN rule there. Any other solver is refused.
 *  The L-loop strategies PERMUTATION and PERMUTATION_SEEDED of `lloop_strategy` are refused as
 *  well, because a row permutation destroys the covariance of the dummies within a cluster.
 */
struct TRexGVSControl : tc::TRexControl {

    /** @brief A fresh control names the solver TENET, where the base control names TLARS; on the IEN
     *  track the selector reads this default as TIENET. */
    TRexGVSControl() { solver_type = disp::TSolverType::TENET; }

    /** @brief Penalty of the grouped selection: EN (elastic net) or IEN
     *  (informed elastic net). Default: EN.
     */
    GVSType gvs_type = GVSType::EN;

    /** @brief Correlation threshold of the automatic clustering, in [0, 1]
     *  (only when groups are not provided). The dendrogram is cut at the height
     *  1 - corr_max. With Single linkage (default) no two variables of
     *  different clusters correlate above corr_max. With Complete linkage
     *  every two variables of one cluster correlate at least at corr_max,
     *  and variables of different clusters can exceed it.
     *
     *  Default 0.5 matches the 1.x versions of the R package
     *  (`trex(..., corr_max = 0.5)`). The EUSIPCO 2022 T-Rex+GVS paper used
     *  rho_thresh = 1/3 for its GWAS experiments. Supply that value to
     *  reproduce them.
     */
    double corr_max = 0.5;

    /** @brief Linkage of the hierarchical clustering (default: SINGLE). Used
     *  when no groups are supplied.
     *  Supported: SINGLE, COMPLETE, AVERAGE (UPGMA), WPGMA (McQuitty).
     *  Ward is rejected, because its update is valid for squared Euclidean
     *  distances only and the correlation distance 1 - |cor| is not Euclidean.
     *  The centroid and median linkages are rejected as well, because they
     *  are not reducible.
     */
    hac::LinkageMethod hc_linkage = hac::LinkageMethod::SINGLE;

    /** @brief User-supplied lambda2.
     *  - `< 0` (default `-1.0`): sentinel meaning "not supplied"; triggers
     *    auto-computation via `lambda2_method`. The EN-shaped tuners scale
     *    the CV pick by p / 2 to LARS units; the IEN-geometry tuners return
     *    it on the solver scale directly (see `GVSLambda2Method`).
     *  - `== 0`: fixed degenerate case -> pure TLASSO (no ridge penalty), with a
     *    warning, because 0 is no request for the automatic choice.
     *  - `> 0` : fixed ridge penalty.
     *
     *  A supplied value refers to the scale of the standardized columns.
     *  Under ScalingMode::ZSCORE the columns have the squared norm n - 1, so
     *  the same shrinkage needs the value times n - 1.
     *
     *  A negative sentinel (rather than NaN) is used so the value stays
     *  well-defined under aggressive floating-point optimisation. NaN and
     *  infinity are refused at construction.
     */
    double lambda2 = -1.0;

    /** @brief Selection rule for auto-computing `lambda2` when `lambda2 < 0`.
     *         Options (see the `GVSLambda2Method` enum for details):
     *          - CV_1SE_SVD / CV_MIN_SVD : JacobiSVD ridge CV (RidgeCV);
     *            for numerical validation.
     *          - CV_1SE_CCD / CV_MIN_CCD : glmnet-faithful coordinate-descent ridge CV
     *            (ElasticNetCV, alpha=0) with glmnet's fdev/devmax path early
     *            stopping. Default: CV_1SE_CCD; on the IEN track the
     *            constructor turns this default into CV_1SE_IEN_CCD (the
     *            same rule on every surface), and the IEN-geometry rules
     *            are refused on the EN track.
     *          - CV_1SE_IEN_CCD / CV_MIN_IEN_CCD : IEN-geometry profiled CV
     *            (ienet_cv_ccd); gvs_type = IEN only, solver scale.
     *          - CV_1SE_TIK_SVD / CV_MIN_TIK_SVD : analytic generalized-
     *            Tikhonov CV (tikhonov_cv_svd); gvs_type = IEN only, solver
     *            scale, refused in the contrast-interpolating wide regime.
     */
    GVSLambda2Method lambda2_method = GVSLambda2Method::CV_1SE_CCD;

    /** @brief Number of folds for k-fold cross-validation used by the
     *  `lambda2_method` CV paths, in [2, n]. Default: 10 (matches R's
     *  `cv.glmnet`). When a rule will choose lambda2, the selector checks the
     *  folds and the grid sizes of the rule at construction.
     */
    int cv_n_folds = 10;

    /** @brief Number of points on the lambda2 grid of the rules CV_*_SVD,
     *  CV_*_CCD and CV_*_TIK_SVD. Default: 100, the grid length of cv.glmnet
     *  and of TRexTikhonovControl. TRexSPCAControl sets 1000. The rules
     *  CV_*_IEN_CCD use cv_n_lambda2.
     */
    Eigen::Index cv_n_lambda = 100;

    /** @brief Number of points on the geometric lambda2 grid searched by
     *  the IEN-geometry 2D tuner (CV_*_IEN_CCD). The scan is warm-started
     *  across the lambda2 grid with glmnet-style path truncation decided
     *  by a full-data reference scan (cv.glmnet grid-once semantics), so
     *  the cost grows sublinearly in this value. Default: 100 — resolution
     *  parity with the tuner's internal lambda_1 path and glmnet's nlambda.
     */
    Eigen::Index cv_n_lambda2 = 100;

    /** @brief Length of the internal lambda_1 path of the IEN-geometry 2D
     *  tuner (CV_*_IEN_CCD). lambda_1 is a NUISANCE parameter there — it is
     *  profiled out and only has to keep the contrast space well-posed — so
     *  it does not need glmnet's nlambda = 100 resolution. Cost in this
     *  value is U-shaped (coarser steps degrade the pathwise warm starts
     *  faster than the point count falls); 40 is the smallest length that
     *  still reproduces the 100-point grid's lambda2 picks exactly.
     *  Default: 40.
     */
    Eigen::Index cv_n_lambda1 = 40;

    /** @brief Support cap of the IEN-geometry 2D tuner (CV_*_IEN_CCD) as a
     *  fraction of the smallest CV fold's training size n_train_min: the
     *  full-data reference scan stops each lambda_1 path at the first point
     *  with more than floor(cv_dfmax_ratio * n_train_min) nonzero
     *  coefficients (glmnet `dfmax`). `<= 0` disables the cap. Larger values
     *  allow larger supports at a higher tuner cost (past nnz ~ n_train the
     *  coordinate descent slows sharply). Must be finite. Default: 0.8.
     */
    double cv_dfmax_ratio = 0.8;

    /** @brief Seed for the deterministic fold-permutation RNG used by the
     *  `lambda2_method` CV paths.
     *
     *  -  `-1` (default): derived from the field `seed` of this control —
     *      deterministic when `seed >= 0`, hardware-entropy when `seed < 0`.
     *  - `>= 0`: explicit fold seed; overrides `seed` for CV only.
     */
    int cv_seed = -1;

    /** @brief Optional prior cluster assignment: one ID per variable (length
     *  p), numbered 0 to M - 1 without gaps. Empty (default) triggers
     *  Route 2 (auto-cluster). The field of the same name of the T-Rex+DA
     *  control has another form, a list of label vectors.
     */
    std::vector<Eigen::Index> prior_groups;

    /** @brief Optional human-readable cluster names; size must equal the
     *  number of unique cluster IDs (M). Empty (default) is allowed.
     */
    std::vector<std::string> group_labels;

    /** @brief Diagnostic option for the augmented solvers
     *  (`solver_type` TENET_AUG, or TIENET_AUG with `gvs_type == IEN`). When true, the augmented system is
     *  solved with a pure-LARS inner solver (never drops variables, matching
     *  `trex(type = "lar")` of the 1.x versions of the R package) instead of
     *  the default LARS-LASSO inner solver. Ignored for plain TENET and the
     *  native pathwise TIENET. Default: false.
     */
    bool tenet_aug_use_lars = false;
};

/** @brief Old name of TRexGVSControl.
 *  @deprecated Use TRexGVSControl. */
using TRexGVSControlParameter [[deprecated("Use TRexGVSControl")]] = TRexGVSControl;

/**
 * @brief Resolves the defaults of a T-Rex+GVS control by its track and checks its own fields.
 *
 * @details On the IEN track the default solver TENET becomes TIENET and the default rule CV_1SE_CCD
 *          becomes CV_1SE_IEN_CCD. Checked are the solver and the rule against the track, the L-loop
 *          strategy, corr_max, the linkage, lambda2, the sizes of a cross-validation that will run,
 *          cv_dfmax_ratio and the prior groups. TRexGVSSelector runs it inside the base constructor,
 *          behind the checks of the base and before X is standardized. TRexSPCASelector runs it at
 *          construction on the GVS part of its control.
 *
 * @param gvs_control The control.
 * @param n Number of observations.
 * @param p Number of predictors.
 * @param selector Name of the selector, the prefix of the text.
 *
 * @throws std::invalid_argument for a value out of range or a choice that does not fit the track.
 */
void resolve_and_validate_gvs_control(TRexGVSControl& gvs_control, std::size_t n, std::size_t p,
                                      const char* selector = "TRexGVSSelector");


// ===================================================================================
// GVS Setup Result (internal, populated once per select())
// ===================================================================================

/**
 * @brief Pre-computed group structure. Contains deterministic functions of X (or of
 *        the user-supplied prior groups).
 */
struct GVSSetupResult {

    /** @brief Per-cluster column indices into X (0-based). Length M. */
    std::vector<std::vector<Eigen::Index>> clusters_list;

    /** @brief Per-cluster size p_m = clusters_list[m].size(). Length M. */
    std::vector<std::size_t> cluster_sizes;

    /** @brief Per-cluster lower-triangular Cholesky factor L_m of Sigma_m.
     *  Pre-computed once so that MVN draws cost only one matrix-multiplication.
     */
    std::vector<Eigen::MatrixXd> cholesky_lower_list;

    /** @brief (M x p) binary support matrix.
     *  Row m is the indicator vector 1_m of cluster m.
     */
    Eigen::MatrixXd IEN_cl_id_vectors;

    /** @brief Number of clusters M. */
    std::size_t num_groups = 0;

    /** @brief Group labels carried through from the control parameters.
     *  Allowed to be empty.
     */
    std::vector<std::string> group_labels;

    /** @brief Linkage method used; "prior" if Route 1. */
    std::string hc_linkage_used;

    /** @brief 0-based cluster assignment per variable, length p. */
    Eigen::VectorXi assigned_groups;
};


// ===================================================================================
// TRexGVSSelector
// ===================================================================================

/**
 * @brief Extended result for T-Rex+GVS, adding group / lambda diagnostics.
 */
struct TRexGVSResult : public tc::TRexResult {

    /** @brief lambda2 of the last select(): the supplied value, or the
     *  pick of the cross-validation rule `lambda2_method`. -1 before a run. */
    double lambda2_used = -1.0;

    /** @brief What the lambda2 tuner did to arrive at `lambda2_used`
     *  (`ran == false`: the value came from the caller). */
    ms::Lambda2CVDiagnostics lambda2_cv_diagnostics;

    /** @brief Penalty of the grouped selection that was applied. */
    GVSType gvs_type = GVSType::EN;

    /** @brief Number of groups M, supplied or found by the clustering. */
    std::size_t num_groups = 0;

    /** @brief Origin of the groups: "prior" when they were supplied, else
     *  the linkage of the clustering, "single", "complete", "average" or
     *  "wpgma". */
    std::string hc_linkage_used;

    /** @brief 0-based cluster assignment per variable (length p). */
    Eigen::VectorXi assigned_groups;

    /** @brief Group labels (may be empty if not supplied). */
    std::vector<std::string> group_labels;

    /** @brief Virtual destructor. */
    ~TRexGVSResult() override = default;
};

/**
 * @brief T-Rex selector for grouped variable selection (T-Rex+GVS): variable
 *        selection for groups of highly correlated variables that aims to control the FDR.
 *
 * @details
 *  L-loop strategies: STANDARD, HCONCAT, SKIPL and SEEDED are supported, and SEEDED
 *  equals STANDARD here. PERMUTATION and PERMUTATION_SEEDED are refused, because a
 *  row permutation destroys the covariance of the dummies within a cluster.
 *
 *  Inherits from TRexSelector. The base `select()` orchestration is reused;
 *  GVS plugs in via the variant hooks:
 *  `on_select_begin()`,
 *  `prepare_dummies_for_L_step()`,
 *  `evaluate_step()`, and
 *  `finalize_selection_result()`.
 *  The inherited `DummyGenerator` and `ExperimentRunner` are bypassed
 *  (GVS uses cluster-aware MVN dummy generation, an in-memory K-experiment
 *  loop, and an in-memory solver warm-start cache).
 *  The inherited `MemmapManager` IS reused when the user requests memory mapping;
 *  see `gvs_use_memory_mapping_`.
 *
 *  References:
 *  -----------
 *   J. Machkour, M. Muma, and D. P. Palomar, "False discovery rate control for grouped variable selection in
 *     high-dimensional linear models using the T-Knock filter," in Proc. 30th Eur. Signal Process. Conf.
 *     (EUSIPCO), 2022, pp. 892–896, doi: 10.23919/EUSIPCO55093.2022.9909883.
 *   J. Machkour, M. Muma, and D. P. Palomar, "The informed elastic net for fast grouped variable selection
 *     and FDR control in genomics research," in Proc. IEEE 9th Int. Workshop Comput. Adv. Multi-Sensor Adapt.
 *     Process. (CAMSAP), 2023, pp. 466–470, doi: 10.1109/CAMSAP58249.2023.10403489.
 *   H. Zou and T. Hastie, "Regularization and variable selection via the elastic net," J. R. Stat. Soc. Ser.
 *     B Stat. Methodol., vol. 67, no. 2, pp. 301–320, 2005, doi: 10.1111/j.1467-9868.2005.00503.x.
 *   J. Machkour, M. Muma, and D. P. Palomar, "The Terminating-Random Experiments selector: Fast
 *     high-dimensional variable selection with false discovery rate control," Signal Process., vol. 231,
 *     Art. no. 109894, 2025, doi: 10.1016/j.sigpro.2025.109894.
 */
class TRexGVSSelector : public tc::TRexSelector {

public:

    // ============================================================
    // Result Structure
    // ============================================================

    /** @brief Old name of TRexGVSResult.
     *  @deprecated Use TRexGVSResult. */
    using GVSSelectionResult [[deprecated("Use TRexGVSResult")]] = TRexGVSResult;


    // ============================================================
    // Constructor / Destructor
    // ============================================================

    /**
     * @brief Construct a TRexGVSSelector.
     *
     * @param X            Feature matrix (n x p), Eigen::Map, not copied.
     * @param y            Response vector (n x 1), Eigen::Map, copied internally.
     * @param gvs_control  Control parameters: the target FDR level `tFDR`, the base
     *                     settings, the GVS-specific ones, the `seed` and the output
     *                     `verbose`. For the solver see TRexGVSControl.
     *
     * @throws std::invalid_argument on incompatible solver / strategy choice,
     *         a value of the control out of range or malformed prior_groups, as
     *         the base selector and before X is standardized.
     */
    TRexGVSSelector(
        Eigen::Map<Eigen::MatrixXd>& X,
        Eigen::Map<Eigen::VectorXd>& y,
        TRexGVSControl               gvs_control  = TRexGVSControl()
    );

    /**
     * @brief Refuses a derived control when the program compiles: TRexSPCAControl belongs to
     *        TRexSPCASelector, and this selector would drop its own fields. A selector that derives from
     *        TRexGVSSelector passes the base part of its control with a cast to `const TRexGVSControl&`.
     * @tparam Control A control that derives from TRexGVSControl.
     */
    template <class Control, std::enable_if_t<tc::is_derived_control_v<Control, TRexGVSControl>, int> = 0>
    TRexGVSSelector(Eigen::Map<Eigen::MatrixXd>& X, Eigen::Map<Eigen::VectorXd>& y, const Control& control)
        : TRexGVSSelector(X, y, static_cast<const TRexGVSControl&>(control))
    {
        static_assert(!tc::is_derived_control_v<Control, TRexGVSControl>,
                      "TRexGVSSelector takes a TRexGVSControl. A derived control, such as TRexSPCAControl, belongs "
                      "to its own selector, such as TRexSPCASelector. A selector that derives from TRexGVSSelector "
                      "passes the base part with static_cast<const TRexGVSControl&>(control).");
    }

    /**
     * @brief The released form, which takes the target, the seed and the
     *        output as arguments.
     * @deprecated Use TRexGVSSelector(X, y, gvs_control) with the fields tFDR, seed and
     *             verbose of the control. The arguments of the call overwrite
     *             these fields of a copy of gvs_control, and a seed or an output
     *             that the call leaves out keeps the value of the control.
     * @tparam Target An arithmetic type, so that TRexGVSSelector(X, y, {}) takes the
     *         form with the control.
     */
    template <class Target, std::enable_if_t<std::is_arithmetic_v<Target>, int> = 0>
    [[deprecated("Use TRexGVSSelector(X, y, gvs_control) with gvs_control.tFDR, .seed and .verbose")]]
    TRexGVSSelector(Eigen::Map<Eigen::MatrixXd>& X,
                    Eigen::Map<Eigen::VectorXd>& y,
                    Target tFDR,
                    TRexGVSControl gvs_control = TRexGVSControl(),
                    std::optional<int> seed = std::nullopt,
                    std::optional<bool> verbose = std::nullopt)
        : TRexGVSSelector(X, y, tc::control_with_arguments(std::move(gvs_control), static_cast<double>(tFDR),
                                                           seed, verbose))
    {
    }

    /**
     * @brief Refuses a derived control in the released form as well, with the text of the form with the
     *        control.
     * @tparam Target An arithmetic type.
     * @tparam Control A control that derives from TRexGVSControl.
     */
    template <class Target, class Control,
              std::enable_if_t<std::is_arithmetic_v<Target> && tc::is_derived_control_v<Control, TRexGVSControl>,
                               int> = 0>
    TRexGVSSelector(Eigen::Map<Eigen::MatrixXd>& X, Eigen::Map<Eigen::VectorXd>& y, Target, const Control& control,
                    std::optional<int> = std::nullopt, std::optional<bool> = std::nullopt)
        : TRexGVSSelector(X, y, control)
    {
    }

    /** @brief Virtual destructor. */
    ~TRexGVSSelector() override = default;

    /** @brief Deleted copy constructor. */
    TRexGVSSelector(const TRexGVSSelector&) = delete;

    /** @brief Deleted copy assignment operator. */
    TRexGVSSelector& operator=(const TRexGVSSelector&) = delete;

    /** @brief Deleted move constructor. */
    TRexGVSSelector(TRexGVSSelector&&) = delete;

    /** @brief Deleted move assignment operator. */
    TRexGVSSelector& operator=(TRexGVSSelector&&) = delete;


    // ============================================================
    // Main Method
    // ============================================================

    /**
     * @brief Retrieve the full GVS result from the last `select()` call.
     *
     * @details `select()` itself is inherited from `TRexSelector`; this
     * accessor exposes the widened GVS-specific result populated by
     * `finalize_selection_result()`.
     */
    const TRexGVSResult& get_result() const noexcept { return gvs_result_; }

    // The getters below read one field of get_result() each. Before select() they give its defaults.

    /** @brief Penalty of the grouped selection that the last run applied. */
    GVSType get_gvs_type() const noexcept { return gvs_result_.gvs_type; }

    /** @brief lambda2 of the last run: the supplied value or the pick of the rule `lambda2_method`.
     *  -1 before a run. */
    double get_lambda2_used() const noexcept { return gvs_result_.lambda2_used; }

    /** @brief Number of groups M of the last run, supplied or found by the clustering. */
    std::size_t get_num_groups() const noexcept { return gvs_result_.num_groups; }

    /** @brief Origin of the groups of the last run: "prior" or the linkage of the clustering. */
    const std::string& get_hc_linkage_used() const noexcept { return gvs_result_.hc_linkage_used; }

    /** @brief 0-based group of each variable in the last run (length p). */
    const Eigen::VectorXi& get_assigned_groups() const noexcept { return gvs_result_.assigned_groups; }

    /** @brief Labels of the groups, empty when none were supplied. */
    const std::vector<std::string>& get_group_labels() const noexcept { return gvs_result_.group_labels; }

    /** @brief Health record of the lambda2 resolution of the last
     *  `select()` call. Available after `select()`; also mirrored into
     *  `get_result().lambda2_cv_diagnostics`. */
    const ms::Lambda2CVDiagnostics& get_lambda2_cv_diagnostics() const noexcept {
        return lambda2_cv_diag_;
    }


protected:

    // ============================================================
    // GVS Data Members
    // ============================================================

    /** @brief Control as passed. The base settings of the run are read from trex_control_
     *  of the base class, which holds them resolved. */
    TRexGVSControl gvs_control_;

    /** @brief Pre-computed group structure. */
    GVSSetupResult gvs_setup_;

    /** @brief Resolved lambda2 in LARS units (> 0 after compute_lambda2()). */
    double lambda2_{0.0};

    /** @brief Health record of the last `compute_lambda2()` call. Mutable
     *  because `compute_lambda2()` is const — it reports what it did
     *  alongside the value it returns. */
    mutable ms::Lambda2CVDiagnostics lambda2_cv_diag_;

    /** @brief Resolved CV fold-permutation seed.
     *
     *  Computed once in the constructor from `gvs_control_.cv_seed` and `seed_`:
     *  - `cv_seed >= 0`: used directly (explicit override).
     *  - `cv_seed < 0 && seed_ >= 0`: `mix_seed(seed_, 1u)` (deterministic).
     *  - `cv_seed < 0 && seed_ < 0`:  `std::random_device{}()` (entropy).
     */
    unsigned int resolved_cv_seed_{0};

    /** @brief Full GVS result of the last select() call. */
    TRexGVSResult gvs_result_;

    /** @brief Outcomes of the K experiments of the last run_K_experiments() call:
     *  last_records_[k][t - 1] lists the original variables active in experiment k at t dummies. */
    tc::fj::ExperimentRecords last_records_;

    // ----- Per-experiment dummy-layer cache -----

    /** @brief Per-experiment list of MVN-drawn dummy layers.
     *  Layout: dummy_layers_[k][layer_idx] is (n x p).
     *  STANDARD strategy clears and refills;
     *  HCONCAT only appends.
     */
    std::vector<std::vector<Eigen::MatrixXd>> dummy_layers_;

    /** @brief User-requested memory-mapping flag, captured before passing
     *  the base part of the control to the parent constructor. The base
     *  copy is forced to `false` so that the inherited `memmap_mgr_` is
     *  not auto-allocated with the base layout; GVS re-allocates it in
     *  `on_select_begin()` with per-experiment (shared = false) files, a
     *  hard requirement of its parallel-K loop and its no-rewrite T-steps
     *  (see the warning at the allocation site in trex_gvs.cpp).
     */
    bool gvs_use_memory_mapping_{false};

    // ----- Solver-side buffers + Maps (must outlive any cached solver) -----

    /** @brief Per-experiment dummy block D ((n x num_dummies) per k).
     *  In-memory mode: stable across T-iterations within one L-iter,
     *  rebuilt per L-iter. Memory-mapped mode: empty (storage lives in
     *  the inherited `memmap_mgr_`). Every variant: centered only (realized
     *  norms kept). */
    std::vector<Eigen::MatrixXd> D_solver_bufs_;

    /** @brief Stable Map over X_ seen by the solver (all variants; the
     *  augmented solvers own their augmented copies internally). */
    std::unique_ptr<Eigen::Map<Eigen::MatrixXd>> X_solver_map_;

    /** @brief Stable Map over y_ seen by the solver (all variants). */
    std::unique_ptr<Eigen::Map<Eigen::VectorXd>> y_solver_map_;

    /** @brief Stable Maps over D_solver_bufs_, one per k. */
    std::vector<std::unique_ptr<Eigen::Map<Eigen::MatrixXd>>> D_solver_maps_;

    // ----- In-memory warm-start cache for the T-loop -----

    /** @brief Owned solver instances, one per experiment k.
     *  Cleared at the end of every L-iteration.
     *  Within one L-iteration the same instance is reused across T-iterations.
     */
    std::vector<std::unique_ptr<tsolvers::ad::TSolverBase>> solvers_cache_;

    // ============================================================
    // Setup helpers (called from select())
    // ============================================================

    /** @brief Dispatch to setup_gvs_prior_groups() or setup_gvs_cluster(). */
    void setup_gvs();

    /** @brief Route 1: build clusters from user-supplied prior_groups. */
    void setup_gvs_prior_groups();

    /** @brief Route 2: hierarchical clustering on the |cor(X)| distance. */
    void setup_gvs_cluster();

    /** @brief Run hierarchical clustering with the configured linkage. */
    std::vector<hac::MergeStep> run_clustering() const;

    /** @brief Common post-clustering finalization: per-cluster Sigma_m,
     *  Cholesky factors, IEN_cl_id_vectors, assigned_groups.
     */
    void finalize_setup();

    /** @brief Resolve lambda2 -- user-supplied or auto-computed via CV.
     *  Returns a non-negative scalar in LARS units (0 => degenerate TLASSO).
     */
    double compute_lambda2() const;

    /** @brief Assemble experiment `k`'s plain (n x L) dummy block into `dst`
     *  (an owning `Eigen::MatrixXd` or an `Eigen::Map` over mmap storage):
     *  the horizontal concatenation of `dummy_layers_[k]`. All augmentation
     *  (ridge rows, group blocks) lives inside the solvers.
     *
     *  Column scaling is the CALLER's choice: the EN variants and the
     *  native IEN (TIENET) center afterwards (norm fluctuation kept, see
     *  prepare_dummies_for_L_step); the augmented IEN (TIENET_AUG) passes the
     *  block raw (the wrapper centers its owned data-block copies before
     *  augmentation).
     */
    template <typename Derived>
    void assemble_dummy_block(std::size_t k,
                            Eigen::MatrixBase<Derived>& dst) const;


    // ============================================================
    // Per-experiment dummy machinery
    // ============================================================

    /**
     * @brief Draw one cluster-aware dummy layer (n_ rows).
     *
     * @param rng  Mersenne-Twister RNG, advanced in-place.
     *
     * @return One layer of (n_ x p) MVN draws, columns aligned with the
     *         clusters in gvs_setup_.clusters_list.
     */
    Eigen::MatrixXd draw_cluster_dummy_layer(std::mt19937& rng) const;


    // ============================================================
    // K-experiment loop
    // ============================================================

    /**
     * @brief Result aggregated over K experiments at one (T_stop, num_dummies).
     */
    struct ExpAgg {
        /** @brief (p x T_stop), already divided by K. */
        Eigen::MatrixXd phi_T_mat;

        /** @brief (p x 1) = phi_T_mat.col(T_stop - 1). */
        Eigen::VectorXd Phi;
    };

    /**
     * @brief Run K random experiments; warm-start across T-iterations only.
     *
     * @param T_stop          Stopping threshold for this step.
     * @param num_dummies     Total number of dummy columns.
     * @param use_warm_start  If true and solvers_cache_ is populated, reuse
     *                        existing solver instances; else build fresh.
     */
    ExpAgg run_K_experiments(std::size_t T_stop,
                           std::size_t num_dummies,
                           bool        use_warm_start);

    /**
     * @brief Extract phi_T contribution for one experiment from a beta path.
     *
     * @param beta_path    Sparse (p + L)-space path (per-step support/values).
     * @param p            Number of original features.
     * @param num_dummies  L = number of dummy columns.
     * @param T_stop       Stopping threshold.
     * @param eps          Numerical zero.
     * @param verbose      If true, emit a warning when fewer than t dummies
     *                     are ever active for some t in [1, T_stop].
     *
     * @return (p x T_stop) binary contribution matrix (0 or 1, NOT divided by K).
     */
    static Eigen::MatrixXd extract_Phi_contrib_from_path(
        const tsolvers::ad::SparseBetaPath& beta_path,
        std::size_t            p,
        std::size_t            num_dummies,
        std::size_t            T_stop,
        double                 eps,
        bool                   verbose);


    // ============================================================
    // Variant hooks (override base TRexSelector hooks)
    // ============================================================

    /**
     * @brief Lifecycle hook: cluster discovery, lambda2 resolution, and
     *        solver-side Map setup.
     *
     * @details Called once at the start of the inherited `select()`,
     *  immediately after the voting-grid setup.
     */
    void on_select_begin() override;

    /**
     * @brief Per-L-iteration dummy preparation for GVS.
     *
     * @details
     *  Honors `LLoopStrategy::STANDARD`, `HCONCAT`, `SKIPL`, and `SEEDED`.
     *  STANDARD / SKIPL / SEEDED redraw all `LL` cluster-MVN dummy layers
     *  from scratch per L-iteration; HCONCAT appends one fresh layer per
     *  L-iteration. SKIPL is invoked exactly once per `select()` with
     *  `LL = max_dummy_multiplier`. PERMUTATION and PERMUTATION_SEEDED are
     *  rejected in the constructor; reaching them here triggers a defensive
     *  `std::logic_error`. Also (re)builds `D_solver_bufs_` for the K
     *  experiments and clears `solvers_cache_` so the next `evaluate_step()`
     *  call starts with fresh solvers.
     */
    void prepare_dummies_for_L_step(LStepContext& ctx) override;

    /**
     * @brief Override the inherited `evaluate_step` so that the inherited
     *        L-loop and T-loop drivers can call into GVS machinery.
     *
     * @details
     *  `strategy`, `seed_factor`, and `existing_on_disk` are ignored: GVS
     *  uses its own per-experiment dummy cache populated by
     *  `prepare_dummies_for_L_step()`.
     */
    StepView evaluate_step(std::size_t                num_dummies,
                          std::size_t                T_stop,
                          bool                       use_warm_start,
                          tc::er::ExperimentStrategy strategy,
                          std::size_t                seed_factor,
                          std::size_t                existing_on_disk) override;

    /**
     * @brief Outcomes of the K experiments of the last `evaluate_step()`, for the jackknife of the
     *        FDP estimate. The K-loop of this class keeps them, not the experiment runner.
     */
    tc::fj::ExperimentRecords take_experiment_records() override;

    /**
     * @brief Result widening + GVS-specific cleanup.
     *
     * @details
     *  Populates `gvs_result_` with both the base fields (copied from
     *  `base_result`) and the GVS-specific diagnostics, then releases the
     *  per-experiment buffers and solver cache. Returns a base-sliced
     *  `TRexResult` so that the inherited `select()` can continue with
     *  warm-start cleanup and X denormalization.
     */
    tc::TRexResult finalize_selection_result(
        tc::TRexResult&& base_result) override;

// -----------------------------------------------------------------------
}; /* End of class TRexGVSSelector */

// ===================================================================================
} /* End of namespace trex::trex_selector_methods::ad::trex_gvs */
// ===================================================================================

#endif /* End of TREX_SELECTOR_METHODS_TREX_GVS_HPP */
