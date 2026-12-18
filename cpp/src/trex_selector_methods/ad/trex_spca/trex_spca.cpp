// =============================================================================
// trex_spca.cpp
// ==============================================================================
/**
 * @file trex_spca.cpp
 *
 * @brief Implementation of the T-Rex sparse PCA selector (T-Rex+SPCA).
 */
// ==============================================================================

// std includes
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

// trex_selector_methods includes
#include <trex_selector_methods/ad/trex_spca/trex_spca.hpp>
#include <trex_selector_methods/ad/trex_gvs/trex_gvs.hpp>

// ml_methods includes
#include <ml_methods/pca/pca.hpp>
#include <ml_methods/ridge_regression/ridge.hpp>
#include <ml_methods/scaler_methods/lp_norm_scaler.hpp>

// ==============================================================================

namespace trex::trex_selector_methods::ad::trex_spca {

// Namespace aliases
namespace pca        = trex::ml_methods::pca;
namespace ridge      = trex::ml_methods::ridge;
namespace tg         = trex::trex_selector_methods::ad::trex_gvs;
namespace tc         = trex::trex_selector_methods::ad::trex_core;
namespace disp = trex::trex_selector_methods::ad::utils::solver_dispatch;
namespace dn   = trex::trex_selector_methods::ad::utils::data_normalizer;
// std_scaler alias inherited from header via using-declaration of the namespace block

namespace {

// The thread options with the text of the family, before the scaler reads the inner count
TRexSPCAControl with_checked_threads(TRexSPCAControl spca_control) {
    spca_control.check_thread_options("TRexSPCASelector");
    return spca_control;
}

} // namespace


// ==============================================================================
// Constructor
// ==============================================================================

TRexSPCASelector::TRexSPCASelector(Eigen::Map<Eigen::MatrixXd>& X,
                                   Eigen::Index M,
                                   double tFDR,
                                   TRexSPCAControl spca_control,
                                   std::optional<int> seed,
                                   std::optional<bool> verbose)
    : TRexSPCASelector(X, [&] {
          spca_control.M = M;
          return tc::control_with_arguments(std::move(spca_control), tFDR, seed, verbose);
      }())
{
}


TRexSPCASelector::TRexSPCASelector(Eigen::Map<Eigen::MatrixXd>& X,
                                   TRexSPCAControl spca_control)
    : X_(&X)
    , M_(spca_control.M)
    , tFDR_(spca_control.tFDR)
    , spca_control_(with_checked_threads(std::move(spca_control)))
    , seed_(spca_control_.seed)
    , verbose_(spca_control_.verbose)
    , scaler_(std_scaler::LpNormScaler::NormType::L2,
              /*center=*/true,
              /*scale=*/false,   // center-only: ordinary PCA must be a covariance PCA
              spca_control_.max_inner_threads)
{
    if (M_ < 1) {
        throw std::invalid_argument("TRexSPCASelector: M must be >= 1. Got: " + std::to_string(M_));
    }
    if (M_ > std::min(X_->rows(), X_->cols())) {
        throw std::invalid_argument(
            "TRexSPCASelector: M must be <= min(n, p). Got: M = " + std::to_string(M_) + ", n = " +
            std::to_string(X_->rows()) + ", p = " + std::to_string(X_->cols()));
    }

    // The negated form refuses NaN as well.
    if (!(tFDR_ >= 0.0 && tFDR_ <= 1.0)) {
        throw std::invalid_argument(
            "TRexSPCASelector: tFDR must be in [0, 1]. Got: " + ::trex::utils::text::number(tFDR_));
    }

    // The negated form refuses NaN as well.
    if (!(spca_control_.lambda2_ridge_loadings >= 0.0)) {
        throw std::invalid_argument(
            "TRexSPCASelector: lambda2_ridge_loadings must be >= 0. Got: " +
            ::trex::utils::text::number(spca_control_.lambda2_ridge_loadings));
    }

    // T-Rex+SPCA is defined on the elastic net. An IEN request would change the
    // algorithm, so it is rejected rather than silently run as EN.
    if (spca_control_.gvs_type != tg::GVSType::EN) {
        throw std::invalid_argument(
            "TRexSPCASelector: gvs_type must be EN. T-Rex+SPCA is defined on "
            "the elastic net, and the informed elastic net (IEN) is not supported.");
    }

    // The checks below repeat refusals of the T-Rex+GVS runs. Without them the
    // error comes at the first component inside select(), after the ordinary
    // PCA is computed, and its message names TRexGVSSelector.
    if (spca_control_.solver_type != disp::TSolverType::TENET_AUG &&
        spca_control_.solver_type != disp::TSolverType::TENET) {
        throw std::invalid_argument(
            "TRexSPCASelector: solver_type must be TENET_AUG (the default) or TENET, the two forms of "
            "the elastic net of the T-Rex+GVS runs.");
    }
    const auto rule = spca_control_.lambda2_method;
    if (rule == tg::GVSLambda2Method::CV_1SE_IEN_CCD ||
        rule == tg::GVSLambda2Method::CV_MIN_IEN_CCD ||
        rule == tg::GVSLambda2Method::CV_1SE_TIK_SVD ||
        rule == tg::GVSLambda2Method::CV_MIN_TIK_SVD) {
        throw std::invalid_argument(
            "TRexSPCASelector: lambda2_method must be CV_1SE_CCD, CV_MIN_CCD, CV_1SE_SVD or CV_MIN_SVD. The "
            "other rules belong to the informed elastic net, which T-Rex+SPCA does not support.");
    }

    const auto strat = spca_control_.lloop_strategy;
    if (strat == tc::LLoopStrategy::PERMUTATION ||
        strat == tc::LLoopStrategy::PERMUTATION_SEEDED) {
        throw std::invalid_argument(
            std::string("TRexSPCASelector: lloop_strategy must be STANDARD, HCONCAT, SKIPL or SEEDED. Row "
                        "permutations of one base dummy matrix cannot carry the covariance of the cluster "
                        "dummies. Got: ") + tc::lloop_strategy_name(strat));
    }

    // What the T-Rex+GVS runs of the components would refuse inside select(): the base part of the
    // control and its GVS part, with the name of this selector. The runs read the lambda2 of this
    // control, so the one of the solver parameters is not checked, as in T-Rex+GVS.
    tc::TRexControl base_part = spca_control_;
    base_part.solver_params.lambda2 = disp::TSolverParams{}.lambda2;
    tc::validate_trex_control(base_part, "TRexSPCASelector");
    tg::TRexGVSControl gvs_part = spca_control_;
    tg::resolve_and_validate_gvs_control(gvs_part, static_cast<std::size_t>(X_->rows()),
                                         static_cast<std::size_t>(X_->cols()), "TRexSPCASelector");

    // The design, read only. The runs see the centered X, so a dead column is one of centered norm
    // below the tolerance in every scaling mode.
    const auto mode = spca_control_.scaling_mode == dn::ScalingMode::NONE ? dn::ScalingMode::L2
                                                                          : spca_control_.scaling_mode;
    (void)dn::validate_X(*X_, spca_control_.solver_params.tol, mode, spca_control_.max_inner_threads,
                         "TRexSPCASelector", "T-Rex+SPCA");

    // lambda2 == 0 is the T-LASSO without the ridge part, not the automatic choice (a negative
    // lambda2). The warning comes once here, and the T-Rex+GVS runs of the components keep quiet.
    if (spca_control_.lambda2 == 0.0) {
        TREX_WARN("TRexSPCASelector: lambda2 = 0 is the degenerate no-ridge case (pure T-LASSO), "
                  "not automatic cross-validation. Use lambda2 < 0 (e.g. -1) to determine "
                  "lambda2 by cross-validation.");
    }
}


// ==============================================================================
// Destructor
// ==============================================================================

TRexSPCASelector::~TRexSPCASelector() {
    // Safety net: if select() was interrupted by an exception after centering X
    // but before restoring it, restore X here so the caller's data is not corrupted.
    if (X_is_centered_) {
        scaler_.inverse_transform_inplace(*X_);  // X += means (center-only scaler)
        X_is_centered_ = false;
    }
}


// ==============================================================================
// Seed per component
// ==============================================================================

int TRexSPCASelector::component_seed(std::size_t component_index) const {
    // A negative seed lets every selection draw its own entropy.
    if (seed_ < 0) { return seed_; }

    // seed + index, wrapped so that it stays a non-negative int.
    const std::uint64_t shifted =
        static_cast<std::uint64_t>(seed_) + static_cast<std::uint64_t>(component_index);
    return static_cast<int>(shifted % 2147483648ULL);
}


// ==============================================================================
// TRexSPCASelector::select
// ==============================================================================

const TRexSPCAResult& TRexSPCASelector::select() {

    // A selector runs once, as the selectors of the T-Rex family
    if (has_run_) {
        throw std::logic_error(
            "TRexSPCASelector: this selector has run already and can no longer run. Construct a new one.");
    }
    has_run_ = true;

    // An exception that leaves select() gives X back at once (uncentered).
    struct UncenterOnError {
        TRexSPCASelector& self;
        int pending = std::uncaught_exceptions();
        ~UncenterOnError() {
            if (std::uncaught_exceptions() > pending && self.X_is_centered_) {
                try {
                    self.scaler_.inverse_transform_inplace(*self.X_);
                    self.X_is_centered_ = false;
                } catch (...) {
                    // the destructor restores X
                }
            }
        }
    } uncenter_on_error{*this};

    const Eigen::Index n = X_->rows();
    const Eigen::Index p = X_->cols();

    result_ = TRexSPCAResult{};
    result_.V = Eigen::MatrixXd::Zero(p, M_);
    result_.Z = Eigen::MatrixXd::Zero(n, M_);
    result_.active_sets.resize(static_cast<std::size_t>(M_));
    result_.mean_FDP_hat = Eigen::VectorXd::Zero(M_);
    result_.sd_FDP_hat   = Eigen::VectorXd::Zero(M_);

    // 0. Center X column-wise (mean subtraction only, no L2 scaling).
    //    Covariance PCA: column scales carry the factor signal, so they must
    //    NOT be normalized. scaler_ is a member so the destructor can restore
    //    X on exception.
    scaler_.fit(*X_);
    scaler_.transform_inplace(*X_);  // X -= means
    X_is_centered_ = true;

    // 1. Compute ordinary PCA on the centered X (no further preprocessing).
    pca::PCAResult ord_pca = pca::PCA(/*center=*/false, /*normalize=*/false,
                                      spca_control_.max_inner_threads).fit(*X_, M_);

    // 2. Per-PC loop.
    for (Eigen::Index m = 0; m < M_; ++m) {

        if (verbose_) {
            TREX_INFO("[TRexSPCASelector] Processing PC " << (m + 1) << " / " << M_);
        }

        // 3. Run TRexGVSSelector on z_m ~ X.
        //    TRexGVSSelector copies y internally, so z_m is not mutated.
        //    Seed: seed_ + m when seed_ >= 0; hardware entropy when seed_ < 0.
        Eigen::VectorXd z_m = ord_pca.Z.col(m);
        const int seed_pc = component_seed(static_cast<std::size_t>(m));

        // gvs_type is EN and solver_type TENET_AUG or TENET, both checked in the constructor
        tg::TRexGVSControl gvs_control = spca_control_;   // the GVS part of the control
        // X is centered above and z_m holds its scores, so the data are centered in every mode
        gvs_control.precentered = true;
        gvs_control.seed        = seed_pc;
        gvs_control.verbose     = false;

        std::vector<Eigen::Index> active_set;
        {
            Eigen::Map<Eigen::VectorXd> z_map(z_m.data(), n);
            // The constructor of this selector gave the warning on lambda2 = 0 already
            trex::utils::logging::ScopedWarningsOff quiet(gvs_control.lambda2 == 0.0);
            tg::TRexGVSSelector gvs(*X_, z_map, gvs_control);
            quiet.restore();
            gvs.select();

            // Jackknife of the FDP estimate of this component over its random experiments
            result_.mean_FDP_hat(m) = gvs.get_mean_FDP_hat();
            result_.sd_FDP_hat(m)   = gvs.get_sd_FDP_hat();

            // X is column-normalized here; extract indices before restoration.
            const auto& raw_indices = gvs.get_selected_indices();
            active_set.reserve(raw_indices.size());
            for (std::size_t idx : raw_indices) {
                active_set.push_back(static_cast<Eigen::Index>(idx));
            }
        } // TRexGVSSelector destructor restores X to its centered state here.

        if (active_set.empty()) {
            continue;
        }

        result_.active_sets[static_cast<std::size_t>(m)] = active_set;

        // 4. Assemble sparse loading vector.
        if (spca_control_.spca_mode == SPCAMode::ACTIVE_SET) {
            assemble_active_set_loadings(*X_, z_m, active_set, result_.V.col(m));
        } else {
            assemble_thresholded_loadings(
                ord_pca.V.col(m),
                static_cast<Eigen::Index>(active_set.size()),
                result_.V.col(m));
        }

        // 5. Compute sparse PC scores: z_hat_m = X * v_hat_m, iterating over the
        //    nonzero support of v_hat_m. In ActiveSet mode that support equals
        //    A_m; in Thresholded mode it is the top-|A_m| ordinary loadings,
        //    which generally differs from A_m.
        for (Eigen::Index j = 0; j < p; ++j) {
            const double v_jm = result_.V(j, m);
            if (v_jm != 0.0) {
                result_.Z.col(m) += X_->col(j) * v_jm;
            }
        }
    }

    // 6. Adjust explained variance via QR decomposition of the score matrix.
    adjust_explained_variance(result_, *X_);

    // 7. Restore X to its original (uncentered) state.
    scaler_.inverse_transform_inplace(*X_);  // X += means (center-only scaler)
    X_is_centered_ = false;

    return result_;
}


// ==============================================================================
// TRexSPCASelector::assemble_active_set_loadings
// ==============================================================================

void TRexSPCASelector::assemble_active_set_loadings(
    const Eigen::Ref<const Eigen::MatrixXd>& X_ref,
    const Eigen::Ref<const Eigen::VectorXd>& z_m,
    const std::vector<Eigen::Index>& active_set,
    Eigen::Ref<Eigen::VectorXd> v_out) const {

    const Eigen::Index k = static_cast<Eigen::Index>(active_set.size());
    const Eigen::Index n = X_ref.rows();

    // Extract a contiguous dense subset of the active columns.
    Eigen::MatrixXd X_active(n, k);
    for (Eigen::Index i = 0; i < k; ++i) {
        X_active.col(i) = X_ref.col(active_set[static_cast<std::size_t>(i)]);
    }

    // Ridge regression on the active subset; normalize and scatter back.
    Eigen::VectorXd beta_ridge = ridge::Ridge::solve(
        X_active, z_m, spca_control_.lambda2_ridge_loadings,
        spca_control_.max_inner_threads
    );
    beta_ridge.normalize();

    for (Eigen::Index i = 0; i < k; ++i) {
        v_out(active_set[static_cast<std::size_t>(i)]) = beta_ridge(i);
    }
}


// ==============================================================================
// TRexSPCASelector::assemble_thresholded_loadings
// ==============================================================================

void TRexSPCASelector::assemble_thresholded_loadings(
    const Eigen::Ref<const Eigen::VectorXd>& ord_v,
    Eigen::Index active_size,
    Eigen::Ref<Eigen::VectorXd> v_out) const {

    const Eigen::Index p = ord_v.size();

    // Copy absolute values to find the threshold without modifying ord_v.
    std::vector<double> abs_vals(static_cast<std::size_t>(p));
    for (Eigen::Index i = 0; i < p; ++i) {
        abs_vals[static_cast<std::size_t>(i)] = std::abs(ord_v(i));
    }

    // O(p) nth_element to find the cutoff for the top |A| entries.
    auto nth_it = abs_vals.begin() + (p - active_size);
    std::nth_element(abs_vals.begin(), nth_it, abs_vals.end());
    const double threshold = *nth_it;

    for (Eigen::Index i = 0; i < p; ++i) {
        if (std::abs(ord_v(i)) >= threshold) {
            v_out(i) = ord_v(i);
        }
    }
    v_out.normalize();
}


// ==============================================================================
// TRexSPCASelector::adjust_explained_variance
// ==============================================================================

void TRexSPCASelector::adjust_explained_variance(
    TRexSPCAResult& result,
    const Eigen::Ref<const Eigen::MatrixXd>& X_ref) const {

    // Sparse PCs are not strictly orthogonal; adjust by factoring Z = QR and
    // using squared diagonal entries of R as marginal variances.
    Eigen::HouseholderQR<Eigen::MatrixXd> qr(result.Z);
    const Eigen::MatrixXd R = qr.matrixQR().triangularView<Eigen::Upper>();

    result.adjusted_explained_variance   = Eigen::VectorXd::Zero(M_);
    result.cumulative_explained_variance = Eigen::VectorXd::Zero(M_);

    // Total variance of centered X: trace(X^T X) / (n - 1).
    const double total_variance =
        X_ref.squaredNorm() / static_cast<double>(X_ref.rows() - 1);
    double cum_ev = 0.0;

    for (Eigen::Index k = 0; k < M_; ++k) {
        const double r_kk = R(k, k);
        const double marginal_ev = (r_kk * r_kk) / static_cast<double>(X_ref.rows() - 1);
        result.adjusted_explained_variance(k) = marginal_ev;

        cum_ev += marginal_ev;
        result.cumulative_explained_variance(k) = cum_ev / total_variance;
    }
}


// ==============================================================================
} /* End of namespace trex::trex_selector_methods::ad::trex_spca */
// ==============================================================================
