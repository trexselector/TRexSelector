// ========================================================================================
// test_trex_scaling_none.cpp
// ========================================================================================
/**
 * @file test_trex_scaling_none.cpp
 *
 * @brief ScalingMode::NONE (user-managed design) and the normalizer's input
 *        rejection.
 *
 * @details Contracts pinned here:
 *   - NONE leaves X and y bit-identical, stores the identity parameters, and
 *     denormalization is a no-op.
 *   - A design pre-normalized with center_and_l2_normalize_X / center_y and run
 *     under NONE selects exactly what the raw design selects under L2
 *     (same seed): Phi_prime, selected_var and T_stop agree bitwise.
 *   - Intercept-free dictionaries (the motivating case): a Vandermonde +
 *     Fourier dictionary with a constant atom is rejected under L2 (the
 *     atom is constant after centering) and works under NONE, where the
 *     constant atom is selectable.
 *   - Rejection in every mode: non-finite entries in X or y, dead columns
 *     (constant under L2 / ZSCORE, all-zero under NONE), with the column
 *     named; X is unmodified afterwards. A constant, non-zero atom passes
 *     under NONE.
 *   - A z-scored design under NONE runs but warns (unit-L2 tripwire).
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// Eigen includes
#include <Eigen/Dense>
#include <Eigen/Sparse>

// std includes
#include <cmath>
#include <filesystem>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// project trex includes
#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <trex_selector_methods/ad/trex_da/trex_da.hpp>
#include <trex_selector_methods/ad/trex_gvs/trex_gvs.hpp>
#include <trex_selector_methods/ad/trex_tikhonov/trex_tikhonov.hpp>
#include <trex_selector_methods/ad/trex_utils/trex_data_normalizer.hpp>

// project utils includes
#include <utils/datageneration/utils_datagen.hpp>
#include <utils/memmap/memory_mapped_matrix.hpp>
#include <utils/fp_classify/fp_classify.hpp>

// ========================================================================================

namespace trex::test::trex_selector_methods::scaling_none {

using namespace trex::trex_selector_methods::ad::trex_core;
using trex::utils::datageneration::datagen::SyntheticData;
namespace dn  = trex::trex_selector_methods::ad::utils::data_normalizer;
namespace fpc = trex::utils::fp_classify;

namespace {

// ----------------------------------------------------------------------------
// Fixtures
// ----------------------------------------------------------------------------

struct RawDesign {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;
};

/** @brief The core test's synthetic design (support {1, 2, 3}). */
RawDesign syntheticDesign(Eigen::Index n = 100, Eigen::Index p = 30, int seed = 42) {
    std::vector<std::size_t> support = {1, 2, 3};
    std::vector<double> coefs = {5.0, -3.0, 2.0};
    SyntheticData data(n, p, support, coefs, 1.0, seed);
    return {data.get_X(), data.get_y()};
}

/** @brief Scale every column of M to unit L2 norm WITHOUT centering. */
void unitL2Columns(Eigen::MatrixXd& M) {
    for (Eigen::Index j = 0; j < M.cols(); ++j) {
        M.col(j) /= M.col(j).norm();
    }
}

/**
 * @brief An intercept-free dictionary: a constant (DC) atom, two monomials
 *        (Vandermonde), and cos / sin atoms of harmonics 1..8 on a partial
 *        window t in [0, 1.3) so that no atom is mean-free. All columns are
 *        unit-L2 and NOT centered — centering would zero the DC atom and
 *        destroy the atom structure.
 *
 * Column layout: 0 = DC, 1 = t, 2 = t^2, 3 + 2(k-1) = cos(2 pi k t),
 * 4 + 2(k-1) = sin(2 pi k t) for k = 1..8 (p = 19).
 */
struct Dictionary {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;
    std::vector<std::size_t> support;  // DC, cos(3), sin(5)
};

Dictionary interceptFreeDictionary(Eigen::Index n = 120, int seed = 7) {
    constexpr int harmonics = 8;
    const Eigen::Index p = 3 + 2 * harmonics;
    Eigen::MatrixXd X(n, p);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double t = 1.3 * static_cast<double>(i) / static_cast<double>(n);
        X(i, 0) = 1.0;
        X(i, 1) = t;
        X(i, 2) = t * t;
        for (int k = 1; k <= harmonics; ++k) {
            X(i, 3 + 2 * (k - 1)) = std::cos(2.0 * std::numbers::pi * k * t);
            X(i, 4 + 2 * (k - 1)) = std::sin(2.0 * std::numbers::pi * k * t);
        }
    }
    unitL2Columns(X);

    const std::size_t dc = 0;
    const std::size_t cos3 = 3 + 2 * (3 - 1);
    const std::size_t sin5 = 4 + 2 * (5 - 1);

    std::mt19937 rng(static_cast<unsigned>(seed));
    std::normal_distribution<double> noise(0.0, 0.05);
    Eigen::VectorXd y = 4.0 * X.col(dc) + 2.0 * X.col(cos3) - 3.0 * X.col(sin5);
    for (Eigen::Index i = 0; i < n; ++i) { y(i) += noise(rng); }

    return {X, y, {dc, cos3, sin5}};
}

/** @brief Run the base selector on (X, y) with the given scaling mode. */
struct SelectorRun {
    Eigen::VectorXi selected_var;
    Eigen::VectorXd phi_prime;
    std::size_t T_stop;
    Eigen::VectorXd X_means;
    Eigen::VectorXd X_scales;
    double y_mean;
};

SelectorRun runSelector(Eigen::MatrixXd& X, Eigen::VectorXd& y, dn::ScalingMode mode,
                double tFDR = 0.2, int seed = 11, std::size_t K = 10, bool precentered = false) {
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TRexControl ctrl;
    ctrl.K = K;
    ctrl.max_dummy_multiplier = 2;
    ctrl.scaling_mode = mode;
    ctrl.precentered = precentered;

    ctrl.tFDR = tFDR;
    ctrl.seed = seed;
    ctrl.verbose = false;
    TRexSelector sel(X_map, y_map, ctrl);
    const auto res = sel.select();
    return {res.selected_var, sel.get_Phi_prime(), sel.get_T_stop(),
            sel.get_X_means(), sel.get_X_scales(), sel.get_y_mean()};
}

std::vector<std::size_t> selectedIndices(const Eigen::VectorXi& sv) {
    std::vector<std::size_t> out;
    for (Eigen::Index j = 0; j < sv.size(); ++j) {
        if (sv(j) != 0) { out.push_back(static_cast<std::size_t>(j)); }
    }
    return out;
}

} // namespace

// ========================================================================================
// Normalizer level
// ========================================================================================

TEST(ScalingNone, NormalizerLeavesXAndYUntouchedWithIdentityParams) {
    auto d = syntheticDesign(50, 8);
    unitL2Columns(d.X);
    const Eigen::MatrixXd X0 = d.X;
    const Eigen::VectorXd y0 = d.y;

    dn::NormalizationParams params;
    dn::center_y(d.y, params, dn::ScalingMode::NONE);
    dn::center_and_l2_normalize_X(d.X, params, 1e-6, false, dn::ScalingMode::NONE);

    EXPECT_TRUE(d.X == X0);
    EXPECT_TRUE(d.y == y0);
    EXPECT_EQ(params.scaling_mode, dn::ScalingMode::NONE);
    ASSERT_EQ(params.X_means.size(), X0.cols());
    ASSERT_EQ(params.X_scales.size(), X0.cols());
    EXPECT_TRUE(params.X_means.isZero(0.0));
    EXPECT_TRUE((params.X_scales.array() == 1.0).all());
    EXPECT_EQ(params.y_mean, 0.0);

    // Denormalization is a no-op (bitwise).
    dn::denormalize_X(d.X, params);
    dn::decenter_y(d.y, params);
    EXPECT_TRUE(d.X == X0);
    EXPECT_TRUE(d.y == y0);

    // The dummy helper is a no-op under NONE too.
    Eigen::MatrixXd M = X0;
    dn::center_and_l2_normalize_matrix(M, 1e-6, false, dn::ScalingMode::NONE);
    EXPECT_TRUE(M == X0);
}


/** @brief normalize_design() works on copies: X and y stay unchanged, and the result equals
 *  center_y() and center_and_l2_normalize_X() on copies bitwise, in each mode. A mismatch of the
 *  rows is refused. */
TEST(ScalingNone, NormalizeDesignEqualsTheTwoStepsOnCopies) {
    for (auto mode : {dn::ScalingMode::L2, dn::ScalingMode::ZSCORE, dn::ScalingMode::NONE}) {
        auto d = syntheticDesign(40, 6);
        const Eigen::MatrixXd X0 = d.X;
        const Eigen::VectorXd y0 = d.y;

        const dn::NormalizedDesign nd = dn::normalize_design(d.X, d.y, mode);
        EXPECT_TRUE(d.X == X0);
        EXPECT_TRUE(d.y == y0);

        Eigen::MatrixXd X = X0;
        Eigen::VectorXd y = y0;
        dn::NormalizationParams params;
        dn::center_y(y, params, mode);
        dn::center_and_l2_normalize_X(X, params, 1e-6, false, mode);
        EXPECT_TRUE(nd.X == X);
        EXPECT_TRUE(nd.y == y);
        EXPECT_EQ(nd.params.scaling_mode, mode);
        EXPECT_TRUE(nd.params.X_means == params.X_means);
        EXPECT_TRUE(nd.params.X_scales == params.X_scales);
        EXPECT_EQ(nd.params.y_mean, params.y_mean);
    }
    const auto d = syntheticDesign(40, 6);
    EXPECT_THROW(dn::normalize_design(d.X, d.y.head(39)), std::invalid_argument);
}


TEST(ScalingNone, NormalizerL2AndZscoreStillRoundTrip) {
    for (auto mode : {dn::ScalingMode::L2, dn::ScalingMode::ZSCORE}) {
        auto d = syntheticDesign(60, 12);
        const Eigen::MatrixXd X0 = d.X;
        dn::NormalizationParams params;
        dn::center_and_l2_normalize_X(d.X, params, 1e-6, false, mode);
        EXPECT_EQ(params.scaling_mode, mode);
        const double target = (mode == dn::ScalingMode::ZSCORE) ? std::sqrt(59.0) : 1.0;
        for (Eigen::Index j = 0; j < d.X.cols(); ++j) {
            EXPECT_NEAR(d.X.col(j).mean(), 0.0, 1e-12);
            EXPECT_NEAR(d.X.col(j).norm(), target, 1e-10 * target);
        }
        dn::denormalize_X(d.X, params);
        EXPECT_TRUE(d.X.isApprox(X0, 1e-12));
    }
}


// ----------------------------------------------------------------------------
// Rejection (every mode)
// ----------------------------------------------------------------------------

TEST(ScalingNone, NonFiniteEntryInXIsRejectedInEveryModeAndXIsUnmodified) {
    for (auto mode : {dn::ScalingMode::L2, dn::ScalingMode::ZSCORE, dn::ScalingMode::NONE}) {
        auto d = syntheticDesign(40, 8);
        d.X(3, 5) = std::numeric_limits<double>::quiet_NaN();
        const Eigen::MatrixXd X0 = d.X;
        dn::NormalizationParams params;
        try {
            dn::center_and_l2_normalize_X(d.X, params, 1e-6, false, mode);
            FAIL() << "NaN accepted";
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find("X(3, 5)"), std::string::npos) << e.what();
            EXPECT_NE(std::string(e.what()).find("not finite"), std::string::npos);
        }
        // Bitwise: NaN != NaN, so compare the finite part and the NaN cell.
        for (Eigen::Index j = 0; j < X0.cols(); ++j) {
            for (Eigen::Index i = 0; i < X0.rows(); ++i) {
                if (i == 3 && j == 5) {
                    EXPECT_TRUE(fpc::isnan(d.X(i, j)));
                } else {
                    EXPECT_EQ(d.X(i, j), X0(i, j));
                }
            }
        }

        auto d2 = syntheticDesign(40, 8);
        d2.X(0, 0) = std::numeric_limits<double>::infinity();
        EXPECT_THROW(dn::center_and_l2_normalize_X(d2.X, params, 1e-6, false, mode),
                     std::invalid_argument);
    }
}


TEST(ScalingNone, NonFiniteEntryInYIsRejectedInEveryMode) {
    for (auto mode : {dn::ScalingMode::L2, dn::ScalingMode::ZSCORE, dn::ScalingMode::NONE}) {
        auto d = syntheticDesign(40, 8);
        d.y(2) = std::numeric_limits<double>::infinity();
        dn::NormalizationParams params;
        try {
            dn::center_y(d.y, params, mode);
            FAIL() << "Inf in y accepted";
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find("y(2)"), std::string::npos) << e.what();
        }
    }
}


TEST(ScalingNone, ConstantColumnIsRejectedUnderL2AndZscoreNamingTheColumn) {
    for (auto mode : {dn::ScalingMode::L2, dn::ScalingMode::ZSCORE}) {
        auto d = syntheticDesign(40, 8);
        d.X.col(4).setConstant(3.5);
        const Eigen::MatrixXd X0 = d.X;
        dn::NormalizationParams params;
        try {
            dn::center_and_l2_normalize_X(d.X, params, 1e-6, false, mode);
            FAIL() << "constant column accepted";
        } catch (const std::invalid_argument& e) {
            const std::string what = e.what();
            EXPECT_NE(what.find("column 4"), std::string::npos) << what;
            EXPECT_NE(what.find("constant"), std::string::npos) << what;
        }
        EXPECT_TRUE(d.X == X0) << "X modified by a rejected call";
    }
}


TEST(ScalingNone, AllZeroColumnIsRejectedUnderNoneButAConstantAtomPasses) {
    auto d = syntheticDesign(40, 8);
    unitL2Columns(d.X);
    d.X.col(4).setZero();
    dn::NormalizationParams params;
    try {
        dn::center_and_l2_normalize_X(d.X, params, 1e-6, false, dn::ScalingMode::NONE);
        FAIL() << "all-zero column accepted under NONE";
    } catch (const std::invalid_argument& e) {
        const std::string what = e.what();
        EXPECT_NE(what.find("column 4"), std::string::npos) << what;
        EXPECT_NE(what.find("ScalingMode::NONE"), std::string::npos) << what;
    }

    // A constant, non-zero atom (DC) is a legitimate column under NONE.
    d.X.col(4).setConstant(1.0 / std::sqrt(40.0));
    const Eigen::MatrixXd X0 = d.X;
    EXPECT_NO_THROW(dn::center_and_l2_normalize_X(d.X, params, 1e-6, false, dn::ScalingMode::NONE));
    EXPECT_TRUE(d.X == X0);
}


TEST(ScalingNone, ZscoredDesignUnderNoneWarnsAboutTheUnitL2Band) {
#ifndef CRAN_BUILD
    auto d = syntheticDesign(60, 8);
    dn::NormalizationParams params;
    dn::center_and_l2_normalize_X(d.X, params, 1e-6, false, dn::ScalingMode::ZSCORE);
    // Columns now have norm sqrt(59) ~ 7.7: outside [0.25, 4].
    testing::internal::CaptureStderr();
    dn::NormalizationParams none_params;
    dn::center_and_l2_normalize_X(d.X, none_params, 1e-6, false, dn::ScalingMode::NONE);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_NE(err.find("ScalingMode::NONE"), std::string::npos) << err;
    EXPECT_NE(err.find("8 of 8"), std::string::npos) << err;

    // A unit-L2 design is silent.
    auto u = syntheticDesign(60, 8);
    unitL2Columns(u.X);
    testing::internal::CaptureStderr();
    dn::center_and_l2_normalize_X(u.X, none_params, 1e-6, false, dn::ScalingMode::NONE);
    EXPECT_TRUE(testing::internal::GetCapturedStderr().empty());
#else
    SUCCEED();
#endif
}


// ========================================================================================
// Selector level
// ========================================================================================

TEST(ScalingNone, SelectorLeavesXAndYUntouchedAndReportsIdentityParams) {
    auto d = syntheticDesign(80, 20);
    unitL2Columns(d.X);
    const Eigen::MatrixXd X0 = d.X;
    const Eigen::VectorXd y0 = d.y;

    {
        Eigen::Map<Eigen::MatrixXd> X_map(d.X.data(), d.X.rows(), d.X.cols());
        Eigen::Map<Eigen::VectorXd> y_map(d.y.data(), d.y.size());
        TRexControl ctrl;
        ctrl.K = 5;
        ctrl.max_dummy_multiplier = 2;
        ctrl.scaling_mode = dn::ScalingMode::NONE;
        ctrl.tFDR = 0.2;
        ctrl.seed = 3;
        ctrl.verbose = false;
        TRexSelector sel(X_map, y_map, ctrl);
        EXPECT_TRUE(d.X == X0) << "X modified at construction under NONE";
        (void)sel.select();
        EXPECT_TRUE(d.X == X0) << "X modified by select() under NONE";
        EXPECT_TRUE(sel.get_X_means().isZero(0.0));
        EXPECT_TRUE((sel.get_X_scales().array() == 1.0).all());
        EXPECT_EQ(sel.get_y_mean(), 0.0);
    }
    EXPECT_TRUE(d.X == X0) << "X modified at destruction under NONE";
    EXPECT_TRUE(d.y == y0);
}


TEST(ScalingNone, NoneOnPrenormalizedDesignEqualsL2OnRawDesign) {
    // Raw design under the L2 default (n large enough that the planted
    // support {1, 2, 3} is found, so the equivalence is not vacuous).
    auto raw = syntheticDesign(300, 60);
    const SelectorRun l2 = runSelector(raw.X, raw.y, dn::ScalingMode::L2,
                                       /*tFDR=*/0.2, /*seed=*/11, /*K=*/20);

    // The same design pre-normalized by the user with the library helpers,
    // then run under NONE with the same seed.
    auto pre = syntheticDesign(300, 60);
    dn::NormalizationParams params;
    dn::center_y(pre.y, params);
    dn::center_and_l2_normalize_X(pre.X, params, 1e-6, false, dn::ScalingMode::L2);
    const SelectorRun none = runSelector(pre.X, pre.y, dn::ScalingMode::NONE,
                                         /*tFDR=*/0.2, /*seed=*/11, /*K=*/20, /*precentered=*/true);

    EXPECT_EQ(l2.T_stop, none.T_stop);
    EXPECT_TRUE(l2.selected_var == none.selected_var);
    EXPECT_TRUE(l2.phi_prime == none.phi_prime) << "Phi_prime differs bitwise";
    // Non-vacuity: something from the planted support {1, 2, 3} is selected.
    const auto selected = selectedIndices(l2.selected_var);
    EXPECT_FALSE(selected.empty()) << "T_stop " << l2.T_stop;
    for (std::size_t j : selected) { EXPECT_TRUE(j >= 1 && j <= 3) << "false positive " << j; }
}


TEST(ScalingNone, InterceptFreeDictionaryIsRejectedUnderL2AndSelectableUnderNone) {
    // Under the L2 default the DC atom is constant after centering: rejected
    // with the column named, X unmodified.
    {
        auto dict = interceptFreeDictionary();
        const Eigen::MatrixXd X0 = dict.X;
        Eigen::Map<Eigen::MatrixXd> X_map(dict.X.data(), dict.X.rows(), dict.X.cols());
        Eigen::Map<Eigen::VectorXd> y_map(dict.y.data(), dict.y.size());
        TRexControl ctrl;
        ctrl.K = 10;
        try {
            ctrl.tFDR = 0.2;
            ctrl.seed = 11;
            ctrl.verbose = false;
            TRexSelector sel(X_map, y_map, ctrl);
            FAIL() << "constant DC atom accepted under L2";
        } catch (const std::invalid_argument& e) {
            const std::string what = e.what();
            EXPECT_NE(what.find("column 0"), std::string::npos) << what;
            EXPECT_NE(what.find("ScalingMode::NONE"), std::string::npos) << what;
        }
        EXPECT_TRUE(dict.X == X0);
    }

    // Under NONE the dictionary is used as supplied and the DC atom is a
    // selectable variable: the planted support (DC, cos 3, sin 5) is
    // recovered, with at most one extra atom (tFDR 0.2 permits a false
    // positive; the partial window correlates neighboring harmonics).
    {
        auto dict = interceptFreeDictionary();
        const Eigen::MatrixXd X0 = dict.X;
        const SelectorRun none = runSelector(dict.X, dict.y, dn::ScalingMode::NONE,
                                     /*tFDR=*/0.2, /*seed=*/11, /*K=*/20);
        EXPECT_TRUE(dict.X == X0);
        const auto selected = selectedIndices(none.selected_var);
        for (std::size_t j : dict.support) {
            EXPECT_NE(none.selected_var(static_cast<Eigen::Index>(j)), 0)
                << "planted atom " << j << " not selected; T_stop " << none.T_stop
                << ", Phi_prime " << none.phi_prime.transpose();
        }
        EXPECT_LE(selected.size(), dict.support.size() + 1)
            << "Phi_prime " << none.phi_prime.transpose();
        // The DC atom is the strongest variable of the run.
        EXPECT_EQ(none.phi_prime(0), none.phi_prime.maxCoeff());
    }
}


TEST(ScalingNone, SelectorRejectsNonFiniteInputInEveryMode) {
    for (auto mode : {dn::ScalingMode::L2, dn::ScalingMode::ZSCORE, dn::ScalingMode::NONE}) {
        auto d = syntheticDesign(40, 8);
        unitL2Columns(d.X);
        d.X(1, 2) = std::numeric_limits<double>::quiet_NaN();
        Eigen::Map<Eigen::MatrixXd> X_map(d.X.data(), d.X.rows(), d.X.cols());
        Eigen::Map<Eigen::VectorXd> y_map(d.y.data(), d.y.size());
        TRexControl ctrl;
        ctrl.K = 3;
        ctrl.scaling_mode = mode;
        ctrl.tFDR = 0.2;
        ctrl.seed = 1;
        ctrl.verbose = false;
        EXPECT_THROW(TRexSelector(X_map, y_map, ctrl), std::invalid_argument);

        // A failed constructor must release the buffer claim: a second
        // selector on the same (repaired) buffer constructs.
        d.X(1, 2) = 0.1;
        ctrl.tFDR = 0.2;
        ctrl.seed = 1;
        ctrl.verbose = false;
        EXPECT_NO_THROW(TRexSelector(X_map, y_map, ctrl));
    }
}



// ----------------------------------------------------------------------------
// Derived selectors: their dummies are drawn from the WORKING X (cluster
// Choleskys, dependency estimates), so NONE on the pre-normalized design must
// reproduce L2 on the raw design there as well.
// ----------------------------------------------------------------------------

namespace {

struct DerivedRun {
    Eigen::VectorXi selected_var;
    Eigen::VectorXd phi_prime;
    std::size_t T_stop;
};

DerivedRun runGvs(Eigen::MatrixXd& X, Eigen::VectorXd& y, dn::ScalingMode mode, bool precentered = false,
                  double lambda2 = 0.5, double tFDR = 0.2) {
    using trex::trex_selector_methods::ad::trex_gvs::TRexGVSSelector;
    using trex::trex_selector_methods::ad::trex_gvs::TRexGVSControl;
    using trex::trex_selector_methods::ad::trex_gvs::GVSType;
    namespace disp = trex::trex_selector_methods::ad::utils::solver_dispatch;

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TRexGVSControl ctrl;
    ctrl.gvs_type = GVSType::EN;
    ctrl.lambda2 = lambda2;                   // fixed: no CV tuner
    ctrl.solver_type = disp::TSolverType::TENET;
    ctrl.K = 5;
    ctrl.max_dummy_multiplier = 2;
    ctrl.scaling_mode = mode;
    ctrl.precentered = precentered;

    ctrl.tFDR = tFDR;
    ctrl.seed = 11;
    ctrl.verbose = false;
    TRexGVSSelector sel(X_map, y_map, ctrl);
    (void)sel.select();
    return {sel.get_selected_var(), sel.get_Phi_prime(), sel.get_T_stop()};
}

DerivedRun runDa(Eigen::MatrixXd& X, Eigen::VectorXd& y, dn::ScalingMode mode, bool precentered = false) {
    using trex::trex_selector_methods::ad::trex_da::TRexDASelector;
    using trex::trex_selector_methods::ad::trex_da::TRexDAControl;
    using trex::trex_selector_methods::ad::trex_da::DAMethod;

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TRexDAControl ctrl;
    ctrl.da_method = DAMethod::BT;
    ctrl.K = 5;
    ctrl.max_dummy_multiplier = 2;
    ctrl.scaling_mode = mode;
    ctrl.precentered = precentered;

    ctrl.tFDR = 0.2;
    ctrl.seed = 11;
    ctrl.verbose = false;
    TRexDASelector sel(X_map, y_map, ctrl);
    (void)sel.select();
    return {sel.get_selected_var(), sel.get_Phi_prime(), sel.get_T_stop()};
}

RawDesign prenormalized(const RawDesign& raw) {
    RawDesign pre = raw;
    dn::NormalizationParams params;
    dn::center_y(pre.y, params);
    dn::center_and_l2_normalize_X(pre.X, params, 1e-6, false, dn::ScalingMode::L2);
    return pre;
}

} // namespace


/** @brief Under NONE with precentered the selector checks once that X and y are centered and warns
 *  otherwise. A pre-normalized design is silent, and without precentered nothing is checked. */
TEST(ScalingNone, PrecenteredUnderNoneWarnsOnDataThatAreNotCentered) {
#ifndef CRAN_BUILD
    auto construct = [](RawDesign d, bool precentered) {
        Eigen::Map<Eigen::MatrixXd> X_map(d.X.data(), d.X.rows(), d.X.cols());
        Eigen::Map<Eigen::VectorXd> y_map(d.y.data(), d.y.size());
        TRexControl ctrl;
        ctrl.scaling_mode = dn::ScalingMode::NONE;
        ctrl.precentered = precentered;
        ctrl.tFDR = 0.2;
        ctrl.seed = 11;
        ctrl.verbose = false;
        testing::internal::CaptureStderr();
        { TRexSelector sel(X_map, y_map, ctrl); }
        return testing::internal::GetCapturedStderr();
    };
    const RawDesign raw = syntheticDesign(60, 8);
    const std::string warned = construct(raw, true);
    EXPECT_NE(warned.find("TRexSelector: under ScalingMode::NONE with precentered = true, 8 of 8 design columns "
                          "and the response are not centered"),
              std::string::npos) << warned;
    EXPECT_EQ(construct(prenormalized(raw), true).find("with precentered"), std::string::npos);
    EXPECT_EQ(construct(raw, false).find("with precentered"), std::string::npos);
#endif
}


/** @brief Every solver type of the base selector, and TIKNET in T-Rex+Tikhonov, selects under NONE with
 *  precentered on a pre-normalized design exactly what it selects under L2 on the raw design (T_stop, selection
 *  and Phi_prime bitwise). The four solvers of T-Rex+GVS are compared path by path in
 *  test_trex_enet_quartet_selectors.cpp. */
TEST(ScalingNone, EverySolverTypeUnderNoneWithPrecenteredSelectsAsUnderL2) {
    namespace disp = trex::trex_selector_methods::ad::utils::solver_dispatch;
    namespace tk = trex::trex_selector_methods::ad::trex_tikhonov;
    using disp::TSolverType;
    const RawDesign raw = syntheticDesign(80, 30, 5);
    const RawDesign pre = prenormalized(raw);
    auto run = [](RawDesign d, dn::ScalingMode mode, bool precentered, TSolverType st) {
        Eigen::Map<Eigen::MatrixXd> X_map(d.X.data(), d.X.rows(), d.X.cols());
        Eigen::Map<Eigen::VectorXd> y_map(d.y.data(), d.y.size());
        TRexControl ctrl;
        ctrl.K = 5;
        ctrl.max_dummy_multiplier = 2;
        ctrl.solver_type = st;
        ctrl.scaling_mode = mode;
        ctrl.precentered = precentered;
        ctrl.tFDR = 0.2;
        ctrl.seed = 11;
        ctrl.verbose = false;
        TRexSelector sel(X_map, y_map, ctrl);
        (void)sel.select();
        return DerivedRun{sel.get_selected_var(), sel.get_Phi_prime(), sel.get_T_stop()};
    };
    for (TSolverType st : {TSolverType::TLARS, TSolverType::TLASSO, TSolverType::TENET, TSolverType::TENET_AUG,
                           TSolverType::TSTEPWISE, TSolverType::TSTAGEWISE, TSolverType::TOMP, TSolverType::TGP,
                           TSolverType::TACGP, TSolverType::TMP, TSolverType::TNCGMP, TSolverType::TOOLS,
                           TSolverType::TAFS}) {
        const DerivedRun l2 = run(raw, dn::ScalingMode::L2, false, st);
        const DerivedRun none = run(pre, dn::ScalingMode::NONE, true, st);
        EXPECT_EQ(l2.T_stop, none.T_stop) << "solver type " << static_cast<int>(st);
        EXPECT_TRUE(l2.selected_var == none.selected_var) << "solver type " << static_cast<int>(st);
        EXPECT_TRUE(l2.phi_prime == none.phi_prime) << "solver type " << static_cast<int>(st);
    }

    auto run_tiknet = [](RawDesign d, dn::ScalingMode mode, bool precentered) {
        Eigen::Map<Eigen::MatrixXd> X_map(d.X.data(), d.X.rows(), d.X.cols());
        Eigen::Map<Eigen::VectorXd> y_map(d.y.data(), d.y.size());
        tk::TRexTikhonovControl ctrl;
        Eigen::SparseMatrix<double> K(d.X.cols(), d.X.cols());
        K.setIdentity();
        ctrl.tikhonov_K = K;
        ctrl.K = 5;
        ctrl.max_dummy_multiplier = 2;
        ctrl.scaling_mode = mode;
        ctrl.precentered = precentered;
        ctrl.tFDR = 0.2;
        ctrl.seed = 11;
        ctrl.verbose = false;
        tk::TRexTikhonovSelector sel(X_map, y_map, ctrl);
        (void)sel.select();
        return DerivedRun{sel.get_selected_var(), sel.get_Phi_prime(), sel.get_T_stop()};
    };
    const DerivedRun l2 = run_tiknet(raw, dn::ScalingMode::L2, false);
    const DerivedRun none = run_tiknet(pre, dn::ScalingMode::NONE, true);
    EXPECT_EQ(l2.T_stop, none.T_stop) << "TIKNET";
    EXPECT_TRUE(l2.selected_var == none.selected_var) << "TIKNET";
    EXPECT_TRUE(l2.phi_prime == none.phi_prime) << "TIKNET";
}


TEST(ScalingNone, GvsNoneOnPrenormalizedDesignEqualsL2OnRawDesign) {
    auto raw = syntheticDesign(120, 30);
    auto pre = prenormalized(raw);
    const DerivedRun l2   = runGvs(raw.X, raw.y, dn::ScalingMode::L2);
    const DerivedRun none = runGvs(pre.X, pre.y, dn::ScalingMode::NONE, /*precentered=*/true);
    EXPECT_EQ(l2.T_stop, none.T_stop);
    EXPECT_TRUE(l2.selected_var == none.selected_var);
    EXPECT_TRUE(l2.phi_prime == none.phi_prime) << "Phi_prime differs bitwise";
}


TEST(ScalingNone, DaNoneOnPrenormalizedDesignEqualsL2OnRawDesign) {
    auto raw = syntheticDesign(120, 30);
    auto pre = prenormalized(raw);
    const DerivedRun l2   = runDa(raw.X, raw.y, dn::ScalingMode::L2);
    const DerivedRun none = runDa(pre.X, pre.y, dn::ScalingMode::NONE, /*precentered=*/true);
    EXPECT_EQ(l2.T_stop, none.T_stop);
    EXPECT_TRUE(l2.selected_var == none.selected_var);
    EXPECT_TRUE(l2.phi_prime == none.phi_prime) << "Phi_prime differs bitwise";
}



/** @brief Under NONE a selector writes nothing into the design, so the design
 *  may be a memory-mapped file opened ReadOnly: the run equals the in-memory
 *  run and leaves the file as it was. A scaling mode that standardizes in
 *  place is refused for such a file. */
TEST(ScalingNone, SelectorsReadAReadOnlyMemoryMappedDesign) {
    namespace mm = trex::utils::memmap;
    namespace fs = std::filesystem;

    auto pre = syntheticDesign(300, 60);
    dn::NormalizationParams params;
    dn::center_y(pre.y, params);
    dn::center_and_l2_normalize_X(pre.X, params, 1e-6, false, dn::ScalingMode::L2);
    const Eigen::MatrixXd design = pre.X;

    const std::string file = (fs::path(::testing::TempDir()) / "trex_readonly_design.bin").string();
    fs::remove(file);
    {
        mm::MemoryMappedMatrix<double> writer(file, design.rows(), design.cols(), mm::AccessMode::READ_WRITE);
        writer.get_map() = design;
    }

    // The in-memory reference
    Eigen::MatrixXd X_memory = design;
    Eigen::VectorXd y_memory = pre.y;
    const SelectorRun reference = runSelector(X_memory, y_memory, dn::ScalingMode::NONE, 0.2, 11, 20);

    {
        mm::MemoryMappedMatrix<double> mapped(file, design.rows(), design.cols(), mm::AccessMode::READ_ONLY);

        // The refusal: L2 and ZSCORE standardize the design in place.
        EXPECT_THROW(mapped.get_map_for(dn::writes_design(dn::ScalingMode::L2)), std::logic_error);
        EXPECT_THROW(mapped.get_map_for(dn::writes_design(dn::ScalingMode::ZSCORE)), std::logic_error);

        // The base selector
        {
            auto X_map = mapped.get_map_for(dn::writes_design(dn::ScalingMode::NONE));
            Eigen::VectorXd y = pre.y;
            Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());
            TRexControl ctrl;
            ctrl.K = 20;
            ctrl.max_dummy_multiplier = 2;
            ctrl.scaling_mode = dn::ScalingMode::NONE;
            ctrl.tFDR = 0.2;
            ctrl.seed = 11;
            ctrl.verbose = false;
            TRexSelector sel(X_map, y_map, ctrl);
            const auto res = sel.select();
            EXPECT_TRUE(res.selected_var == reference.selected_var);
            EXPECT_TRUE(sel.get_Phi_prime() == reference.phi_prime);
            EXPECT_EQ(sel.get_T_stop(), reference.T_stop);
        }

        // A dependency-aware selector and a grouped selector complete as well.
        {
            auto X_map = mapped.get_map_for(false);
            Eigen::VectorXd y = pre.y;
            Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());
            trex::trex_selector_methods::ad::trex_da::TRexDAControl ctrl;
            ctrl.da_method = trex::trex_selector_methods::ad::trex_da::DAMethod::AR1;
            ctrl.K = 10;
            ctrl.scaling_mode = dn::ScalingMode::NONE;
            ctrl.tFDR = 0.2;
            ctrl.seed = 11;
            ctrl.verbose = false;
            trex::trex_selector_methods::ad::trex_da::TRexDASelector sel(X_map, y_map, ctrl);
            EXPECT_NO_THROW(sel.select());
        }
        {
            auto X_map = mapped.get_map_for(false);
            Eigen::VectorXd y = pre.y;
            Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());
            trex::trex_selector_methods::ad::trex_gvs::TRexGVSControl ctrl;
            ctrl.K = 10;
            ctrl.scaling_mode = dn::ScalingMode::NONE;
            ctrl.tFDR = 0.2;
            ctrl.seed = 11;
            ctrl.verbose = false;
            trex::trex_selector_methods::ad::trex_gvs::TRexGVSSelector sel(X_map, y_map, ctrl);
            EXPECT_NO_THROW(sel.select());
        }

        // The file is as it was.
        EXPECT_TRUE(mapped.get_reader_map() == design);
    }

    fs::remove(file);
}

} // namespace trex::test::trex_selector_methods::scaling_none
