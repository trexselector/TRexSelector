// =================================================================================
// test_trex_gvs.cpp
// =================================================================================

// google test includes
#include <gtest/gtest.h>

// Eigen include
#include <Eigen/Dense>
#include <Eigen/Sparse>

// std includes
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// project trex includes
#include <trex_selector_methods/ad/trex_core/trex.hpp>
#include <trex_selector_methods/ad/trex_da/trex_da.hpp>
#include <trex_selector_methods/ad/trex_gvs/trex_gvs.hpp>
#include <trex_selector_methods/ad/trex_tikhonov/trex_tikhonov.hpp>

// project utils includes
#include <utils/datageneration/utils_datagen.hpp>

// =================================================================================

// Embed into test namespace
namespace trex::test::trex_selector_methods::ad::trex_gvs {

// Namespace aliases for convenience
using namespace trex::trex_selector_methods::ad::trex_gvs;
using namespace trex::trex_selector_methods::ad::trex_core;
using namespace trex::trex_selector_methods::ad::utils::solver_dispatch;
using namespace trex::ml_methods::clustering::hierarchical::agglomerative;

// =================================================================================

class TRexGVSTest : public ::testing::Test {
protected:
    Eigen::MatrixXd X;
    Eigen::VectorXd y;
    Eigen::Map<Eigen::MatrixXd> X_map;
    Eigen::Map<Eigen::VectorXd> y_map;

    TRexGVSTest()
        : X(Eigen::MatrixXd::Random(20, 10)),
          y(Eigen::VectorXd::Random(20)),
          X_map(X.data(), X.rows(), X.cols()),
          y_map(y.data(), y.size()) {}
};


/** @brief lambda2 = 0 gives one warning in the constructor, a positive lambda2 none. */
TEST_F(TRexGVSTest, Warning_LambdaTwoZeroIsTheDegenerateCase) {
    const std::string marker = "TRexGVSSelector: lambda2 = 0 is the degenerate no-ridge case";
    for (double lambda2 : {0.0, 0.5}) {
        TRexGVSControl control;
        control.K = 3;
        control.lambda2 = lambda2;
        testing::internal::CaptureStderr();
        control.tFDR = 0.2;
        control.seed = 1;
        control.verbose = false;
        TRexGVSSelector selector(X_map, y_map, control);
        const std::string err = testing::internal::GetCapturedStderr();
        EXPECT_EQ(err.find(marker) != std::string::npos, lambda2 == 0.0) << "lambda2 " << lambda2;
    }
}

/** @brief Construct a new test f object to validate constructor constraints. */
TEST_F(TRexGVSTest, Validation_ThrowsOnSolverMismatch) {

    TRexGVSControl gvs_params;

    // EN requires TENET. Giving it TLASSO should throw.
    gvs_params.gvs_type = GVSType::EN;
    gvs_params.solver_type = TSolverType::TLASSO;
    EXPECT_THROW(TRexGVSSelector(X_map, y_map, gvs_params),
                 std::invalid_argument);

    // EN refuses the solvers of the IEN track.
    gvs_params.solver_type = TSolverType::TIENET;
    EXPECT_THROW(TRexGVSSelector(X_map, y_map, gvs_params),
                 std::invalid_argument);

    // IEN requires TIENET or TIENET_AUG. An explicit TENET_AUG throws.
    gvs_params.gvs_type = GVSType::IEN;
    gvs_params.solver_type = TSolverType::TENET_AUG;
    EXPECT_THROW(TRexGVSSelector(X_map, y_map, gvs_params),
                 std::invalid_argument);

    // ... and so should the pre-rework TLASSO requirement.
    gvs_params.solver_type = TSolverType::TLASSO;
    EXPECT_THROW(TRexGVSSelector(X_map, y_map, gvs_params),
                 std::invalid_argument);

    // IEN + TIENET_AUG constructs.
    gvs_params.solver_type = TSolverType::TIENET_AUG;
    EXPECT_NO_THROW(TRexGVSSelector(X_map, y_map, gvs_params));

    // IEN + TIENET (native pathwise) constructs.
    gvs_params.solver_type = TSolverType::TIENET;
    EXPECT_NO_THROW(TRexGVSSelector(X_map, y_map, gvs_params));
}


/** @brief solver_type names the solver on both tracks: TENET and TENET_AUG on the EN track, TIENET and
 *  TIENET_AUG on the IEN track, where the default TENET stands for TIENET and selects as TIENET does. */
TEST_F(TRexGVSTest, Validation_SolverTypeIsTheOneKnobOfBothTracks) {
    for (auto st : {TSolverType::TENET, TSolverType::TENET_AUG}) {
        TRexGVSControl ctrl;
        ctrl.gvs_type = GVSType::EN;
        ctrl.solver_type = st;
        EXPECT_NO_THROW(TRexGVSSelector(X_map, y_map, ctrl));
    }

    // The default TENET on the IEN track runs TIENET: the same selection as an explicit TIENET
    const Eigen::MatrixXd X0 = X;
    const Eigen::VectorXd y0 = y;
    auto ien_selection = [&](TSolverType st) {
        Eigen::MatrixXd Xc = X0;
        Eigen::VectorXd yc = y0;
        Eigen::Map<Eigen::MatrixXd> Xm(Xc.data(), Xc.rows(), Xc.cols());
        Eigen::Map<Eigen::VectorXd> ym(yc.data(), yc.size());
        TRexGVSControl ctrl;
        ctrl.gvs_type = GVSType::IEN;
        ctrl.solver_type = st;
        ctrl.lambda2 = 1.0;
        ctrl.K = 3;
        ctrl.tFDR = 0.3;
        ctrl.seed = 7;
        ctrl.verbose = false;
        TRexGVSSelector selector(Xm, ym, ctrl);
        return Eigen::VectorXi(selector.select().selected_var);
    };
    EXPECT_TRUE((ien_selection(TSolverType::TENET).array() == ien_selection(TSolverType::TIENET).array()).all());
}


/** @brief Construct a new test f object to validate permutation L-Loop constraints. */
TEST_F(TRexGVSTest, Validation_ThrowsOnPermutationLLoop) {
    TRexGVSControl gvs_params;
    gvs_params.solver_type = TSolverType::TENET;

    // Permutation is mechanically invalid for GVS MVN dummies
    gvs_params.lloop_strategy = LLoopStrategy::PERMUTATION;
    EXPECT_THROW(TRexGVSSelector(X_map, y_map, gvs_params),
                 std::invalid_argument);

    gvs_params.lloop_strategy = LLoopStrategy::PERMUTATION_SEEDED;
    EXPECT_THROW(TRexGVSSelector(X_map, y_map, gvs_params),
                 std::invalid_argument);
}


/** @brief Construct a new test f object to validate GVS-specific controls. */
TEST_F(TRexGVSTest, Validation_ThrowsOnInvalidGVSParameters) {
    TRexGVSControl gvs_params;
    gvs_params.solver_type = TSolverType::TENET; // Default to valid

    // Invalid corr_max
    gvs_params.corr_max = 1.5;
    EXPECT_THROW(TRexGVSSelector(X_map, y_map, gvs_params),
                 std::invalid_argument);
    gvs_params.corr_max = 0.5; // Reset

    // Bad prior groups length
    gvs_params.prior_groups = {0, 1, 1}; // length must match p = 10
    EXPECT_THROW(TRexGVSSelector(X_map, y_map, gvs_params),
                 std::invalid_argument);

    // Correct length, but non-contiguous
    gvs_params.prior_groups = {
        0, 0, 0, 0, 0, 2, 2, 2, 2, 2}; // Missing 1
    EXPECT_THROW(TRexGVSSelector(X_map, y_map, gvs_params),
                 std::invalid_argument);

    // An id beyond p - 1 is a gap, refused before a vector of ids as long as the id is built
    gvs_params.prior_groups = {0, 0, 0, 0, 0, 1, 1, 1, 1, Eigen::Index{1} << 40};
    try {
        TRexGVSSelector selector(X_map, y_map, gvs_params);
        FAIL() << "expected std::invalid_argument";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("TRexGVSSelector: the group ids of prior_groups must run from 0 to "
                                             "M - 1 without gaps. Got: id = 1099511627776"),
                  std::string::npos) << e.what();
    }

    // Right length, contiguous
    gvs_params.prior_groups = {
        0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
    EXPECT_NO_THROW(TRexGVSSelector(X_map, y_map, gvs_params));
}


/** @brief A selector that clusters the columns refuses a design of one column at construction, with its own
 *  name and before X is touched: T-Rex+GVS without prior_groups, T-Rex+DA with BT, and T-Rex+Tikhonov with
 *  cluster_dummies and without prior_groups. With prior_groups GVS takes the column. */
TEST(TRexClusteringSelectors, OneColumnIsRefusedWhereTheColumnsAreClustered) {
    namespace da = trex::trex_selector_methods::ad::trex_da;
    namespace tik = trex::trex_selector_methods::ad::trex_tikhonov;
    Eigen::MatrixXd X = 2.0 * Eigen::MatrixXd::Random(20, 1) + Eigen::MatrixXd::Constant(20, 1, 3.0);
    Eigen::VectorXd y = X.col(0) + Eigen::VectorXd::Random(20);
    const Eigen::MatrixXd X0 = X;
    Eigen::Map<Eigen::MatrixXd> Xm(X.data(), 20, 1);
    Eigen::Map<Eigen::VectorXd> ym(y.data(), 20);
    auto refusal = [&](auto build) -> std::string {
        try {
            build();
        } catch (const std::invalid_argument& e) {
            return e.what();
        }
        return "no refusal";
    };

    TRexGVSControl gvs_ctrl;
    gvs_ctrl.verbose = false;
    EXPECT_EQ(refusal([&] { TRexGVSSelector s(Xm, ym, gvs_ctrl); }),
              "TRexGVSSelector: without prior_groups the selector clusters the columns, which needs at least 2 of "
              "them. Got: p = 1");
    da::TRexDAControl da_ctrl;
    da_ctrl.da_method = da::DAMethod::BT;
    da_ctrl.verbose = false;
    EXPECT_EQ(refusal([&] { da::TRexDASelector s(Xm, ym, da_ctrl); }),
              "TRexDASelector: da_method = BT clusters the columns, which needs at least 2 of them. Got: p = 1");
    tik::TRexTikhonovControl tik_ctrl;
    Eigen::SparseMatrix<double> K(1, 1);
    K.setIdentity();
    tik_ctrl.tikhonov_K = K;
    tik_ctrl.verbose = false;
    EXPECT_EQ(refusal([&] { tik::TRexTikhonovSelector s(Xm, ym, tik_ctrl); }),
              "TRexTikhonovSelector: cluster_dummies without prior_groups clusters the columns, which needs at least "
              "2 of them. Got: p = 1");
    EXPECT_TRUE((X.array() == X0.array()).all()) << "a refused selector touched X";

    gvs_ctrl.prior_groups = {0};
    EXPECT_NO_THROW({ TRexGVSSelector s(Xm, ym, gvs_ctrl); });
}


/** @brief Test that unsupported solver types (e.g., TLARS) are rejected. */
TEST_F(TRexGVSTest, Validation_ThrowsOnUnsupportedSolver_TLARS) {
    TRexGVSControl gvs_params;
    gvs_params.solver_type = TSolverType::TLARS; // TLARS is illegal for GVS

    // Test rejection for EN
    gvs_params.gvs_type = GVSType::EN;
    EXPECT_THROW({
        TRexGVSSelector selector(X_map, y_map, gvs_params);
    }, std::invalid_argument);

    // Test rejection for IEN
    gvs_params.gvs_type = GVSType::IEN;
    EXPECT_THROW({
        TRexGVSSelector selector(X_map, y_map, gvs_params);
    }, std::invalid_argument);
}


/** @brief A fully-defaulted TRexGVSControl (no field overrides) must
 *  construct without throwing: its default solver_type TENET fits the
 *  default gvs_type = EN, unlike the default of the base control (TLARS). */
TEST_F(TRexGVSTest, Construction_DefaultParametersDoNotThrow) {
    EXPECT_NO_THROW({
        auto selector_control = TRexGVSControl();
        selector_control.seed = 42;
        selector_control.verbose = false;
        TRexGVSSelector selector(X_map, y_map, selector_control);
    });
}


/** @brief The base settings are fields of the GVS control, and the run takes them. */
TEST_F(TRexGVSTest, Control_BaseSettingsAreFieldsOfTheControl) {
    TRexGVSControl ctrl;
    EXPECT_EQ(ctrl.solver_type, TSolverType::TENET);
    ctrl.K = 7;
    ctrl.max_dummy_multiplier = 3;
    ctrl.use_max_T_stop = false;
    ctrl.seed = 42;
    ctrl.verbose = false;
    TRexGVSSelector selector(X_map, y_map, ctrl);
    EXPECT_EQ(selector.get_K(), 7U);
    EXPECT_EQ(selector.get_max_dummy_multiplier(), 3U);
    EXPECT_FALSE(selector.get_use_max_T_stop());
}


// ========================================================================================
// Data Integrity
// ========================================================================================

/** @brief X is restored to its original values after select() returns (object still alive). */
TEST_F(TRexGVSTest, DataIntegrity_XRestoredAfterSelect) {
    Eigen::MatrixXd X_copy = X;

    TRexGVSControl gvs_params;
    gvs_params.gvs_type = GVSType::EN;
    gvs_params.K = 3;
    gvs_params.max_dummy_multiplier = 2;
    gvs_params.solver_type = TSolverType::TENET;

    gvs_params.seed = 42;
    gvs_params.verbose = false;
    TRexGVSSelector selector(X_map, y_map, gvs_params);
    selector.select();

    EXPECT_TRUE(X.isApprox(X_copy, 1e-12))
        << "X was not restored after TRexGVSSelector::select().";
}


/** @brief X is restored to its original values when the object is destroyed without
 *         calling select() (normalization happens in the constructor). */
TEST_F(TRexGVSTest, DataIntegrity_XRestoredOnDestruction) {
    Eigen::MatrixXd X_copy = X;

    TRexGVSControl gvs_params;
    gvs_params.gvs_type = GVSType::EN;
    gvs_params.K = 3;
    gvs_params.max_dummy_multiplier = 2;
    gvs_params.solver_type = TSolverType::TENET;

    {
        gvs_params.seed = 42;
        gvs_params.verbose = false;
        TRexGVSSelector selector(X_map, y_map, gvs_params);
        // X is now normalized. Destructor fires here.
    }

    EXPECT_TRUE(X.isApprox(X_copy, 1e-12))
        << "X was not restored by TRexGVSSelector destructor.";
}


// ========================================================================================
// End-to-end selection (grouped data)
// ========================================================================================

namespace {

/** @brief Grouped synthetic design: two equicorrelated active groups (cols
 *  0-2 and 3-5, within-group correlation ~rho) among iid null predictors. */
struct GroupedData {
    Eigen::MatrixXd X;
    Eigen::VectorXd y;

    GroupedData(Eigen::Index n, Eigen::Index p, double rho, double sigma,
                unsigned int seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> N01(0.0, 1.0);

        X.resize(n, p);
        const double a = std::sqrt(rho);
        const double b = std::sqrt(1.0 - rho);
        for (int g = 0; g < 2; ++g) {
            Eigen::VectorXd shared(n);
            for (Eigen::Index i = 0; i < n; ++i) { shared(i) = N01(rng); }
            for (Eigen::Index j = 0; j < 3; ++j) {
                for (Eigen::Index i = 0; i < n; ++i) {
                    X(i, 3 * g + j) = a * shared(i) + b * N01(rng);
                }
            }
        }
        for (Eigen::Index j = 6; j < p; ++j) {
            for (Eigen::Index i = 0; i < n; ++i) { X(i, j) = N01(rng); }
        }

        // y = sum(group A) - sum(group B) + noise.
        y.resize(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            double signal = 0.0;
            for (Eigen::Index j = 0; j < 3; ++j) { signal += X(i, j); }
            for (Eigen::Index j = 3; j < 6; ++j) { signal -= X(i, j); }
            y(i) = signal + sigma * N01(rng);
        }
    }
};

/** @brief Run select() end-to-end for one GVS variant and check that the
 *  planted active groups are recovered with few false selections. */
void run_gvs_select_e2e(GVSType gvs_type,
                        TSolverType solver_type,
                        bool use_lars_inner = false,
                        double fixed_lambda2 = -1.0,
                        GVSLambda2Method lambda2_method =
                            GVSLambda2Method::CV_1SE_CCD) {
    const Eigen::Index n = 150, p = 40;
    GroupedData d(n, p, 0.75, 1.0, 7);
    Eigen::Map<Eigen::MatrixXd> X_map(d.X.data(), d.X.rows(), d.X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(d.y.data(), d.y.size());

    TRexGVSControl ctrl;
    ctrl.gvs_type  = gvs_type;
    ctrl.tenet_aug_use_lars = use_lars_inner;
    ctrl.lambda2 = fixed_lambda2;   // < 0 -> auto (CV via lambda2_method)
    ctrl.lambda2_method = lambda2_method;
    ctrl.solver_type = solver_type;
    ctrl.K = 5;
    ctrl.max_dummy_multiplier = 2;

    ctrl.tFDR = 0.2;
    ctrl.seed = 42;
    ctrl.verbose = false;
    TRexGVSSelector trex(X_map, y_map, ctrl);
    auto result = trex.select();
    const auto& g = trex.get_result();

    // Structural checks.
    ASSERT_EQ(result.selected_var.size(), p);
    EXPECT_EQ(g.gvs_type, gvs_type);
    EXPECT_GT(g.lambda2_used, 0.0);
    if (fixed_lambda2 > 0.0) { EXPECT_DOUBLE_EQ(g.lambda2_used, fixed_lambda2); }
    EXPECT_GE(g.num_groups, 2u);
    EXPECT_EQ(g.assigned_groups.size(), p);
    for (Eigen::Index j = 0; j < result.Phi_prime.size(); ++j) {
        EXPECT_LE(result.Phi_prime(j), 1.0);
    }

    // The stopping time of the selection: the row of Phi_mat that the selection is read from
    EXPECT_EQ(g.T_star, result.T_star);
    EXPECT_EQ(trex.get_T_star(), g.T_star);
    ASSERT_GE(g.T_star, 1u);
    EXPECT_LE(g.T_star, std::max<std::size_t>(g.T_stop - 1, 1));
    const auto row = static_cast<Eigen::Index>(g.T_star) - 1;
    for (Eigen::Index j = 0; j < p; ++j) {
        EXPECT_EQ(g.selected_var(j) == 1, g.Phi_mat(row, j) > g.v_thresh) << "variable " << j;
    }

    // Recovery: most planted actives (cols 0-5) selected, few nulls.
    int hits = 0, false_sel = 0;
    for (Eigen::Index j = 0; j < p; ++j) {
        if (result.selected_var(j) == 1) {
            if (j < 6) { ++hits; } else { ++false_sel; }
        }
    }
    EXPECT_GE(hits, 4)
        << "GVS variant failed to recover the planted active groups.";
    EXPECT_LE(false_sel, 4)
        << "GVS variant selected too many null variables.";
}

} // namespace


/** @brief EN with the Gram-based TENET solver recovers the planted groups. */
TEST_F(TRexGVSTest, EndToEnd_EN_TENET) {
    run_gvs_select_e2e(GVSType::EN, TSolverType::TENET);
}

/** @brief EN with the augmented-LASSO TENETAug solver recovers the planted
 *  groups. */
TEST_F(TRexGVSTest, EndToEnd_EN_TENETAug) {
    run_gvs_select_e2e(GVSType::EN, TSolverType::TENET_AUG);
}

/** @brief EN-aug with the pure-LARS inner solver (R type="lar" parity flag)
 *  recovers the planted groups — also exercises tenet_aug_use_lars. */
TEST_F(TRexGVSTest, EndToEnd_EN_TENETAug_LarsInner) {
    run_gvs_select_e2e(GVSType::EN, TSolverType::TENET_AUG, /*use_lars_inner=*/true);
}

/** @brief IEN (TIENETAug solver) recovers the planted groups.
 *
 *  lambda2 is pinned instead of CV-resolved: the IEN group-indicator rows
 *  scale with sqrt(lambda2), and the ridge-CV value (~26 in LARS units on
 *  this n > p design; identical to what the R reference would choose, since
 *  both use the same CV and the same * p/2 conversion for EN and IEN) makes
 *  the shared bottom rows dominate the augmented geometry — dummies become
 *  nearly collinear with their actives and nothing is selectable. Recovery
 *  is perfect for lambda2 <~ 2 on this design. Known lambda2 sensitivity
 *  of the IEN track, inherited from the reference (see compute_lambda2()). */
TEST_F(TRexGVSTest, EndToEnd_IEN_TIENETAug) {
    run_gvs_select_e2e(GVSType::IEN, TSolverType::TIENET_AUG,
                       /*use_lars_inner=*/false, /*fixed_lambda2=*/1.0);
}

/** @brief IEN with the native pathwise TIENET solver recovers the planted
 *  groups (same lambda2 pinning rationale as the TIENETAug test above). */
TEST_F(TRexGVSTest, EndToEnd_IEN_TIENET) {
    run_gvs_select_e2e(GVSType::IEN, TSolverType::TIENET,
                       /*use_lars_inner=*/false, /*fixed_lambda2=*/1.0);
}

/** @brief Memory-mapped GVS must select identically to the in-memory run:
 *  prepare_dummies_for_L_step writes the same cluster-MVN layers into the
 *  per-experiment mmap files as into the in-RAM buffers, and the T-steps
 *  reuse them without rewrite in both modes. Covers EN (TENET) and IEN
 *  (TIENET, pinned lambda2). */
TEST_F(TRexGVSTest, MemmapMatchesInMemory) {

    auto run_with = [&](GVSType gvs_type, TSolverType solver_type,
                        double fixed_lambda2, bool use_memory_mapping) {
        const Eigen::Index n = 150, p = 40;
        GroupedData d(n, p, 0.75, 1.0, 7);
        Eigen::Map<Eigen::MatrixXd> Xm(d.X.data(), d.X.rows(), d.X.cols());
        Eigen::Map<Eigen::VectorXd> ym(d.y.data(), d.y.size());

        TRexGVSControl ctrl;
        ctrl.gvs_type  = gvs_type;
        ctrl.lambda2  = fixed_lambda2;
        ctrl.solver_type = solver_type;
        ctrl.K = 5;
        ctrl.max_dummy_multiplier = 2;
        ctrl.use_memory_mapping = use_memory_mapping;
    
        ctrl.tFDR = 0.2;
        ctrl.seed = 42;
        ctrl.verbose = false;
        TRexGVSSelector trex(Xm, ym, ctrl);
        return trex.select().selected_var;
    };

    {
        const auto mem  = run_with(GVSType::EN,
                                   TSolverType::TENET, 1.0, false);
        const auto mmap = run_with(GVSType::EN,
                                   TSolverType::TENET, 1.0, true);
        ASSERT_EQ(mem.size(), mmap.size());
        EXPECT_TRUE((mem.array() == mmap.array()).all())
            << "EN: memory-mapped GVS selection differs from in-memory.";
    }
    {
        const auto mem  = run_with(GVSType::IEN,
                                   TSolverType::TIENET, 1.0, false);
        const auto mmap = run_with(GVSType::IEN,
                                   TSolverType::TIENET, 1.0, true);
        ASSERT_EQ(mem.size(), mmap.size());
        EXPECT_TRUE((mem.array() == mmap.array()).all())
            << "IEN/TIENET: memory-mapped GVS selection differs from "
               "in-memory.";
    }
}


/** @brief THE auto-lambda2 milestone: with the IEN-geometry profiled CV
 *  (ienet_cv_ccd, 1SE) the IEN track recovers the planted groups WITHOUT a
 *  hand-pinned lambda2 — the EN-shaped ridge CV chose ~26 on this design
 *  and collapsed the selection (see EndToEnd_IEN_TIENETAug's rationale). */
TEST_F(TRexGVSTest, EndToEnd_IEN_AutoLambda2_IenCcd) {
    run_gvs_select_e2e(GVSType::IEN, TSolverType::TIENET,
                       /*use_lars_inner=*/false, /*fixed_lambda2=*/-1.0,
                       GVSLambda2Method::CV_1SE_IEN_CCD);
}

/** @brief Auto-lambda2 via the analytic Tikhonov backbone (n > p here, so
 *  the contrast block cannot interpolate and the curve is informative). */
TEST_F(TRexGVSTest, EndToEnd_IEN_AutoLambda2_TikSvd) {
    run_gvs_select_e2e(GVSType::IEN, TSolverType::TIENET,
                       /*use_lars_inner=*/false, /*fixed_lambda2=*/-1.0,
                       GVSLambda2Method::CV_1SE_TIK_SVD);
}


/** @brief The IEN-geometry lambda2 methods require gvs_type = IEN (they
 *  consume the group structure); EN rejects them at construction, before any
 *  work, and compute_lambda2() keeps its own guard. */
TEST_F(TRexGVSTest, Validation_ThrowsOnIenLambdaMethodForEN) {
    GroupedData d(150, 40, 0.75, 1.0, 7);
    Eigen::Map<Eigen::MatrixXd> Xm(d.X.data(), d.X.rows(), d.X.cols());
    Eigen::Map<Eigen::VectorXd> ym(d.y.data(), d.y.size());

    TRexGVSControl ctrl;
    ctrl.gvs_type = GVSType::EN;
    ctrl.lambda2_method = GVSLambda2Method::CV_1SE_IEN_CCD;
    ctrl.solver_type = TSolverType::TENET;
    ctrl.K = 3;
    ctrl.max_dummy_multiplier = 2;

    ctrl.tFDR = 0.2;
    ctrl.seed = 42;
    ctrl.verbose = false;
    EXPECT_THROW(TRexGVSSelector(Xm, ym, ctrl), std::invalid_argument);
}


/** @brief The native pathwise TIENET and the row-augmented TIENETAug are
 *  mathematically equivalent; with identical seeds and dummies the two IEN
 *  sub-variants must select the same variables. */
TEST_F(TRexGVSTest, EndToEnd_TIENETMatchesTIENETAug) {
    const Eigen::Index n = 150, p = 40;

    auto run_variant = [&](TSolverType st) {
        GroupedData d(n, p, 0.75, 1.0, 7);
        Eigen::Map<Eigen::MatrixXd> Xm(d.X.data(), d.X.rows(), d.X.cols());
        Eigen::Map<Eigen::VectorXd> ym(d.y.data(), d.y.size());
        TRexGVSControl ctrl;
        ctrl.gvs_type  = GVSType::IEN;
        ctrl.lambda2  = 1.0;                    // FIXED, > 0
        ctrl.solver_type = st;
        ctrl.K = 5;
        ctrl.max_dummy_multiplier = 2;
        ctrl.tFDR = 0.2;
        ctrl.seed = 42;
        ctrl.verbose = false;
        TRexGVSSelector trex(Xm, ym, ctrl);
        return trex.select().selected_var;
    };

    const Eigen::VectorXi sel_native = run_variant(TSolverType::TIENET);
    const Eigen::VectorXi sel_aug    = run_variant(TSolverType::TIENET_AUG);

    EXPECT_TRUE((sel_native.array() == sel_aug.array()).all())
        << "TIENET and TIENETAug selected different variable sets.\n"
        << "  TIENET    n_selected = " << sel_native.sum() << "\n"
        << "  TIENETAug n_selected = " << sel_aug.sum();
}


/** @brief TENET (Gram-based EN) and TENETAug (augmented LASSO) are
 *  mathematically equivalent for lambda2 > 0; with identical seeds and
 *  dummies the two EN sub-variants must select the same variables. */
TEST_F(TRexGVSTest, EndToEnd_TENETAugMatchesTENET) {
    const Eigen::Index n = 150, p = 40;

    auto run_variant = [&](TSolverType st) {
        GroupedData d(n, p, 0.75, 1.0, 7);
        Eigen::Map<Eigen::MatrixXd> Xm(d.X.data(), d.X.rows(), d.X.cols());
        Eigen::Map<Eigen::VectorXd> ym(d.y.data(), d.y.size());
        TRexGVSControl ctrl;
        ctrl.gvs_type  = GVSType::EN;
        ctrl.solver_type = st;
        ctrl.K = 5;
        ctrl.max_dummy_multiplier = 2;
        ctrl.tFDR = 0.2;
        ctrl.seed = 42;
        ctrl.verbose = false;
        TRexGVSSelector trex(Xm, ym, ctrl);
        return trex.select().selected_var;
    };

    const Eigen::VectorXi sel_tenet =
        run_variant(TSolverType::TENET);
    const Eigen::VectorXi sel_aug =
        run_variant(TSolverType::TENET_AUG);

    EXPECT_TRUE((sel_tenet.array() == sel_aug.array()).all())
        << "TENET and TENETAug selected different variable sets.";
}


/** @brief DIAGNOSTIC: equivalence must also hold at a FIXED lambda2 (the doc
 *  claims mathematical equivalence for any lambda2 > 0). Reproduces the R
 *  conditions where a divergence was observed: fixed lambda2 = 0.1, small
 *  design, default-ish K / dummy multiplier. */
TEST_F(TRexGVSTest, EndToEnd_TENETAugMatchesTENET_FixedLambda2) {
    const Eigen::Index n = 60, p = 15;

    // Unstructured iid-Gaussian design with signal in a few columns, mirroring
    // the R reproduction (which diverged). Built once, shared by both variants.
    Eigen::MatrixXd Xd(n, p);
    Eigen::VectorXd yd(n);
    {
        std::mt19937 rng(123);
        std::normal_distribution<double> N01(0.0, 1.0);
        for (Eigen::Index j = 0; j < p; ++j)
            for (Eigen::Index i = 0; i < n; ++i) Xd(i, j) = N01(rng);
        for (Eigen::Index i = 0; i < n; ++i)
            yd(i) = 3.0 * Xd(i, 0) - 2.0 * Xd(i, 1) + 2.0 * Xd(i, 4) + N01(rng);
    }

    auto run_variant = [&](TSolverType st) {
        Eigen::Map<Eigen::MatrixXd> Xm(Xd.data(), Xd.rows(), Xd.cols());
        Eigen::Map<Eigen::VectorXd> ym(yd.data(), yd.size());
        TRexGVSControl ctrl;
        ctrl.gvs_type  = GVSType::EN;
        ctrl.lambda2  = 0.1;                    // FIXED, > 0
        ctrl.solver_type = st;
        ctrl.K = 20;
        ctrl.max_dummy_multiplier = 10;
        ctrl.tFDR = 0.2;
        ctrl.seed = 1;
        ctrl.verbose = false;
        TRexGVSSelector trex(Xm, ym, ctrl);
        return trex.select().selected_var;
    };

    const Eigen::VectorXi sel_tenet =
        run_variant(TSolverType::TENET);
    const Eigen::VectorXi sel_aug =
        run_variant(TSolverType::TENET_AUG);

    EXPECT_TRUE((sel_tenet.array() == sel_aug.array()).all())
        << "TENET and TENETAug diverged at fixed lambda2 = 0.1.\n"
        << "  TENET     n_selected = " << sel_tenet.sum() << "\n"
        << "  TENETAug  n_selected = " << sel_aug.sum();
}


// ========================================================================================
// ZSCORE scaling mode (2026-07: GVS made mode-complete)
// ========================================================================================

namespace {

/** @brief Run one GVS EN selection on shared grouped data with the given
 *         scaling mode; auto-CV lambda2 (< 0 sentinel). Copies X/y because
 *         the selector normalizes X in place. */
Eigen::VectorXi run_gvs_with_mode(
    const GroupedData& d,
    trex::trex_selector_methods::ad::utils::data_normalizer::ScalingMode mode,
    TSolverType st,
    int seed) {

    Eigen::MatrixXd Xc = d.X;
    Eigen::VectorXd yc = d.y;
    Eigen::Map<Eigen::MatrixXd> Xm(Xc.data(), Xc.rows(), Xc.cols());
    Eigen::Map<Eigen::VectorXd> ym(yc.data(), yc.size());

    TRexGVSControl ctrl;
    ctrl.gvs_type  = GVSType::EN;
    ctrl.lambda2  = -1.0;  // auto (ridge CV)
    ctrl.solver_type  = st;
    ctrl.K = 5;
    ctrl.max_dummy_multiplier = 2;
    ctrl.scaling_mode = mode;

    ctrl.tFDR = 0.2;
    ctrl.seed = seed;
    ctrl.verbose = false;
    TRexGVSSelector trex(Xm, ym, ctrl);
    return trex.select().selected_var;
}

} // namespace


/** @brief GVS end-to-end under ZSCORE: the whole pipeline (X normalization,
 *         scale-adaptive Sigma, MVN dummies, working-scale lambda2) must
 *         recover the planted groups just like the L2 run. */
TEST_F(TRexGVSTest, EndToEnd_EN_TENET_ZScore) {
    namespace dnm = trex::trex_selector_methods::ad::utils::data_normalizer;
    GroupedData d(150, 40, 0.75, 1.0, 7);

    const Eigen::VectorXi sel = run_gvs_with_mode(
        d, dnm::ScalingMode::ZSCORE,
        TSolverType::TENET, 42);

    int hits = 0, false_sel = 0;
    for (Eigen::Index j = 0; j < sel.size(); ++j) {
        if (sel(j) == 1) { (j < 6 ? hits : false_sel)++; }
    }
    EXPECT_GE(hits, 4) << "ZSCORE GVS failed to recover the planted actives.";
    EXPECT_LE(false_sel, 4) << "ZSCORE GVS selected too many nulls.";
}


/** @brief Scaling-mode parity: with auto-CV lambda2 the ZSCORE run must
 *         select EXACTLY the same variables as the L2 run. lambda_cv is
 *         computed on the CV's internal unit-L2 scale in both modes; the
 *         (n-1) working-scale conversion in compute_lambda2 makes the ZSCORE
 *         augmented system a global scalar multiple of the L2 one, and LARS
 *         paths are invariant under global column scaling. */
TEST_F(TRexGVSTest, ScalingModeParity_EN_AutoLambda2) {
    namespace dnm = trex::trex_selector_methods::ad::utils::data_normalizer;
    GroupedData d(150, 40, 0.75, 1.0, 7);

    const TSolverType variants[] = {TSolverType::TENET, TSolverType::TENET_AUG};
    for (const TSolverType st : variants) {
        const Eigen::VectorXi sel_l2 =
            run_gvs_with_mode(d, dnm::ScalingMode::L2, st, 42);
        const Eigen::VectorXi sel_z =
            run_gvs_with_mode(d, dnm::ScalingMode::ZSCORE, st, 42);

        EXPECT_TRUE((sel_l2.array() == sel_z.array()).all())
            << "L2 vs ZSCORE selections diverged (solver "
            << static_cast<int>(st) << ").\n"
            << "  L2     n_selected = " << sel_l2.sum() << "\n"
            << "  ZSCORE n_selected = " << sel_z.sum();
    }
}


/** @brief IEN scaling-mode parity at FIXED lambda2. A fixed lambda2 is
 *         interpreted in working-scale units, so L2 with lambda2 and ZSCORE
 *         with (n-1) * lambda2 describe the same group-augmented geometry
 *         up to one global column-scale factor sqrt(n-1) (the MVN dummies
 *         scale along automatically: Sigma_m is estimated on the normalized
 *         X, and the same seed reproduces the same standard-normal draws).
 *         LARS paths are invariant under global column scaling, so the
 *         selections must be identical — for BOTH IEN solver variants. */
TEST_F(TRexGVSTest, ScalingModeParity_IEN_FixedLambda2) {
    namespace dnm = trex::trex_selector_methods::ad::utils::data_normalizer;
    const Eigen::Index n = 150, p = 40;
    const double lambda2_l2 = 1.0;

    auto run_ien = [&](dnm::ScalingMode mode, double lambda2,
                       TSolverType st) {
        GroupedData d(n, p, 0.75, 1.0, 7);
        Eigen::Map<Eigen::MatrixXd> Xm(d.X.data(), d.X.rows(), d.X.cols());
        Eigen::Map<Eigen::VectorXd> ym(d.y.data(), d.y.size());
        TRexGVSControl ctrl;
        ctrl.gvs_type = GVSType::IEN;
        ctrl.lambda2 = lambda2;                 // FIXED, working-scale units
        ctrl.solver_type = st;
        ctrl.K = 5;
        ctrl.max_dummy_multiplier = 2;
        ctrl.scaling_mode = mode;
        ctrl.tFDR = 0.2;
        ctrl.seed = 42;
        ctrl.verbose = false;
        TRexGVSSelector trex(Xm, ym, ctrl);
        return trex.select().selected_var;
    };

    for (TSolverType st : {TSolverType::TIENET,
                                 TSolverType::TIENET_AUG}) {
        const Eigen::VectorXi sel_l2 =
            run_ien(dnm::ScalingMode::L2, lambda2_l2, st);
        const Eigen::VectorXi sel_z =
            run_ien(dnm::ScalingMode::ZSCORE,
                    static_cast<double>(n - 1) * lambda2_l2, st);

        EXPECT_TRUE((sel_l2.array() == sel_z.array()).all())
            << "IEN L2 vs ZSCORE selections diverged (solver "
            << static_cast<int>(st) << ").\n"
            << "  L2     n_selected = " << sel_l2.sum() << "\n"
            << "  ZSCORE n_selected = " << sel_z.sum();
    }
}

/** @brief The result names the origin of the groups, their number and the
 *         supplied lambda2. */
TEST_F(TRexGVSTest, Result_NamesTheOriginOfTheGroups) {
    namespace hac = trex::ml_methods::clustering::hierarchical::agglomerative;
    const Eigen::Index n = 150, p = 40;
    auto run = [&](TRexGVSControl ctrl) {
        GroupedData d(n, p, 0.75, 1.0, 7);
        Eigen::Map<Eigen::MatrixXd> Xm(d.X.data(), d.X.rows(), d.X.cols());
        Eigen::Map<Eigen::VectorXd> ym(d.y.data(), d.y.size());
        ctrl.lambda2 = 1.0;
        ctrl.K = 5;
        ctrl.max_dummy_multiplier = 2;
        ctrl.tFDR = 0.2;
        ctrl.seed = 42;
        ctrl.verbose = false;
        TRexGVSSelector trex(Xm, ym, ctrl);
        trex.select();
        return trex.get_result();
    };

    // Supplied groups: eight groups of five, numbered 0 to 7
    TRexGVSControl prior;
    for (Eigen::Index j = 0; j < p; ++j) { prior.prior_groups.push_back(j / 5); }
    prior.group_labels = {"a", "b", "c", "d", "e", "f", "g", "h"};
    const auto with_prior = run(prior);
    EXPECT_EQ(with_prior.hc_linkage_used, "prior");
    EXPECT_EQ(with_prior.num_groups, 8u);
    EXPECT_EQ(with_prior.group_labels, prior.group_labels);
    EXPECT_DOUBLE_EQ(with_prior.lambda2_used, 1.0);
    EXPECT_FALSE(with_prior.lambda2_cv_diagnostics.ran);

    // Clustering: the linkage in lower case
    const std::pair<hac::LinkageMethod, const char*> linkages[] = {
        {hac::LinkageMethod::SINGLE, "single"},
        {hac::LinkageMethod::COMPLETE, "complete"},
        {hac::LinkageMethod::AVERAGE, "average"},
        {hac::LinkageMethod::WPGMA, "wpgma"},
    };
    for (const auto& [linkage, name] : linkages) {
        TRexGVSControl ctrl;
        ctrl.hc_linkage = linkage;
        const auto res = run(ctrl);
        EXPECT_EQ(res.hc_linkage_used, name);
        EXPECT_TRUE(res.group_labels.empty());
    }
}


/** @brief The lambda2 rule resolves by track in the constructor: the struct
 *  default CV_1SE_CCD stands for CV_1SE_IEN_CCD on the IEN track (the run
 *  equals an explicit CV_1SE_IEN_CCD run), and the IEN-geometry tuners are
 *  refused on the EN track before any work. */
TEST(TRexGVSLambda2Rule, DefaultResolvesByTrack) {
    const Eigen::Index n = 150, p = 40;
    GroupedData d(n, p, 0.75, 1.0, 7);
    auto run = [&](GVSLambda2Method method) {
        Eigen::MatrixXd X = d.X;
        Eigen::VectorXd y = d.y;
        Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
        Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());
        TRexGVSControl ctrl;
        ctrl.gvs_type = GVSType::IEN;
        ctrl.lambda2_method = method;
        ctrl.solver_type = TSolverType::TIENET;
        ctrl.K = 5;
        ctrl.max_dummy_multiplier = 2;
        ctrl.tFDR = 0.2;
        ctrl.seed = 42;
        ctrl.verbose = false;
        TRexGVSSelector trex(X_map, y_map, ctrl);
        const auto res = trex.select();
        return std::make_pair(trex.get_result().lambda2_used, Eigen::VectorXi(res.selected_var));
    };
    const auto by_default = run(GVSLambda2Method::CV_1SE_CCD);
    const auto explicit_ien = run(GVSLambda2Method::CV_1SE_IEN_CCD);
    EXPECT_DOUBLE_EQ(by_default.first, explicit_ien.first);
    EXPECT_TRUE((by_default.second.array() == explicit_ien.second.array()).all());

    Eigen::MatrixXd X = d.X;
    Eigen::VectorXd y = d.y;
    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());
    TRexGVSControl en;
    en.gvs_type = GVSType::EN;
    en.lambda2_method = GVSLambda2Method::CV_1SE_IEN_CCD;
    en.tFDR = 0.2;
    en.seed = 42;
    en.verbose = false;
    EXPECT_THROW(TRexGVSSelector(X_map, y_map, en),
                 std::invalid_argument);
}

/** @brief The getters of the selector read the fields of its result: its defaults before
 *         select(), and the values of the run after it. */
TEST_F(TRexGVSTest, Getters_ReadTheFieldsOfTheResult) {
    TRexGVSControl control;
    control.K = 3;
    control.max_dummy_multiplier = 2;
    control.lambda2 = 0.5;
    control.tFDR = 0.2;
    control.seed = 7;
    control.verbose = false;
    TRexGVSSelector selector(X_map, y_map, control);

    // Before select(): the defaults of the result
    const TRexGVSResult fresh{};
    EXPECT_EQ(selector.get_gvs_type(), fresh.gvs_type);
    EXPECT_EQ(selector.get_lambda2_used(), fresh.lambda2_used);
    EXPECT_EQ(selector.get_num_groups(), fresh.num_groups);
    EXPECT_TRUE(selector.get_hc_linkage_used().empty());
    EXPECT_EQ(selector.get_assigned_groups().size(), 0);
    EXPECT_TRUE(selector.get_group_labels().empty());

    selector.select();
    const TRexGVSResult& result = selector.get_result();
    EXPECT_EQ(selector.get_gvs_type(), result.gvs_type);
    EXPECT_EQ(selector.get_gvs_type(), GVSType::EN);
    EXPECT_EQ(selector.get_lambda2_used(), result.lambda2_used);
    EXPECT_EQ(selector.get_lambda2_used(), 0.5);
    EXPECT_EQ(selector.get_num_groups(), result.num_groups);
    EXPECT_GT(selector.get_num_groups(), 0u);
    EXPECT_EQ(selector.get_hc_linkage_used(), result.hc_linkage_used);
    EXPECT_FALSE(selector.get_hc_linkage_used().empty());
    ASSERT_EQ(selector.get_assigned_groups().size(), X.cols());
    EXPECT_TRUE((selector.get_assigned_groups().array() == result.assigned_groups.array()).all());
    EXPECT_EQ(selector.get_group_labels(), result.group_labels);
}

// ========================================================================================
} /* End of namespace trex::test::trex_selector_methods::ad::trex_gvs */

