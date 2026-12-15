// ========================================================================================
// test_tsolvers_getters.cpp
// ========================================================================================
/**
 * @file test_tsolvers_getters.cpp
 *
 * @brief Unit tests verifying API read methods for model state, path iteration,
 *        and intercepts for TSolverBase.
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// std includes
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Cereal includes
#include <cereal/archives/portable_binary.hpp>

// Eigen includes
#include <Eigen/Dense>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_lasso.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet.hpp>
#include <tsolvers/ad/linear_model/lars_based/tsolver_enet_aug.hpp>

// utils includes
#include <utils/datageneration/utils_datagen.hpp>
#include <utils/fp_classify/fp_classify.hpp>

// ========================================================================================

// Embed into test namespace
namespace trex::test::tsolvers::ad::linear_model {

using namespace trex::tsolvers::ad::linear_model::lars_based;
using namespace trex::utils::datageneration::datagen;

// ========================================================================================

/** @brief Test to verify extraction of specific iteration path coefficients */
TEST(TSolverGettersTest, ValidateCoefficientPathExtraction) {
    SyntheticData data(
        100, 20, 20,
        {1, 2},
        {5.0, 2.0},
        1.0, 42, -1, -1,
        predictor_policy::Normal(),
        dummygen::DummyDistribution::normal(),
        noisegen::noise_policy::Normal()
    );

    auto X = data.get_X();
    auto D = data.get_D();
    auto y = data.get_y();

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    // Intercept activated
    TSolverLARS solver(X_map, D_map, y_map);
    solver.execute_step(2, true);

    // Check sizes match step execution
    std::size_t steps = solver.get_num_steps();
    Eigen::MatrixXd beta_path = solver.get_beta_path().dense();

    // Path columns should correspond to tracked actions/steps + 1
    // (for the zero-initialization step 0)
    EXPECT_EQ(beta_path.cols(), solver.get_actions().size() + 1);

    for (int step = 0; step < steps; ++step) {
        // Individual beta vector uncentering scale retrieval vs full uncentered path retrieval
        auto beta_at_step = solver.get_beta(step);
        EXPECT_TRUE(beta_path.col(step).isApprox(beta_at_step, 1e-10));
    }
}

/** @brief get_beta with an out-of-range step must throw instead of reading
 *         out of bounds; any negative step returns the last path column. */
TEST(TSolverGettersTest, GetBetaStepOutOfRangeThrows) {
    SyntheticData data(
        100, 20, 20,
        {1, 2},
        {5.0, 2.0},
        1.0, 42, -1, -1,
        predictor_policy::Normal(),
        dummygen::DummyDistribution::normal(),
        noisegen::noise_policy::Normal()
    );

    auto X = data.get_X();
    auto D = data.get_D();
    auto y = data.get_y();

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TSolverLARS solver(X_map, D_map, y_map);
    solver.execute_step(2, true);

    Eigen::Index n_cols = solver.get_beta_path().dense().cols();
    EXPECT_NO_THROW(solver.get_beta(static_cast<int>(n_cols) - 1));
    EXPECT_NO_THROW(solver.get_beta(-1));
    EXPECT_THROW(solver.get_beta(static_cast<int>(n_cols)), std::out_of_range);
    EXPECT_THROW(solver.get_beta(1000000), std::out_of_range);
}


/** @brief Regression test: get_cp must not dereference the (null) design matrix
 *         pointer on a deserialized solver that has not been reconnected. */
TEST(TSolverGettersTest, GetCpWorksOnDisconnectedSolver) {
    namespace fs = std::filesystem;

    SyntheticData data(
        100, 20, 20,
        {1, 2},
        {5.0, 2.0},
        1.0, 42, -1, -1,
        predictor_policy::Normal(),
        dummygen::DummyDistribution::normal(),
        noisegen::noise_policy::Normal()
    );

    auto X = data.get_X();
    auto D = data.get_D();
    auto y = data.get_y();

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    TSolverLARS solver(X_map, D_map, y_map);
    solver.execute_step(3, true);
    std::vector<double> cp_connected = solver.get_cp();

    const std::string checkpoint = ::testing::TempDir() + "temp_getcp_disconnected.bin";
    solver.save(checkpoint);

    // Deserialize WITHOUT reconnecting (bypass TSolverLARS::load on purpose)
    TSolverLARS detached;
    {
        std::ifstream is(checkpoint, std::ios::binary);
        cereal::PortableBinaryInputArchive iarchive(is);
        iarchive(detached);
    }
    ASSERT_FALSE(detached.is_connected());

    std::vector<double> cp_detached = detached.get_cp();
    ASSERT_EQ(cp_detached.size(), cp_connected.size());
    for (std::size_t k = 0; k < cp_connected.size(); ++k) {
        EXPECT_DOUBLE_EQ(cp_detached[k], cp_connected[k]) << "Cp differs at step " << k;
    }

    fs::remove(checkpoint);
}


/** @brief Regression test: TENET get_beta/get_beta_path must de-normalize dummy
 *         coefficients with normsd_, exactly like real predictors with normsx_.
 *
 *  Differential setup: solver A runs on raw data with internal normalization;
 *  solver B runs on manually centered/normalized copies with preprocessing
 *  disabled. Both see bit-identical internal data, so A's original-scale beta
 *  must equal B's normalized-scale beta divided elementwise by the norms. */
TEST(TSolverGettersTest, TENETBetaDeNormalizesDummies) {
    std::srand(11);
    const Eigen::Index n = 150, p = 15, L = 15;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p) * 3.0;
    Eigen::MatrixXd D = Eigen::MatrixXd::Random(n, L) * 5.0;
    Eigen::VectorXd y = 4.0 * X.col(0) - 2.0 * X.col(3)
                        + 0.5 * Eigen::VectorXd::Random(n);

    // Solver A: raw copies, internal centering + normalization
    Eigen::MatrixXd XA = X, DA = D;
    Eigen::VectorXd yA = y;
    Eigen::Map<Eigen::MatrixXd> XA_map(XA.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> DA_map(DA.data(), n, L);
    Eigen::Map<Eigen::VectorXd> yA_map(yA.data(), n);
    TSolverENET A(XA_map, DA_map, yA_map, trex::tsolvers::ad::TSolverOptions{.lambda2 = 0.5});
    A.execute_step(2, true);

    // Solver B: manually preprocessed copies, internal preprocessing disabled
    Eigen::MatrixXd XB = X, DB = D;
    Eigen::VectorXd yB = y;
    Eigen::VectorXd norms(p + L);
    for (Eigen::Index j = 0; j < p; ++j) {
        XB.col(j).array() -= XB.col(j).mean();
        norms(j) = XB.col(j).norm();
        XB.col(j) /= norms(j);
    }
    for (Eigen::Index j = 0; j < L; ++j) {
        DB.col(j).array() -= DB.col(j).mean();
        norms(p + j) = DB.col(j).norm();
        DB.col(j) /= norms(p + j);
    }
    yB.array() -= yB.mean();

    Eigen::Map<Eigen::MatrixXd> XB_map(XB.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> DB_map(DB.data(), n, L);
    Eigen::Map<Eigen::VectorXd> yB_map(yB.data(), n);
    TSolverENET B(XB_map, DB_map, yB_map, trex::tsolvers::ad::TSolverOptions{.normalize = false, .intercept = false,
        .lambda2 = 0.5});
    B.execute_step(2, true);

    ASSERT_EQ(A.get_num_steps(), B.get_num_steps());
    // At least one dummy must be active, otherwise the dummy branch is untested
    ASSERT_GT(A.get_active_dummy_indices().size(), 0u);

    Eigen::VectorXd betaA = A.get_beta(-1);
    Eigen::VectorXd expected = B.get_beta(-1).array() / norms.array();
    EXPECT_TRUE(betaA.isApprox(expected, 1e-9))
        << "max abs diff: " << (betaA - expected).cwiseAbs().maxCoeff();

    Eigen::MatrixXd pathA = A.get_beta_path().dense();
    EXPECT_TRUE(pathA.col(pathA.cols() - 1).isApprox(expected, 1e-9))
        << "get_beta_path().dense() last column disagrees with get_beta(-1)";
}

/** @brief ZSCORE scaling mode must be equivalent to manual z-scoring:
 *         solver A standardizes internally, solver B runs preprocessing-free
 *         on manually standardized data; original-scale betas must agree. */
TEST(TSolverGettersTest, ZScoreScalingMatchesManualStandardization) {
    std::srand(19);
    const Eigen::Index n = 120, p = 10, L = 10;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p) * 2.0;
    X.rowwise() += Eigen::VectorXd::Constant(p, 7.0).transpose();
    Eigen::MatrixXd D = Eigen::MatrixXd::Random(n, L) * 3.0;
    Eigen::VectorXd y = 4.0 * X.col(0) - 2.0 * X.col(3)
                        + 0.5 * Eigen::VectorXd::Random(n);

    // Solver A: internal centering + z-score scaling
    Eigen::MatrixXd XA = X, DA = D;
    Eigen::VectorXd yA = y;
    Eigen::Map<Eigen::MatrixXd> XA_map(XA.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> DA_map(DA.data(), n, L);
    Eigen::Map<Eigen::VectorXd> yA_map(yA.data(), n);
    TSolverLARS A(XA_map, DA_map, yA_map,
        trex::tsolvers::ad::TSolverOptions{.scaling_mode = trex::tsolvers::ad::TSolverScalingMode::ZSCORE});
    A.execute_step(2, true);

    // Solver B: manual z-scoring (divisor = sample SD), preprocessing disabled
    Eigen::MatrixXd XB = X, DB = D;
    Eigen::VectorXd yB = y;
    const double sd_factor = std::sqrt(static_cast<double>(n - 1));
    Eigen::VectorXd divisors(p + L);
    for (Eigen::Index j = 0; j < p; ++j) {
        XB.col(j).array() -= XB.col(j).mean();
        divisors(j) = XB.col(j).norm() / sd_factor;
        XB.col(j) /= divisors(j);
    }
    for (Eigen::Index j = 0; j < L; ++j) {
        DB.col(j).array() -= DB.col(j).mean();
        divisors(p + j) = DB.col(j).norm() / sd_factor;
        DB.col(j) /= divisors(p + j);
    }
    yB.array() -= yB.mean();

    Eigen::Map<Eigen::MatrixXd> XB_map(XB.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> DB_map(DB.data(), n, L);
    Eigen::Map<Eigen::VectorXd> yB_map(yB.data(), n);
    TSolverLARS B(XB_map, DB_map, yB_map, trex::tsolvers::ad::TSolverOptions{.normalize = false, .intercept = false});
    B.execute_step(2, true);

    ASSERT_EQ(A.get_num_steps(), B.get_num_steps());
    Eigen::VectorXd expected = B.get_beta(-1).array() / divisors.array();
    EXPECT_TRUE(A.get_beta(-1).isApprox(expected, 1e-9))
        << "max abs diff: " << (A.get_beta(-1) - expected).cwiseAbs().maxCoeff();
}


/** @brief Parity: the augmented-LASSO elastic net (TENETAug) must match the
 *         Gram-based TENET on identically pre-standardized data (Zou & Hastie
 *         2005, Lemma 1; previously verified only in a demo). */
TEST(TSolverGettersTest, TENETAugMatchesGramBasedTENET) {
    std::srand(23);
    const Eigen::Index n = 150, p = 15, L = 15;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);
    Eigen::MatrixXd D = Eigen::MatrixXd::Random(n, L);
    Eigen::VectorXd y = 4.0 * X.col(0) - 2.0 * X.col(3)
                        + 0.5 * Eigen::VectorXd::Random(n);

    // Pre-standardize exactly as the augmented-LASSO recipe requires
    // (center + unit-L2 columns, centered response)
    for (Eigen::Index j = 0; j < p; ++j) {
        X.col(j).array() -= X.col(j).mean();
        X.col(j) /= X.col(j).norm();
    }
    for (Eigen::Index j = 0; j < L; ++j) {
        D.col(j).array() -= D.col(j).mean();
        D.col(j) /= D.col(j).norm();
    }
    y.array() -= y.mean();

    const double lambda2 = 0.5;

    Eigen::MatrixXd X1 = X, D1 = D;
    Eigen::VectorXd y1 = y;
    Eigen::Map<Eigen::MatrixXd> X1_map(X1.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> D1_map(D1.data(), n, L);
    Eigen::Map<Eigen::VectorXd> y1_map(y1.data(), n);
    TSolverENET gram(X1_map, D1_map, y1_map, trex::tsolvers::ad::TSolverOptions{.normalize = false, .intercept = false,
        .precentered = true, .lambda2 = lambda2});
    gram.execute_step(3, true);

    Eigen::MatrixXd X2 = X, D2 = D;
    Eigen::VectorXd y2 = y;
    Eigen::Map<Eigen::MatrixXd> X2_map(X2.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> D2_map(D2.data(), n, L);
    Eigen::Map<Eigen::VectorXd> y2_map(y2.data(), n);
    TSolverENETAug aug(X2_map, D2_map, y2_map, trex::tsolvers::ad::TSolverOptions{.lambda2 = lambda2});
    aug.execute_step(3, true);

    ASSERT_EQ(gram.get_num_steps(), aug.get_num_steps());
    EXPECT_TRUE(gram.get_beta(-1).isApprox(aug.get_beta(-1), 1e-8))
        << "max abs diff: "
        << (gram.get_beta(-1) - aug.get_beta(-1)).cwiseAbs().maxCoeff();
    // Both count the intercept of the centered data: the precentered reader
    // and the wrapper around the intercept-free augmented system
    EXPECT_EQ(gram.get_dof(), aug.get_dof());
}

namespace {

/** @brief Mallows' Cp by the base rule, by hand: the noise variance RSS_i / (n - DoF_i) of the last step i with
 *  DoF_i < n and RSS_i > 0, then RSS_k / sigma^2 - n + 2 DoF_k where DoF_k < n, NaN elsewhere. */
std::vector<double> base_rule_cp(const std::vector<double>& rss, const std::vector<std::size_t>& dof, std::size_t n) {
    double sigma_sq = std::numeric_limits<double>::quiet_NaN();
    for (std::size_t i = rss.size(); i-- > 0;) {
        if (dof[i] < n && rss[i] > 0) {
            sigma_sq = rss[i] / static_cast<double>(n - dof[i]);
            break;
        }
    }
    std::vector<double> cp;
    for (std::size_t k = 0; k < rss.size(); ++k) {
        const bool defined = dof[k] < n && trex::utils::fp_classify::isfinite(sigma_sq) && sigma_sq > 0;
        cp.push_back(defined ? rss[k] / sigma_sq - static_cast<double>(n) + 2.0 * static_cast<double>(dof[k])
                             : std::numeric_limits<double>::quiet_NaN());
    }
    return cp;
}

} // namespace

/** @brief TENET takes the Cp rule of the base class, also when n <= p_total + 1 (the typical T-Rex
 *         high-dimensional regime): the steps with DoF < n carry a value, the steps with DoF >= n NaN. */
TEST(TSolverGettersTest, TENETCpTakesTheBaseRuleInHighDimensions) {
    namespace fpc = trex::utils::fp_classify;
    std::srand(29);
    const Eigen::Index n = 20, p = 15, L = 15; // p_total = 30 > n
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);
    Eigen::MatrixXd D = Eigen::MatrixXd::Random(n, L);
    Eigen::VectorXd y = 3.0 * X.col(0) + 0.5 * Eigen::VectorXd::Random(n);

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), n, L);
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), n);

    // The full path: for lambda2 > 0 the active set grows past n
    TSolverENET solver(X_map, D_map, y_map, trex::tsolvers::ad::TSolverOptions{.lambda2 = 0.5});
    solver.execute_step(0, false);

    const std::vector<double> cp = solver.get_cp();
    const std::vector<double> expected = base_rule_cp(solver.get_rss(), solver.get_dof(), static_cast<std::size_t>(n));
    ASSERT_EQ(cp.size(), expected.size());
    ASSERT_EQ(cp.size(), solver.get_num_steps() + 1);
    std::size_t defined = 0;
    for (std::size_t k = 0; k < cp.size(); ++k) {
        // Bit-level NaN check: std::isnan is constant-folded to false under
        // -ffast-math (-ffinite-math-only); the bit test holds everywhere.
        if (fpc::isnan(expected[k])) {
            EXPECT_TRUE(fpc::isnan(cp[k])) << "Cp[" << k << "] = " << cp[k] << " with DoF >= n";
            continue;
        }
        EXPECT_EQ(cp[k], expected[k]) << "step " << k;
        ++defined;
    }
    EXPECT_GT(defined, 1U) << "no step with DoF < n carries a value";
    EXPECT_LT(defined, cp.size()) << "the path does not reach DoF >= n";
    EXPECT_GE(solver.get_dof().back(), static_cast<std::size_t>(n));
}


/** @brief TENET takes the Cp rule of the base class: get_cp() equals get_cp(sigma_hat_sq) at the noise variance
 *         of the last step with DoF < n and RSS > 0, and a given noise variance enters through the RSS alone. */
TEST(TSolverGettersTest, TENETCpTakesTheNoiseVariance) {
    std::srand(37);
    const Eigen::Index n = 150, p = 15, L = 15;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);
    Eigen::MatrixXd D = Eigen::MatrixXd::Random(n, L);
    Eigen::VectorXd y = 3.0 * X.col(0) - 2.0 * X.col(4) + 0.5 * Eigen::VectorXd::Random(n);

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), n, L);
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), n);

    TSolverENET solver(X_map, D_map, y_map, trex::tsolvers::ad::TSolverOptions{.lambda2 = 0.5});
    solver.execute_step(2, true);

    const std::vector<double> cp = solver.get_cp(2.0);
    const trex::tsolvers::ad::TSolverBase& base = solver;
    EXPECT_EQ(cp, base.get_cp(2.0));
    ASSERT_EQ(cp.size(), solver.get_rss().size());
    // Cp_k = RSS_k / sigma^2 - n + 2 df_k, so the noise variance enters through the RSS alone
    const std::vector<double> cp_unit = solver.get_cp(1.0);
    for (std::size_t k = 0; k < cp.size(); ++k) {
        EXPECT_NEAR(cp_unit[k] - cp[k], solver.get_rss()[k] / 2.0, 1e-9 * solver.get_rss()[k]);
    }

    // Without a noise variance the estimate of the last step, here the last one (DoF < n)
    const std::vector<double>& rss = solver.get_rss();
    const std::vector<std::size_t>& dof = solver.get_dof();
    ASSERT_LT(dof.back(), static_cast<std::size_t>(n));
    const double sigma_sq = rss.back() / static_cast<double>(static_cast<std::size_t>(n) - dof.back());
    EXPECT_EQ(solver.get_cp(), solver.get_cp(sigma_sq));
    EXPECT_EQ(solver.get_cp(), base_rule_cp(rss, dof, static_cast<std::size_t>(n)));
}


/** @brief Parity: TENET with lambda2 = 0 must reduce exactly to T-LASSO
 *         (documented in the TENET class docs, previously untested). */
TEST(TSolverGettersTest, TENETWithZeroLambda2MatchesTLASSO) {
    std::srand(31);
    const Eigen::Index n = 150, p = 15, L = 15;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p);
    Eigen::MatrixXd D = Eigen::MatrixXd::Random(n, L);
    Eigen::VectorXd y = 4.0 * X.col(0) - 2.0 * X.col(3)
                        + 0.5 * Eigen::VectorXd::Random(n);

    Eigen::MatrixXd X1 = X, D1 = D;
    Eigen::VectorXd y1 = y;
    Eigen::Map<Eigen::MatrixXd> X1_map(X1.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> D1_map(D1.data(), n, L);
    Eigen::Map<Eigen::VectorXd> y1_map(y1.data(), n);
    TSolverENET tenet(X1_map, D1_map, y1_map, trex::tsolvers::ad::TSolverOptions{.lambda2 = 0.0});
    tenet.execute_step(3, true);

    Eigen::MatrixXd X2 = X, D2 = D;
    Eigen::VectorXd y2 = y;
    Eigen::Map<Eigen::MatrixXd> X2_map(X2.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> D2_map(D2.data(), n, L);
    Eigen::Map<Eigen::VectorXd> y2_map(y2.data(), n);
    TSolverLASSO tlasso(X2_map, D2_map, y2_map);
    tlasso.execute_step(3, true);

    ASSERT_EQ(tenet.get_num_steps(), tlasso.get_num_steps());
    EXPECT_TRUE(tenet.get_beta(-1).isApprox(tlasso.get_beta(-1), 1e-9))
        << "max abs diff: "
        << (tenet.get_beta(-1) - tlasso.get_beta(-1)).cwiseAbs().maxCoeff();
}

/** @brief -1 reads the last step and another negative step is refused, by get_beta() and by get_intercept(),
 *  which names itself in its refusal, also for the twin that hands the step to its inner solver. */
TEST(TSolverGettersTest, ANegativeStepOtherThanMinusOneIsRefused) {
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(40, 6) + Eigen::MatrixXd::Constant(40, 6, 2.0);
    Eigen::MatrixXd D = Eigen::MatrixXd::Random(40, 6);
    Eigen::VectorXd y = X.col(0) + 0.1 * Eigen::VectorXd::Random(40);
    Eigen::Map<Eigen::MatrixXd> Xm(X.data(), 40, 6), Dm(D.data(), 40, 6);
    Eigen::Map<Eigen::VectorXd> ym(y.data(), 40);
    TSolverLARS lars(Xm, Dm, ym);
    lars.execute_step(3, true);
    EXPECT_TRUE(lars.get_beta(-1).isApprox(lars.get_beta(static_cast<int>(lars.get_num_steps())), 0.0));
    try {
        (void)lars.get_beta(-2);
        FAIL() << "expected std::out_of_range";
    } catch (const std::out_of_range& e) {
        EXPECT_EQ(std::string(e.what()).rfind("TLARS: get_beta(): step must be in [0, ", 0), 0u) << e.what();
    }
    try {
        (void)lars.get_intercept(9999);
        FAIL() << "expected std::out_of_range";
    } catch (const std::out_of_range& e) {
        EXPECT_EQ(std::string(e.what()).rfind("TLARS: get_intercept(): step must be in [0, ", 0), 0u) << e.what();
    }
    lars.restore(Xm, Dm, ym);

    Eigen::MatrixXd X2 = X, D2 = D;
    Eigen::Map<Eigen::MatrixXd> X2m(X2.data(), 40, 6), D2m(D2.data(), 40, 6);
    TSolverENETAug aug(X2m, D2m, ym, trex::tsolvers::ad::TSolverOptions{.lambda2 = 0.5});
    aug.execute_step(3, true);
    EXPECT_THROW((void)aug.get_beta(-2), std::out_of_range);
    try {
        (void)aug.get_intercept(-5);
        FAIL() << "expected std::out_of_range";
    } catch (const std::out_of_range& e) {
        EXPECT_NE(std::string(e.what()).find(": get_intercept(): step must be in [0, "), std::string::npos)
            << e.what();
    }
}

// ========================================================================================
} /* End of namespace trex::test::tsolvers::ad::linear_model */
