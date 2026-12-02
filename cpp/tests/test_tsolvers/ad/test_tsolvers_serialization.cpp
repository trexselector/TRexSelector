// ========================================================================================
// test_tsolvers_serialization.cpp
// ========================================================================================
/**
 * @file test_tsolvers_serialization.cpp
 *
 * @brief Unit tests verifying serialization and warm-start capabilities
 *        for TSolverBase via the concrete proxy TSolverLARS.
 */
// ========================================================================================

// google test includes
#include <gtest/gtest.h>

// Eigen includes
#include <Eigen/Dense>

// std includes
#include <filesystem>
#include <string>

// tsolvers includes
#include <tsolvers/ad/linear_model/lars_based/tsolver_lars.hpp>

// utils includes
#include <utils/datageneration/utils_datagen.hpp>

// ========================================================================================

// Embed into test namespace
namespace trex::test::tsolvers::ad::linear_model {

using namespace trex::tsolvers::ad::linear_model::lars_based;
using namespace trex::utils::datageneration::datagen;
namespace fs = std::filesystem;

// ========================================================================================

class TSolverSerializationTest : public ::testing::Test {
protected:
    Eigen::MatrixXd X, D;
    Eigen::VectorXd y;

    void SetUp() override {
        // Construct a small, well-behaved dataset for testing
        SyntheticData data(
            150, 40, 40,
            {5, 15, 25},
            {4.0, -2.5, 3.1},
            1.0, 42, -1, -1,
            predictor_policy::Normal(),
            dummygen::DummyDistribution::normal(),
            noisegen::noise_policy::Normal()
        );
        X = data.get_X();
        D = data.get_D();
        y = data.get_y();
    }
};

// ========================================================================================

/** @brief Verify resuming essentially replicates a continuous run */
TEST_F(TSolverSerializationTest, ExpectResumePathMatchesContinuousPath) {
    // CRUCIAL: TSolverBase mutates the input matrices via Eigen::Map because of normalization!
    // If we run `ref_solver` on X, X is permanently centered and scaled.
    // `partial_solver` would then receive ALREADY NORMALIZED data, calculate new normalization
    // weights, and diverge!
    // We must pass a copy to the second workflow.

    auto X2 = X; auto D2 = D; auto y2 = y;

    Eigen::Map<Eigen::MatrixXd> X_map(X.data(), X.rows(), X.cols());
    Eigen::Map<Eigen::MatrixXd> D_map(D.data(), D.rows(), D.cols());
    Eigen::Map<Eigen::VectorXd> y_map(y.data(), y.size());

    // 1. Continuous Reference execution to T_stop = 10
    TSolverLARS ref_solver(X_map, D_map, y_map);
    ref_solver.execute_step(10, true);

    Eigen::Map<Eigen::MatrixXd> X_map2(X2.data(), X2.rows(), X2.cols());
    Eigen::Map<Eigen::MatrixXd> D_map2(D2.data(), D2.rows(), D2.cols());
    Eigen::Map<Eigen::VectorXd> y_map2(y2.data(), y2.size());

    // 2. Partial execution followed by save and resume
    TSolverLARS partial_solver(X_map2, D_map2, y_map2);
    partial_solver.execute_step(5, true);

    std::string checkpoint = ::testing::TempDir() + "temp_tlars_checkpoint.bin";
    partial_solver.save(checkpoint);

    // Ensure checkpoint exists
    EXPECT_TRUE(fs::exists(checkpoint));

    // Reload from file (Provide the tracking maps which hold their internally preprocessed state)
    TSolverLARS resumed_solver = TSolverLARS::load(checkpoint, X_map2, D_map2);

    // Verify it picked up correctly
    EXPECT_EQ(resumed_solver.get_num_steps(), partial_solver.get_num_steps());

    // Continue execution to T_stop = 10
    resumed_solver.execute_step(10, true);

    // Assert parity against the uninterrupted run
    EXPECT_EQ(ref_solver.get_num_steps(), resumed_solver.get_num_steps());

    auto ref_beta = ref_solver.get_beta(-1);
    auto res_beta = resumed_solver.get_beta(-1);

    // Exact state mapping implies minimal floating point drift
    EXPECT_TRUE(ref_beta.isApprox(res_beta, 1e-9));

    // Cleanup
    fs::remove(checkpoint);
}

/** @brief reconnect() refuses a writer that holds X and D preprocessed, and no matrix is changed. */
TEST(TSolverReconnectTest, WriterRefusesReconnect) {
    const Eigen::Index n = 40, p = 6;
    const Eigen::MatrixXd X0 = Eigen::MatrixXd::Random(n, p).array() + 3.0;
    const Eigen::MatrixXd D0 = Eigen::MatrixXd::Random(n, p).array() + 2.0;
    Eigen::MatrixXd X = X0, D = D0, X2 = X0, D2 = D0;
    Eigen::VectorXd y = X0.col(0) * 2.0 + Eigen::VectorXd::Random(n);
    Eigen::Map<Eigen::MatrixXd> xm(X.data(), n, p), dm(D.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> x2m(X2.data(), n, p), d2m(D2.data(), n, p);
    Eigen::Map<Eigen::VectorXd> ym(y.data(), n);
    {
        TSolverLARS writer(xm, dm, ym);  // normalize and intercept on: a writer
        ASSERT_TRUE(writer.holds_preprocessed());
        EXPECT_THROW(writer.reconnect(x2m, d2m), std::runtime_error);
        EXPECT_TRUE(writer.holds_preprocessed());
    }
    // The writer gave its own matrices back, and the new ones were never touched
    EXPECT_LT((X - X0).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((D - D0).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_EQ((X2 - X0).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ((D2 - D0).cwiseAbs().maxCoeff(), 0.0);
}


/** @brief A writer rebinds to the matrices it holds, as the R load() does, and writes them back. */
TEST(TSolverReconnectTest, WriterRebindsToItsOwnMatrices) {
    const Eigen::Index n = 40, p = 6;
    const Eigen::MatrixXd X0 = Eigen::MatrixXd::Random(n, p).array() + 3.0;
    const Eigen::MatrixXd D0 = Eigen::MatrixXd::Random(n, p).array() + 2.0;
    Eigen::MatrixXd X = X0, D = D0;
    Eigen::VectorXd y = X0.col(0) * 2.0 + Eigen::VectorXd::Random(n);
    Eigen::Map<Eigen::MatrixXd> xm(X.data(), n, p), dm(D.data(), n, p);
    Eigen::Map<Eigen::VectorXd> ym(y.data(), n);
    {
        TSolverLARS writer(xm, dm, ym);
        Eigen::Map<Eigen::MatrixXd> same_x(X.data(), n, p), same_d(D.data(), n, p);
        EXPECT_NO_THROW(writer.reconnect(same_x, same_d));
        EXPECT_TRUE(writer.holds_preprocessed());
    }
    EXPECT_LT((X - X0).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((D - D0).cwiseAbs().maxCoeff(), 1e-12);
}


/** @brief is_preprocessed_like() tells the same data and options from other ones. */
TEST(TSolverReconnectTest, IsPreprocessedLike) {
    const Eigen::Index n = 40, p = 6;
    const Eigen::MatrixXd X0 = Eigen::MatrixXd::Random(n, p).array() + 3.0;
    const Eigen::MatrixXd D0 = Eigen::MatrixXd::Random(n, p).array() + 2.0;
    Eigen::MatrixXd Xa = X0, Da = D0, Xb = X0, Db = D0, Xc = X0, Dc = D0;
    Xc.col(2).array() += 1.0;
    Eigen::MatrixXd Xd = X0, Dd = D0;
    Eigen::VectorXd y = X0.col(0) + Eigen::VectorXd::Random(n);
    Eigen::Map<Eigen::MatrixXd> xa(Xa.data(), n, p), da(Da.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> xb(Xb.data(), n, p), db(Db.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> xc(Xc.data(), n, p), dc(Dc.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> xd(Xd.data(), n, p), dd(Dd.data(), n, p);
    Eigen::Map<Eigen::VectorXd> ym(y.data(), n);

    TSolverLARS a(xa, da, ym);
    TSolverLARS same(xb, db, ym);
    TSolverLARS other_data(xc, dc, ym);
    trex::tsolvers::ad::TSolverOptions zscore;
    zscore.scaling_mode = trex::tsolvers::ad::TSolverScalingMode::ZSCORE;
    TSolverLARS other_options(xd, dd, ym, zscore);

    EXPECT_TRUE(a.is_preprocessed_like(same));
    EXPECT_TRUE(same.is_preprocessed_like(a));
    EXPECT_FALSE(a.is_preprocessed_like(other_data));
    EXPECT_FALSE(a.is_preprocessed_like(other_options));
}


/** @brief A reader and a restored writer hold nothing preprocessed and reconnect. */
TEST(TSolverReconnectTest, ReaderAndRestoredWriterReconnect) {
    const Eigen::Index n = 40, p = 6;
    Eigen::MatrixXd X = Eigen::MatrixXd::Random(n, p), D = Eigen::MatrixXd::Random(n, p);
    Eigen::MatrixXd X2 = X, D2 = D;
    Eigen::VectorXd y = X.col(0) + Eigen::VectorXd::Random(n);
    Eigen::Map<Eigen::MatrixXd> xm(X.data(), n, p), dm(D.data(), n, p);
    Eigen::Map<Eigen::MatrixXd> x2m(X2.data(), n, p), d2m(D2.data(), n, p);
    Eigen::Map<Eigen::VectorXd> ym(y.data(), n);

    trex::tsolvers::ad::TSolverOptions reader_options;
    reader_options.normalize = false;
    reader_options.intercept = false;
    TSolverLARS reader(xm, dm, ym, reader_options);
    EXPECT_FALSE(reader.holds_preprocessed());
    EXPECT_NO_THROW(reader.reconnect(x2m, d2m));

    TSolverLARS writer(xm, dm, ym);
    writer.restore(xm, dm, ym);
    EXPECT_FALSE(writer.holds_preprocessed());
    EXPECT_NO_THROW(writer.reconnect(x2m, d2m));
}

// ========================================================================================
} /* End of namespace trex::test::tsolvers::ad::linear_model */
